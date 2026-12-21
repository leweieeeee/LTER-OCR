import re

import cv2

import numpy as np

from .. import models

from ..common import load_json

def _groups(idx, gap=4):
    """Group sorted 1-D indices into runs; return run centers."""
    if len(idx) == 0:
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    return [int((a + b) / 2) for a, b in runs]


def ruling_lines(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    h, w = bw.shape
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, int(w * 0.35)), 1)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(h * 0.35)))))
    ys = _groups(np.where(horiz.sum(axis=1) / 255 > 0.3 * w)[0])
    xs = _groups(np.where(vert.sum(axis=0) / 255 > 0.3 * h)[0])
    lines = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((5, 5), np.uint8))
    ink = cv2.bitwise_and(bw, cv2.bitwise_not(lines))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return ys, xs, ink, lines


def cluster_bounds(cells, axis, tol_frac):
    """Port of the original idx/idy clustering: sort cell edges and split where the jump exceeds a tolerance."""
    lo, hi = (0, 2) if axis == "x" else (1, 3)
    arr = np.array([c["bbox"] for c in cells])
    if len(arr) == 0:
        return []
    size = np.abs(arr[:, hi] - arr[:, lo]).min()
    tol = size * tol_frac
    order = np.argsort(arr[:, lo])
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if arr[b, lo] - arr[a, lo] > tol:
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)
    return [[float(arr[g, lo].min()), float(arr[g, hi].max())] for g in groups]


def _overlap(a1, a2, b1, b2):
    return max(0.0, min(a2, b2) - max(a1, b1))


def _span_index(lo, hi, bounds, min_frac):
    """Indices of bounds the interval [lo, hi] overlaps by at least min_frac of the bound's size."""
    out = []
    for i, (b1, b2) in enumerate(bounds):
        ov = _overlap(lo, hi, b1, b2)
        if ov > 0 and ov >= min_frac * min(b2 - b1, hi - lo):
            out.append((i, ov))
    return out


def _best_index(lo, hi, bounds):
    c = (lo + hi) / 2
    for i, (b1, b2) in enumerate(bounds):
        if b1 <= c < b2:
            return i
    return None


def _assign_boxes(boxes, rows, cols, cfg, joined_header_splits=None, swath_headers=False):
    """Assign OCR boxes to cells, splitting boxes that clearly span several columns or rows."""
    min_ov = cfg["grid"]["min_overlap"]
    pieces = []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        text = b["text"].strip()
        col_span = _span_index(x1, x2, cols, min_ov)
        row_span = _span_index(y1, y2, rows, min_ov)
        compact = re.sub(r'[\W_]+', '', text.upper())
        joined_labels = {'COUNTSIZE': ('COUNT', 'SIZE'), 'CODECOUNT': ('Code', 'COUNT')}
        joined = compact == 'COUNTSIZE' or (swath_headers and compact == 'CODECOUNT')
        if joined and len(col_span) == 2 and row_span and joined_header_splits:
            col_indices = sorted(index for index, _ in col_span)
            row_index = _best_index(y1, y2, rows)
            header_bottom = rows[min(2, len(rows) - 1)][1] if rows else 0
            if (col_indices[1] == col_indices[0] + 1 and row_index is not None and
                    row_index < min(3, len(rows)) and (y1 + y2) / 2 <= header_bottom):
                divider = float(cols[col_indices[0]][1])
                if abs(float(cols[col_indices[1]][0]) - divider) <= 1.5:
                    matches = [item for change in joined_header_splits
                               if change.get('compact_joined_header') == compact
                               and abs(float(change.get('x', -1)) - divider) <= 1.5
                               for item in change.get('joined_header_boxes', [])
                               if str(item.get('text') or '').strip() == text and
                               len(item.get('bbox', [])) == 4 and
                               all(abs(float(coord_a) - float(coord_b)) <= 1.5
                                   for coord_a, coord_b in zip(item['bbox'], b['bbox']))]
                    if matches and x1 < divider < x2:
                        split = 'compact_count_size_header' if compact == 'COUNTSIZE' else 'swath_code_count_header'
                        for column, label, x in zip(col_indices, joined_labels[compact], (x1, divider)):
                            pieces.append({'row': row_index, 'col': column, 'text': label,
                                           'conf': b['conf'], 'x': x, 'split': split})
                        continue
        poly=np.asarray(b.get('poly',[]),float)
        if len(poly)==4 and rows:
            edge=poly[1]-poly[0];short=np.linalg.norm(poly[3]-poly[0])
            # Slanted printed headers terminate at the body column. Their bounding
            # box centers are shifted one or more columns to the right.
            typical=float(np.median([b-a for a,b in rows[1:]])) if len(rows)>1 else rows[0][1]-rows[0][0]
            if (abs(edge[1])>.35*max(1,abs(edge[0])) and np.linalg.norm(edge)>1.5*max(1,short)
                    and y2-y1>1.4*typical and (y1+y2)/2<rows[0][1]):
                bottom=poly[np.argsort(poly[:,1])[-2:]].mean(axis=0)
                ci=_best_index(float(bottom[0]),float(bottom[0]),cols)
                if ci is not None:
                    pieces.append({'row':0,'col':ci,'text':text,'conf':b['conf'],'x':float(bottom[0]),'split':None,'header_projection':'lower_text_edge'})
                    continue
        tokens = text.split()
        if len(col_span) > 1 and len(tokens) > 1 and not (swath_headers and compact == 'CODECOUNT'):
            total = sum(len(t) for t in tokens) + len(tokens) - 1
            pos = 0
            for t in tokens:
                cx = x1 + (x2 - x1) * (pos + len(t) / 2) / total
                pos += len(t) + 1
                ci = _best_index(cx, cx, cols)
                ri = max(row_span, key=lambda r: r[1])[0] if row_span else _best_index(y1, y2, rows)
                pieces.append({"row": ri, "col": ci, "text": t, "conf": b["conf"], "x": cx, "split": "columns"})
            continue
        chars = text.replace(" ", "")
        if cfg.get("grid", {}).get("legacy_character_row_split", False) and len(row_span) > 1 and len(chars) == len(row_span):
            ci = max(col_span, key=lambda c: c[1])[0] if col_span else _best_index(x1, x2, cols)
            for (ri, _), ch in zip(sorted(row_span), chars):
                pieces.append({"row": ri, "col": ci, "text": ch, "conf": b["conf"], "x": x1, "split": "rows"})
            continue
        ci = max(col_span, key=lambda c: c[1])[0] if col_span else _best_index(x1, x2, cols)
        ri = max(row_span, key=lambda r: r[1])[0] if row_span else _best_index(y1, y2, rows)
        pieces.append({"row": ri, "col": ci, "text": text, "conf": b["conf"], "x": x1,
                       "split": "index_strip" if b.get("index_stripped") else None})
    return [p for p in pieces if p["row"] is not None and p["col"] is not None]


def _detect_header_row(pieces, n_rows):
    labels = {"SITE", "DATE", "TRANSECT", "SIDE", "DISTANCE", "DIST", "COUNT", "SIZE",
              "SP_CODE", "SPECIES", "PLANT", "TAG", "F_1M", "F_SFC", "FRONDS_1M",
              "FRONDS_SFC", "OLD", "NEW", "LOCATION", "NOTES", "QUAD", "WET", "WT"}
    best, best_score = 0, -1
    for r in range(min(3, n_rows)):
        ps = [p for p in pieces if p["row"] == r]
        score = sum(len(set(re.findall(r"[A-Z][A-Z0-9_]*", p["text"].upper())) & labels)
                    for p in ps if p["conf"] > 0.5)
        if score > best_score:
            best, best_score = r, score
    return best


def _detect_index_column(boxes, rows, cols, header_row):
    """Printed row numbers (1..N) sitting at the left edge of the first column."""
    c0 = cols[0]
    zone = c0[0] + 0.4 * (c0[1] - c0[0])
    hits = []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        m = re.match(r"^(\d{1,2})$", b["text"].strip())
        if not m or x1 > zone:
            continue
        ri = _best_index(y1, y2, rows)
        if ri is not None and int(m.group(1)) == ri - header_row:
            hits.append(x2)
    n_data = len(rows) - header_row - 1
    if n_data <= 0 or len(hits) < 0.4 * n_data:
        return None
    return {"x1": c0[0], "x2": float(np.percentile(hits, 90)) + 4, "hits": len(hits), "n_data_rows": n_data}


def _strip_index(boxes, rows, index_col, header_row):
    """Drop pure index boxes; strip a leading row number from boxes that merged it with real text."""
    if not index_col:
        return boxes, []
    kept, removed = [], []
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        if x1 > index_col["x2"]:
            kept.append(b)
            continue
        ri = _best_index(y1, y2, rows)
        num = str(ri - header_row) if ri is not None else None
        text = b["text"].strip()
        if x2 <= index_col["x2"] + 2 and text == num:
            removed.append({"text": text, "bbox": b["bbox"], "action": "removed_index"})
            continue
        prefix = re.match(r"^" + re.escape(num) + r"(?:\s+|[.)]\s+)(\S.*)$", text) if num else None
        if prefix and x2 > index_col["x2"] + 2:
            nb = dict(b, text=prefix[1], bbox=[index_col["x2"], y1, x2, y2], index_stripped=True)
            removed.append({"text": text, "new_text": nb["text"], "bbox": b["bbox"], "action": "stripped_prefix"})
            kept.append(nb)
            continue
        kept.append(b)
    return kept, removed


def _reocr_cells(img, lines_mask, cell_list, cfg):
    """Recognize each inked cell crop on its own (ruling lines whitened)."""
    passes=cfg.get('grid',{}).get('reocr_passes',1)
    if passes>1:
        from ..reocr_ensemble import recognize_views,select
        views=recognize_views(img,lines_mask,cell_list,cfg,passes=passes)
        out={}
        for i,c in enumerate(cell_list):
            c['reocr_candidates']=views[i]
            chosen=select(c,views[i],cfg.get('grid',{}).get('reocr_selection','consensus'),cfg['export']['conf_pass_rate'])
            c['ensemble_selection']=chosen;out[i]=(chosen['text'],chosen['conf'])
        return out
    rec = models.recognition_model(cfg)
    clean = img.copy()
    clean[lines_mask > 0] = 255
    crops, idx = [], []
    for i, c in enumerate(cell_list):
        x1, y1, x2, y2 = [int(v) for v in c["bbox"]]
        pad = 6
        crop = clean[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        if crop.size == 0 or min(crop.shape[:2]) < 7 or x2 <= x1 or y2 <= y1:
            continue
        crops.append(crop)
        idx.append(i)
    results = {}
    if crops:
        predictions = list(rec.predict(input=crops, batch_size=16))
        if len(predictions) != len(idx):
            raise RuntimeError(f"Cell recognition returned {len(predictions)} results for {len(idx)} crops")
        for i, res in zip(idx, predictions):
            d = models.result_dict(res)
            results[i] = (d.get("rec_text", ""), float(d.get("rec_score", 0.0)))
    return results


def refine_dotted_columns(img, ys, xs, boxes):
    """Recover a visible COUNT/SIZE divider only where those two printed labels support it.

    No survey answers, fixed column count, or manually supplied locations are used.
    Closing bridges printed dots; repeated label evidence prevents species handwriting
    from becoming spurious vertical boundaries.
    """
    if len(ys) < 3 or len(xs) < 2:
        return xs, np.zeros(img.shape[:2], np.uint8), []
    h, w = img.shape[:2]
    bw = cv2.adaptiveThreshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,25,15)
    joined = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(7,int(h*.012)))))
    vert = cv2.morphologyEx(joined,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(10,int(h*.25)))))
    candidates = _groups(np.where((vert > 0).sum(axis=0) > .3*h)[0])
    additions, mask = [], np.zeros((h,w),np.uint8)
    for left,right in zip(xs[:-1],xs[1:]):
        labels = set();joined_header_boxes=[]
        for b in boxes:
            x1,y1,x2,y2=b['bbox']
            if left <= (x1+x2)/2 <= right and ys[0] <= (y1+y2)/2 <= ys[min(3,len(ys)-1)]:
                text=str(b.get('text') or '').strip()
                compact=re.sub(r'[\W_]+','',text.upper())
                if compact=='COUNTSIZE':
                    labels.update(('COUNT','SIZE'))
                    joined_header_boxes.append({'text':text,'bbox':b['bbox']})
                else:
                    labels.update(re.findall(r"\b(?:COUNT|SIZE)\b",text.upper()))
        if labels != {'COUNT','SIZE'}:
            continue
        possible=[x for x in candidates if left+.3*(right-left) < x < right-.3*(right-left)]
        if not possible:
            continue
        x=min(possible,key=lambda x:abs(x-(left+right)/2))
        change={'x':x,'parent_bounds':[left,right],'evidence':'visible_dotted_divider_and_printed_COUNT_SIZE'}
        if joined_header_boxes:
            change.update({'compact_joined_header':'COUNTSIZE','joined_header_boxes':joined_header_boxes})
        additions.append(change)
        mask[:,max(0,x-2):x+3]=vert[:,max(0,x-2):x+3]
    return sorted(xs+[a['x'] for a in additions]),mask,additions


def refine_faint_header_columns(img, rows, cols, cells, boxes):
    mask = np.zeros(img.shape[:2], np.uint8)
    if len(rows) < 8 or len(cols) < 3:
        return cols, mask, []
    if not (0 <= rows[0][0] < rows[-1][1] <= img.shape[0]
            and 0 <= cols[0][0] < cols[-1][1] <= img.shape[1]):
        return cols, mask, []
    top, bottom = rows[0]
    row_height = float(np.median([b-a for a, b in rows[1:]]))
    anchors = []
    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        token = re.sub(r'[^A-Z0-9]+', '_', str(box.get('text') or '').upper()).strip('_')
        if box.get('conf', 0) < .65 or not token or not top <= (y1+y2)/2 < bottom:
            continue
        poly = np.asarray(box.get('poly', []), float)
        x = (x1+x2)/2
        if poly.shape == (4, 2):
            edge, short = poly[1]-poly[0], np.linalg.norm(poly[3]-poly[0])
            if (abs(edge[1]) > .35*max(1, abs(edge[0])) and np.linalg.norm(edge) > 1.5*max(1, short)
                    and y2-y1 > 1.4*row_height):
                x = float(np.mean(poly[np.argsort(poly[:, 1])[-2:], 0]))
        anchors.append({'text': box['text'], 'token': token, 'x': x, 'bbox': box['bbox']})
    tokens = [a['token'] for a in anchors]
    if not all(any(t.startswith(prefix) for t in tokens)
               for prefix in ('TRANSECT', 'SIDE', 'FROND', 'SFC', 'MEAN', 'DEPTH')):
        return cols, mask, []
    tolerance = max(3, .10*row_height)
    edges = []
    for cell in cells:
        x1, y1, x2, y2 = cell['bbox']
        row = _best_index(y1, y2, rows)
        if (cell.get('score', 0) < .65 or row is None or row < 1
                or not .55*row_height <= y2-y1 <= 1.65*row_height or x2-x1 < .85*row_height):
            continue
        edges.extend(((x1, row, 'left'), (x2, row, 'right')))
    groups = []
    for edge in sorted(edges):
        if not groups or edge[0] - groups[-1][-1][0] > tolerance:
            groups.append([])
        groups[-1].append(edge)
    candidates = []
    for group in groups:
        if group[-1][0] - group[0][0] > 2*tolerance:
            continue
        left = {r for _, r, side in group if side == 'left'}
        right = {r for _, r, side in group if side == 'right'}
        support = sorted(left & right)
        if len(support) >= max(5, .55*(len(rows)-1)):
            candidates.append((float(np.median([x for x, _, _ in group])), support))
    if not candidates:
        return cols, mask, []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(7, round(.4*row_height)))))
    vertical = cv2.morphologyEx(joined, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, round(3*row_height)))))
    body_top, body_bottom = round(rows[1][0]), round(rows[-1][1])
    midpoint = (body_top+body_bottom)//2
    supported = []
    for edge, support in candidates:
        xs = range(max(0, round(edge-tolerance)), min(img.shape[1], round(edge+tolerance)+1))
        scores = [(float((vertical[body_top:body_bottom, x] > 0).mean()), -abs(x-edge), x) for x in xs]
        if not scores:
            continue
        strength, _, x = max(scores)
        halves = [float((vertical[a:b, x] > 0).mean())
                  for a, b in ((body_top, midpoint), (midpoint, body_bottom))]
        if strength >= .5 and min(halves) >= .35:
            supported.append({'x': x, 'edge_x': round(edge, 2), 'supported_rows': support,
                              'ruled_ink_fraction': round(strength, 3)})
    refined, changes = [], []
    for left, right in cols:
        labels = sorted((a for a in anchors if left <= a['x'] < right), key=lambda a: a['x'])
        cuts = []
        if len(labels) >= 2:
            for first, second in zip(labels, labels[1:]):
                found = [s for s in supported if first['x'] + .15*row_height < s['x'] < second['x'] - .15*row_height]
                if len(found) != 1:
                    cuts = []
                    break
                cuts.append(found[0])
        stops = [left, *[s['x'] for s in cuts], right]
        if not cuts or any(b-a < max(.9*row_height, .06*(right-left)) for a, b in zip(stops, stops[1:])):
            refined.append([left, right])
            continue
        refined.extend([a, b] for a, b in zip(stops, stops[1:]))
        for i, cut in enumerate(cuts):
            x = cut['x']
            mask[body_top:body_bottom, x-2:x+3] |= vertical[body_top:body_bottom, x-2:x+3]
            changes.append({**cut, 'parent_bounds': [left, right],
                            'header_boxes': [labels[i], labels[i+1]],
                            'evidence': 'visible_vertical_divider_with_opposed_cell_edges_and_printed_headers'})
    return refined, cv2.dilate(mask, np.ones((3, 3), np.uint8)), changes


def refine_section_columns(rows,xs,cells,boxes=None):
    """Recover a Fish section boundary supported by detected cell edges across many rows."""
    if len(rows)<8 or len(xs)<3:return xs,[]
    row_h=float(np.median([b-a for a,b in rows]));widths=np.diff(xs);typical=float(np.median(widths));changes=[]
    for left,right in zip(xs[:-1],xs[1:]):
        width=right-left
        if width<2.2*typical:continue
        edges=[]
        for cell in cells:
            x1,y1,x2,y2=cell['bbox'];ri=_best_index(y1,y2,rows)
            if cell.get('score',0)<.65 or ri is None or y2-y1>2.5*row_h:continue
            for side,x in [('left',x1),('right',x2)]:
                if left+.2*width<x<right-.2*width:edges.append((x,ri,side))
        groups=[]
        for item in sorted(edges):
            if not groups or item[0]-groups[-1][-1][0]>max(8,.08*width):groups.append([])
            groups[-1].append(item)
        for group in groups:
            support={r for _,r,_ in group};sides={s for _,_,s in group}
            if len(support)>=max(5,.5*len(rows)) and sides=={'left','right'}:
                x=float(np.median([v for v,_,_ in group]));anchors=[[],[]]
                if boxes is not None:
                    for b in boxes:
                        bx1,by1,bx2,by2=b['bbox'];cx=(bx1+bx2)/2
                        token=re.sub(r'\s+','',b['text'].upper())
                        if (left<cx<right and (by1+by2)/2<=rows[min(4,len(rows)-1)][1]
                                and re.fullmatch(r'[A-Z]{3,6}\d{0,2}',token) and token not in ('SITE','DATE','COUNT','SIZE','DEPTH','NOTES')):
                            anchors[int(cx>x)].append(b['text'])
                    if not all(anchors):continue
                changes.append({'x':x,'parent_bounds':[left,right],'section_header_evidence':anchors,
                    'evidence':'opposed_detected_cell_edges_across_rows','support_rows':len(support)})
    return sorted(xs+[c['x'] for c in changes]),changes


def supported_section_mask(img,rows,changes):
    """Remove actual ink along long supported divider trajectories, including a slant.

    Isolated one-cell digits do not establish a divider. The structural detector
    and two section headers must already support the boundary.
    """
    mask=np.zeros(img.shape[:2],np.uint8)
    if not changes:return mask
    bw=cv2.adaptiveThreshold(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,25,15)
    height=rows[-1][1]-rows[0][0];row_h=float(np.median([b-a for a,b in rows]))
    lines=cv2.HoughLinesP(bw,1,np.pi/1800,threshold=60,minLineLength=int(height*.25),maxLineGap=20)
    if lines is None:return mask
    for change in changes:
        band=np.zeros_like(mask);left,right=change['parent_bounds'];accepted=[]
        for x1,y1,x2,y2 in lines.reshape(-1,4):
            if abs(y2-y1)<height*.25 or abs(x2-x1)>.15*abs(y2-y1):continue
            if abs((x1+x2)/2-change['x'])>.1*(right-left):continue
            a=int(x1+(rows[0][0]-y1)*(x2-x1)/(y2-y1));b=int(x1+(rows[-1][1]-y1)*(x2-x1)/(y2-y1))
            # Search around the long-line fit for small hand-drawn curvature;
            # only connected foreground spanning three rows is removed below.
            cv2.line(band,(a,int(rows[0][0])),(b,int(rows[-1][1])),255,max(9,round(.035*(right-left))))
            accepted.append([int(x1),int(y1),int(x2),int(y2)])
        supported=cv2.bitwise_and(band,bw)
        connected=cv2.morphologyEx(supported,cv2.MORPH_CLOSE,np.ones((7,1),np.uint8))
        n,labels,stats,_=cv2.connectedComponentsWithStats(connected)
        for i in range(1,n):
            if stats[i,cv2.CC_STAT_HEIGHT]>=3*row_h:mask[(labels==i)&(supported>0)]=255
        change['supported_divider_segments']=accepted
    return cv2.dilate(mask,np.ones((3,3),np.uint8))


def _uses_fish_section_recovery(family):
    value = str(family or '').strip().upper()
    return value in {'FISH', 'BENTHIC_FISH'} or '/FISH/' in value.replace('\\', '/')


def _annual_fish_opposed_edges(rows, parent, cells, row_height):
    left, right = parent
    tolerance = max(5, .18 * row_height)
    min_panel = max(32, 1.3 * row_height)
    per_row = [[] for _ in rows]
    for cell in cells:
        x1, y1, x2, y2 = cell['bbox']
        row = _best_index(y1, y2, rows)
        if (row is not None and cell.get('score', 0) >= .65 and x2 - x1 >= min_panel
                and left - tolerance <= x1 < x2 <= right + tolerance
                and .6 * (rows[row][1] - rows[row][0]) <= y2 - y1 <= 1.5 * row_height):
            per_row[row].append((x1, x2))
    output = []
    for items in per_row:
        points = []
        for _, edge in sorted(items):
            if left + min_panel < edge < right - min_panel:
                neighbors = [other for other, _ in items if abs(edge - other) <= tolerance]
                if len(neighbors) == 1:
                    x = (edge + neighbors[0]) / 2
                    if not points or abs(points[-1] - x) > tolerance:
                        points.append(x)
        output.append(sorted(points))
    return output


def _annual_fish_divider(ink, segments, row, edge, row_height):
    top, bottom = row
    center = (top + bottom) / 2
    candidates = []
    for x1, y1, x2, y2 in segments:
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dy = y2 - y1
        if dy < 2.4 * row_height or abs(x2 - x1) > .32 * dy or not y1 - 3*row_height <= center <= y2 + 3*row_height:
            continue
        slope = (x2 - x1) / dy
        middle = x1 + (center - y1) * slope
        if abs(edge - middle) > .26 * row_height:
            continue
        radius = max(2, round(.13 * row_height))
        start, stop = round(top + .14 * row_height), round(bottom - .14 * row_height)
        samples = []
        for y in range(start, stop):
            projected = round(x1 + (y-y1)*slope)
            left, right = max(0, projected-radius), min(ink.shape[1], projected+radius+1)
            lit = np.flatnonzero(ink[y, left:right])
            if lit.size:
                samples.append(y)
        possible = max(1, stop - start)
        support = len(samples) / possible
        third = max(1, possible // 3)
        if (support >= .54 and sum(y < start + third for y in samples) >= .32 * third
                and sum(y >= stop - third for y in samples) >= .32 * third):
            path = [x1 + (y-y1)*slope for y in (top, bottom)]
            candidates.append((support, -abs(middle-edge), {
                'opposed_edge_x': round(edge, 2), 'line_x_at_row_edges': [round(x, 2) for x in path],
                'ink_row_fraction': round(support, 3), 'line_segment': [int(t) for t in (x1, y1, x2, y2)]}))
    return max(candidates, key=lambda item: item[:2])[2] if candidates else None


def refine_annual_fish_columns(img, rows, cols, cells, boxes, header):
    mask = np.zeros(img.shape[:2], np.uint8)
    if len(rows) - header < 8 or len(cols) < 3:
        return cols, {}, mask, []
    top, bottom = rows[header]
    transect_labels = [box for box in boxes if str(box.get('text') or '').strip().upper() in {'TRANSECT', 'TRANSECTS'}
                       and box.get('conf', 0) >= .8 and top <= np.mean(box['bbox'][1::2]) <= bottom]
    if len(transect_labels) != 1:
        return cols, {}, mask, []
    code_rows = {}
    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        value = str(box.get('text') or '').strip()
        column, row = _best_index(x1, x2, cols), _best_index(y1, y2, rows)
        if (column is not None and row is not None and row > header and box.get('conf', 0) >= .8
                and re.fullmatch(r'[A-Z]{3,6}', value)):
            code_rows.setdefault(column, {})[row] = value
    code_columns = [column for column, values in code_rows.items() if len(set(values.values())) >= 4]
    if len(code_columns) != 1:
        return cols, {}, mask, []
    code_column = code_columns[0]
    row_height = float(np.median([b-a for a,b in rows[header+1:]]))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,25,5)
    segment_image = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,25,15)
    detections = [cv2.HoughLinesP(segment_image, 1, np.pi/900, threshold=max(18, round(.65*row_height)),
                                 minLineLength=round(length * row_height), maxLineGap=max(8, round(gap*row_height)))
                  for length, gap in ((2.4,.47),(1.6,.42))]
    segments = [line for result in detections if result is not None for line in result.reshape(-1,4)]
    if not segments:
        return cols, {}, mask, []
    refined, overrides, changes = [], {}, []
    for column, parent in enumerate(cols):
        if column <= code_column or parent[1] - parent[0] < 3.2 * row_height:
            refined.append(parent)
            continue
        edges = _annual_fish_opposed_edges(rows, parent, cells, row_height)
        proof = [[item for edge in row_edges
                  if (item := _annual_fish_divider(ink, segments, rows[r], edge, row_height))]
                 for r, row_edges in enumerate(edges)]
        sizes = {len(values) for values in proof[header+1:] if values}
        counts = [(sum(len(values) == size for values in proof[header+1:]), size) for size in sizes]
        support, divider_count = max(counts, default=(0,0))
        if support < max(5, .55*(len(rows)-header-1)):
            refined.append(parent)
            continue
        starting_col = len(refined)
        supported = {r: values for r, values in enumerate(proof) if len(values) == divider_count}
        nominal = [float(np.median([np.mean(values[d]['line_x_at_row_edges'])
                                   for values in supported.values()])) for d in range(divider_count)]
        stops = [parent[0], *nominal, parent[1]]
        refined.extend([[a,b] for a,b in zip(stops,stops[1:])])
        for r, values in supported.items():
            pad = max(3, round(.1*row_height))
            right_limits = [min(item['line_x_at_row_edges']) - pad for item in values] + [parent[1]]
            left_limits = [parent[0]] + [max(item['line_x_at_row_edges']) + pad for item in values]
            if any(right - left < 1.2 * row_height for left, right in zip(left_limits, right_limits)):
                continue
            for c, (left, right) in enumerate(zip(left_limits, right_limits), starting_col):
                overrides[r,c] = [left, right]
            for item in values:
                a, b = item['line_x_at_row_edges']
                top, bottom = rows[r]
                cv2.line(mask,(round(a),round(top)),(round(b),round(bottom)),255,2*pad+1)
        changes.append({'evidence':'annual_fish_opposed_cell_edges_and_visible_divider_trajectories',
                        'parent_bounds':parent, 'panel_columns':list(range(starting_col, starting_col+divider_count+1)),
                        'transect_header_box':transect_labels[0],
                        'divider_rows':[{'row': r, 'dividers':values} for r, values in supported.items()
                                        if (r,starting_col) in overrides],
                        'unresolved_rows':[r for r in range(header,len(rows)) if (r,starting_col) not in overrides],
                        'withheld_crossing_ocr_boxes':[]})
    mask = cv2.bitwise_and(mask, ink)
    return refined, overrides, cv2.dilate(mask,np.ones((3,3),np.uint8)), changes


def refine_swath_columns(img, rows, cols, boxes):
    mask = np.zeros(img.shape[:2], np.uint8)
    if len(rows) < 6 or not cols:
        return cols, mask, []
    top, bottom = max(0, int(rows[0][0])), min(img.shape[0], int(rows[-1][1]))
    header_end = rows[1][1]
    labels = {}
    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        token = re.sub(r'[^A-Z]', '', str(box.get('text') or '').upper())
        if top <= (y1+y2)/2 <= header_end and float(box.get('conf') or 0) >= .8:
            labels.setdefault(token, []).append(box)
    tr = labels.get('TR', []) + labels.get('TRANSECT', [])
    species, code, joined = (labels.get(token, []) for token in ('SPECIES', 'CODE', 'CODECOUNT'))
    if len(tr) != 1 or len(species) != 1 or len(code) + len(joined) != 1:
        return cols, mask, []
    tr, species, code = tr[0], species[0], (code or joined)[0]
    if joined:
        cx1, _, cx2, _ = code['bbox']
        count_left = (cx1 + cx2) / 2
        species_right = species['bbox'][2]
        count = code
    else:
        counts = [box for box in labels.get('COUNT', []) if box['bbox'][0] > code['bbox'][2]]
        if not counts:
            return cols, mask, []
        count = min(counts, key=lambda box: box['bbox'][0])
        count_left = count['bbox'][0]
        species_right = max(species['bbox'][2], code['bbox'][2])
    gaps = [(tr['bbox'][2], min(species['bbox'][0], code['bbox'][0]), [tr, species], False),
            (species_right, count_left, [species, code, count], bool(joined))]
    boundaries = [cols[0][0], *[right for _, right in cols]]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    changes = []
    for start, end, anchors, split_joined in gaps:
        if start >= end or any(start <= x <= end for x in boundaries):
            continue
        left, right = max(0, int(start)), min(img.shape[1], int(np.ceil(end)) + 1)
        height = bottom - top
        if right-left < 3 or height < 50:
            continue
        region = gray[top:bottom, left:right]
        ink = cv2.adaptiveThreshold(region,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,25,15)
        lines = cv2.HoughLinesP(ink,1,np.pi/1800,threshold=32,minLineLength=int(height*.4),maxLineGap=20)
        if lines is None:
            continue
        trajectories = []
        for x1,y1,x2,y2 in lines.reshape(-1,4):
            dy = abs(int(y2)-int(y1))
            if dy < .4*height or min(y1,y2) > .4*height or abs(int(x2)-int(x1)) > .025*dy:
                continue
            x = left + (int(x1)+int(x2))/2
            if start <= x <= end:
                trajectories.append((x, [int(x1)+left,int(y1)+top,int(x2)+left,int(y2)+top]))
        if not trajectories or np.ptp([x for x, _ in trajectories]) > 8:
            continue
        x = round(float(np.median([x for x, _ in trajectories])), 1)
        parent_bounds = next(([a,b] for a,b in cols if a+15 < x < b-15), None)
        if parent_bounds is None:
            continue
        segments = [coordinates for _, coordinates in trajectories]
        change = {'x': x, 'parent_bounds': parent_bounds, 'evidence': 'visible_swath_divider_between_printed_headers',
                  'header_boxes': anchors, 'supported_divider_segments': segments}
        if split_joined:
            change.update(compact_joined_header='CODECOUNT', joined_header_boxes=[code])
        changes.append(change)
        for x1,y1,x2,y2 in segments:
            cv2.line(mask,(x1,y1),(x2,y2),255,5)
    if changes:
        boundaries = sorted(boundaries + [item['x'] for item in changes])
        cols = [[a,b] for a,b in zip(boundaries[:-1], boundaries[1:])]
    return cols, mask, changes


def _opposed_cell_edges(cells, coordinate, tolerance, transpose=False):
    if transpose:
        cells = [(y1, x1, y2, x2) for x1, y1, x2, y2 in cells]
    lower = [cell for cell in cells if abs(cell[3] - coordinate) <= tolerance and cell[1] < coordinate - tolerance]
    upper = [cell for cell in cells if abs(cell[1] - coordinate) <= tolerance and cell[3] > coordinate + tolerance]
    return any(_overlap(a[0], a[2], b[0], b[2]) >= .6 * min(a[2] - a[0], b[2] - b[0])
               for a in lower for b in upper)


def _cryptic_divider_peaks(points, tolerance):
    groups = []
    for item in points:
        if not groups or item[0] - groups[-1][-1][0] > 3:
            groups.append([])
        groups[-1].append(item)
    return [max(group, key=lambda p: (len(p[1]), p[2])) for group in groups
            if group[-1][0] - group[0][0] <= 2 * tolerance]


def refine_cryptic_grid(img, rows, cols, cells, boxes, header_row):
    mask = np.zeros(img.shape[:2], np.uint8)
    if len(rows) < header_row + 5 or len(cols) < 4:
        return rows, cols, mask, []
    if not (0 <= rows[0][0] < rows[-1][1] <= img.shape[0]
            and 0 <= cols[0][0] < cols[-1][1] <= img.shape[1]):
        return rows, cols, mask, []
    header_top, header_bottom = rows[header_row]
    headers = [box for box in boxes if box.get('conf', 0) >= .65
               and header_top <= (box['bbox'][1] + box['bbox'][3]) / 2 < header_bottom]
    labels = {}
    for box in headers:
        token = str(box['text']).strip().upper()
        labels.setdefault(token.split(' ')[0], []).append(box)
    if not (all(key in labels for key in ('SECTION', 'SIDE', 'SIZE', 'COUNT'))
            and ('SPECIES' in labels or 'SP_CODE' in labels)
            and ('TRANSECT' in labels or 'TR' in labels)):
        return rows, cols, mask, []
    changes = []
    row_height = float(np.median([bottom - top for top, bottom in rows[header_row + 1:]]))
    tolerance = max(3.0, .13 * row_height)
    paired_headers = []
    for leading, trailing in ((labels.get('#', []), labels.get('TRANSECT', []) + labels.get('TR', [])),
                              (labels['SIDE'], labels.get('SPECIES', []) + labels.get('SP_CODE', []))):
        if len(leading) != 1 or len(trailing) != 1:
            continue
        first, second = leading[0], trailing[0]
        column = _best_index(first['bbox'][0], first['bbox'][2], cols)
        if column is None or column != _best_index(second['bbox'][0], second['bbox'][2], cols):
            continue
        paired_headers.append((column, first, second))
    if not paired_headers and not any(b - a >= 1.5 * row_height for a, b in rows[header_row + 1:]):
        return rows, cols, mask, []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    left, right = int(cols[0][0]), int(cols[-1][1])
    top, bottom = int(header_bottom), int(rows[-1][1])
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return rows, cols, mask, []
    geometry = [tuple(cell['bbox']) for cell in cells if cell.get('score', 0) >= .65]
    hmask = cv2.morphologyEx(ink[:, left:right], cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, round(width * .05)), 1)))
    horizontal_support = (hmask > 0).sum(axis=1) / width
    col_groups = [[bbox for bbox in geometry if a <= (bbox[0] + bbox[2]) / 2 < b] for a, b in cols[1:]]
    split_rows = rows[:header_row + 1]
    for lower, upper in rows[header_row + 1:]:
        points = []
        if upper - lower >= 1.5 * row_height:
            gap = .4 * row_height
            for y in range(int(np.ceil(lower + gap)), int(upper - gap) + 1):
                if horizontal_support[y] < .4:
                    continue
                support = [col for col, group in enumerate(col_groups, 1)
                           if (hmask[y, int(cols[col][0]) - left:int(cols[col][1]) - left] > 0).mean() >= .2
                           and _opposed_cell_edges(group, y, tolerance)]
                if len(support) >= 2:
                    points.append((y, support, horizontal_support[y]))
        boundaries = [lower]
        peaks = _cryptic_divider_peaks(points, tolerance)
        for y, support, strength in peaks:
            if any(other != y and abs(other - y) < .4 * row_height for other, _, _ in peaks):
                continue
            boundaries.append(float(y))
            change = {'y': y, 'parent_bounds': [lower, upper], 'supported_columns': support,
                      'ruled_ink_fraction': round(float(strength), 3),
                      'evidence': 'cryptic_horizontal_divider_with_opposed_s05_cell_edges'}
            changes.append(change)
            mask[y - 2:y + 3, left:right] |= hmask[y - 2:y + 3]
        boundaries.append(upper)
        split_rows.extend([a, b] for a, b in zip(boundaries[:-1], boundaries[1:]))

    vmask = cv2.morphologyEx(ink[top:bottom], cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, round(height * .03)))))
    vertical_support = (vmask > 0).sum(axis=0) / height
    row_groups = [[bbox for bbox in geometry if a <= (bbox[1] + bbox[3]) / 2 < b]
                  for a, b in split_rows[header_row + 1:]]
    col_splits = {}
    for column, first, second in paired_headers:
        l, r = cols[column]
        gap_left = max(int(np.ceil(first['bbox'][2])), int(l + 15))
        gap_right = min(int(second['bbox'][0]), int(r - 15))
        points = []
        for x in range(gap_left, gap_right + 1):
            if vertical_support[x] < .35:
                continue
            support = [ri for ri, group in enumerate(row_groups, header_row + 1)
                       if (vmask[int(split_rows[ri][0]) - top:int(split_rows[ri][1]) - top, x] > 0).mean() >= .2
                       and _opposed_cell_edges([bbox for bbox in group if l - 8 <= bbox[0] and bbox[2] <= r + 8],
                                               x, tolerance, transpose=True)]
            if len(support) >= 3:
                points.append((x, support, vertical_support[x]))
        peaks = _cryptic_divider_peaks(points, tolerance)
        if len(peaks) != 1 or column in col_splits:
            continue
        x, support, strength = peaks[0]
        col_splits[column] = float(x)
        changes.append({'x': x, 'parent_bounds': [l, r], 'header_boxes': [first, second],
                        'supported_rows': support, 'ruled_ink_fraction': round(float(strength), 3),
                        'evidence': 'cryptic_vertical_divider_with_opposed_s05_cell_edges'})
        mask[top:bottom, x - 2:x + 3] |= vmask[:, x - 2:x + 3]
    split_cols = []
    for col, (a, b) in enumerate(cols):
        middle = col_splits.get(col)
        split_cols.extend([[a, middle], [middle, b]] if middle is not None else [[a, b]])
    return split_rows, split_cols, cv2.dilate(mask, np.ones((3, 3), np.uint8)), changes


def _withhold_cryptic_crossing_ocr(boxes, changes, rows, header_row):
    if not changes:
        return boxes
    tolerance = .2 * float(np.median([b - a for a, b in rows[header_row + 1:]]))
    header_bottom = rows[header_row][1]
    retained = []
    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        crossing = [change for change in changes if
                    ('y' in change and y1 + tolerance < change['y'] < y2 - tolerance)
                    or ('x' in change and (y1 + y2) / 2 >= header_bottom
                        and x1 + tolerance < change['x'] < x2 - tolerance)]
        if crossing:
            crossing[0].setdefault('withheld_crossing_ocr_boxes', []).append(box)
        else:
            retained.append(box)
    return retained


def _annual_fish_ocr_pieces(boxes, rows, cols, overrides, changes, cfg, header):
    regular, pieces = [], []
    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        group = next((item for item in changes if
                      item['parent_bounds'][0] <= (x1+x2)/2 < item['parent_bounds'][1]), None)
        row = _best_index(y1, y2, rows)
        if group is None or row is None or row < header:
            regular.append(box)
            continue
        columns = group['panel_columns']
        fits = [c for c in columns if (bounds := overrides.get((row,c))) and
                bounds[0]-2 <= x1 < x2 <= bounds[1]+2]
        if len(fits) != 1:
            group['withheld_crossing_ocr_boxes'].append({'physical_row':row, **box})
            continue
        value = box['text'].strip()
        if value:
            pieces.append({'row':row, 'col':fits[0], 'text':value, 'conf':box['conf'],
                           'x':x1, 'split':'index_strip' if box.get('index_stripped') else None})
    return _assign_boxes(regular, rows, cols, cfg) + pieces


def improved_grid(img, cells, boxes, cfg, tdir, allow_reocr=True, geometry_transform=None):
    ys, xs, ink, lines_mask = ruling_lines(img)
    xs, dotted_mask, structure_changes = refine_dotted_columns(img, ys, xs, boxes)
    lines_mask = cv2.bitwise_or(lines_mask,cv2.dilate(dotted_mask,np.ones((3,3),np.uint8)))
    ink[lines_mask > 0] = 0
    source = "ruling_lines"
    rows = [[float(a), float(b)] for a, b in zip(ys[:-1], ys[1:]) if b - a > 15]
    cols = [[float(a), float(b)] for a, b in zip(xs[:-1], xs[1:]) if b - a > 15]
    if len(rows) < 3 or len(cols) < 2:
        rows = cluster_bounds(cells, "y", cfg["grid"]["row_tolerance"])
        cols = cluster_bounds(cells, "x", cfg["grid"]["col_tolerance"])
        source = "cell_detector_clustering"
    render=tdir.parent.parent/'render.json'
    family=str(cfg.get('survey_type') or (load_json(render).get('source','') if render.exists() else '')).upper()
    if geometry_transform is not None:
        rows, cols, ink, lines_mask, changes = geometry_transform(img, rows, cols, cells, boxes, ink, lines_mask, family)
        structure_changes.extend(changes)
    if re.search(r'(?:^|[\\/])(?:SBS_)?FROND[ _]DENSITY(?:[_ .]|$)', family) and rows and cols:
        cols, faint_mask, changes = refine_faint_header_columns(img, rows, cols, cells, boxes)
        structure_changes.extend(changes)
        lines_mask = cv2.bitwise_or(lines_mask, faint_mask)
        ink[faint_mask > 0] = 0
    swath_headers = family.removeprefix('SBS_') in {'SWATH', 'BENTHIC_SWATH'}
    if swath_headers:
        cols, swath_mask, changes = refine_swath_columns(img, rows, cols, boxes)
        structure_changes.extend(changes)
        lines_mask = cv2.bitwise_or(lines_mask, swath_mask)
        ink[swath_mask > 0] = 0
    annual_fish_rows, annual_fish_changes = {}, []
    if family == 'BENTHIC_FISH' and rows and cols:
        annual_header = _detect_header_row(_assign_boxes(boxes, rows, cols, cfg), len(rows))
        cols, annual_fish_rows, section_mask, annual_fish_changes = refine_annual_fish_columns(
            img, rows, cols, cells, boxes, annual_header)
        structure_changes.extend(annual_fish_changes)
        lines_mask = cv2.bitwise_or(lines_mask, section_mask)
        ink[section_mask > 0] = 0
    elif _uses_fish_section_recovery(family):
        xs2,section_changes=refine_section_columns(rows,[cols[0][0]]+[b for a,b in cols],cells,boxes) if cols else ([],[])
        if section_changes:
            cols=[[a,b] for a,b in zip(xs2[:-1],xs2[1:])];structure_changes+=section_changes
            section_mask=supported_section_mask(img,rows,section_changes)
            lines_mask=cv2.bitwise_or(lines_mask,section_mask);ink[section_mask>0]=0
    if family.removeprefix('SBS_') in {'CRYPTIC_FISH', 'BENTHIC_CRYPTIC_FISH'} and rows and cols:
        header = _detect_header_row(_assign_boxes(boxes, rows, cols, cfg), len(rows))
        rows, cols, cryptic_mask, changes = refine_cryptic_grid(img, rows, cols, cells, boxes, header)
        structure_changes.extend(changes)
        lines_mask = cv2.bitwise_or(lines_mask, cryptic_mask)
        ink[cryptic_mask > 0] = 0
        boxes = _withhold_cryptic_crossing_ocr(boxes, changes, rows, header)
    cv2.imwrite(str(tdir / "ink.png"), ink)

    joined_header_splits=[change for change in structure_changes if change.get('compact_joined_header')]
    if annual_fish_changes:
        header_row = annual_header
    else:
        pre = _assign_boxes(boxes, rows, cols, cfg, joined_header_splits, swath_headers)
        header_row = _detect_header_row(pre, len(rows))
    index_col = _detect_index_column(boxes, rows, cols, header_row)
    boxes2, index_actions = _strip_index(boxes, rows, index_col, header_row)
    pieces = (_annual_fish_ocr_pieces(boxes2, rows, cols, annual_fish_rows, annual_fish_changes, cfg, header_row)
              if annual_fish_changes else _assign_boxes(boxes2, rows, cols, cfg, joined_header_splits, swath_headers))
    # Where the row number was read on its own, cut right after it; elsewhere use the column-wide estimate,
    # which can clip handwriting that starts close to the printed number.
    row_cut = {}
    for act in index_actions:
        if act["action"] == "removed_index":
            ri = _best_index(act["bbox"][1], act["bbox"][3], rows)
            if ri is not None:
                row_cut[ri] = min(act["bbox"][2] + 2, index_col["x2"])

    by_cell = {}
    for p in pieces:
        by_cell.setdefault((p["row"], p["col"]), []).append(p)

    cell_list = []
    recovered_section=bool(annual_fish_changes) or any(
        c.get('evidence')=='opposed_detected_cell_edges_across_rows' for c in structure_changes)
    annual_panel_columns = {column for change in annual_fish_changes for column in change['panel_columns']}
    for r, (ry1, ry2) in enumerate(rows):
        for c, nominal in enumerate(cols):
            row_bounds = annual_fish_rows.get((r,c))
            unresolved_annual_panel = r >= header_row and c in annual_panel_columns and row_bounds is None
            cx1, cx2 = row_bounds or nominal
            x1 = row_cut.get(r, cx1) if (c == 0 and index_col and r > header_row) else cx1
            invalid_index_crop = geometry_transform is not None and x1 >= cx2
            if invalid_index_crop:
                structure_changes.append({'row': r, 'col': c, 'proposed_left': x1, 'right': cx2,
                                          'evidence': 'rejected_inverted_index_cut'})
                x1 = cx1
            ps = sorted(by_cell.get((r, c), []), key=lambda p: p["x"])
            inner = ink[int(ry1) + 3:int(ry2) - 3, int(x1) + 3:int(cx2) - 3]
            ink_ratio = float((inner > 0).mean()) if inner.size else 0.0
            frame_only=False
            if recovered_section and r>header_row and not ps:
                from ..ink import ink_evidence
                crop=img[max(0,int(ry1)):int(ry2),max(0,int(x1)):int(cx2)]
                if crop.size and min(crop.shape[:2])>=7:
                    crop=crop.copy();crop[lines_mask[max(0,int(ry1)):int(ry2),max(0,int(x1)):int(cx2)]>0]=255
                    frame_only=ink_evidence(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),strict_frame_segments=True)['empty_candidate']
                    if frame_only:ink_ratio=0
            if unresolved_annual_panel:
                frame_only, ink_ratio = True, 0.0
            if invalid_index_crop and not ps:
                frame_only, ink_ratio = True, 0.0
            cell_list.append({
                "row": r, "col": c, "bbox": [x1, ry1, cx2, ry2],
                "text_page": " ".join(p["text"] for p in ps),
                "conf_page": min((p["conf"] for p in ps), default=0.0),
                "split": sorted({p["split"] for p in ps if p["split"]}),
                "ink": round(ink_ratio, 4),
                "frame_only_blank":frame_only,
                **({'panel_geometry_status':'unresolved_annual_fish_divider'} if unresolved_annual_panel else
                   {'panel_geometry_status':'annual_fish_row_divider_supported'} if row_bounds else {}),
            })

    review = cfg["export"]["conf_review"]
    todo = [c for c in cell_list if c["row"] > header_row and c["ink"] > 0.004
            and (cfg.get('grid',{}).get('reocr_scope')=='all_inked' or not c["text_page"] or c["conf_page"] < review or c["split"])]
    rec = _reocr_cells(img, lines_mask, todo, cfg) if allow_reocr else {}
    for i, c in enumerate(todo):
        if i in rec:
            c["text_cell"], c["conf_cell"] = rec[i]
            c['reocr_attempted'] = True
        else:
            c['reocr_attempted'] = False
    for c in cell_list:
        if c.get('ensemble_selection'):
            c.update(c.pop('ensemble_selection'))
            continue
        tc, cc = c.get("text_cell", ""), c.get("conf_cell", 0.0)
        # Text from a split or prefix-stripped box is unreliable, so a passable crop-level read wins.
        prefer_crop = bool(c["split"]) and cc >= cfg["export"]["conf_pass_rate"]
        if tc and (cc > c["conf_page"] or prefer_crop):
            c["text"], c["conf"], c["source"] = tc, cc, "cell_reocr"
        else:
            c["text"], c["conf"], c["source"] = c["text_page"], c["conf_page"], "page_ocr" if c["text_page"] else "none"

    continuations = _continuation_lines(cell_list, rows, tdir)
    return {"grid_source": source, "row_bounds": rows, "col_bounds": cols, "n_rows": len(rows), "n_cols": len(cols),
            "header_row": header_row, "index_column": index_col, "index_actions": index_actions, "structure_changes": structure_changes,
            "n_reocr": len(todo) if allow_reocr else 0, "reocr_suppressed": len(todo) if not allow_reocr else 0,
            "continuations": continuations, "cells": cell_list}


def _continuation_lines(cell_list, rows, tdir):
    """A last-row cell ending in a separator (',', '-', '&') continues on a line written below the table border."""
    page_ocr = tdir.parent / "page_ocr.json"
    if not page_ocr.exists() or not rows:
        return []
    ox, oy = load_json(tdir / "crop.json")["offset"]
    last = len(rows) - 1
    row_h = float(np.median([b - a for a, b in rows]))
    bottom = rows[-1][1]
    out = []
    for c in cell_list:
        if c["row"] != last or not re.search(r"[,&\-]\s*$", c.get("text") or ""):
            continue
        x1, _, x2, _ = c["bbox"]
        for b in load_json(page_ocr)["boxes"]:
            bx1, by1, bx2, by2 = [v - o for v, o in zip(b["bbox"], (ox, oy, ox, oy))]
            cx = (bx1 + bx2) / 2
            if x1 <= cx <= x2 and bottom - 0.3 * row_h <= by1 <= bottom + row_h and by2 > bottom:
                c["continuation"] = b["text"].strip()
                c["text"] = f"{c['text'].rstrip()} {b['text'].strip()}"
                out.append({"row": c["row"], "col": c["col"], "appended": b["text"].strip()})
                break
    return out

