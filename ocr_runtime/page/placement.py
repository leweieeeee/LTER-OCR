from collections import defaultdict

import cv2

import numpy as np

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.layout import panel_columns

def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def local_boxes(page_boxes, bbox):
    x, y = bbox[:2]
    result = []
    for i, box in enumerate(page_boxes):
        b = box['bbox']
        if area(intersection(b, bbox)) <= 0:
            continue
        result.append(dict(box, page_box_id=i, bbox=[b[0]-x, b[1]-y, b[2]-x, b[3]-y],
                           poly=[[p[0]-x, p[1]-y] for p in box.get('poly', [])]))
    return result


def ink_distribution(box, cells, ink):
    b = box['bbox']
    h, w = ink.shape
    x1, y1, x2, y2 = max(0, int(np.floor(b[0]))), max(0, int(np.floor(b[1]))), \
        min(w, int(np.ceil(b[2]))+1), min(h, int(np.ceil(b[3]))+1)
    if x1 >= x2 or y1 >= y2:
        return 0, []
    region = (ink[y1:y2, x1:x2] > 0).astype(np.uint8)
    poly = box.get('poly', [])
    if len(poly) >= 3:
        mask = np.zeros(region.shape, np.uint8)
        points = np.asarray([[round(x-x1), round(y-y1)] for x, y in poly], np.int32)
        cv2.fillPoly(mask, [points], 1)
        region &= mask
    total = cv2.countNonZero(region)
    if not total:
        return 0, []
    shares = []
    for key, c in cells.items():
        cb = c['bbox']
        if area(intersection(b, cb)) <= 0:
            continue
        left, top = max(x1, int(np.ceil(cb[0]+3))), max(y1, int(np.ceil(cb[1]+3)))
        right, bottom = min(x2, int(np.floor(cb[2]-3))), min(y2, int(np.floor(cb[3]-3)))
        if left >= right or top >= bottom:
            continue
        pixels = cv2.countNonZero(region[top-y1:bottom-y1, left-x1:right-x1])
        if pixels:
            shares.append((pixels / total, key, pixels))
    return total, sorted(shares, reverse=True)


def place(grid, boxes, table_bbox, ink=None):
    cells = {(c['row'], c['col']): c for c in grid['cells']}
    by_cell = defaultdict(list)
    crossing = defaultdict(list)
    unplaced, decisions = [], []
    width, height = table_bbox[2]-table_bbox[0], table_bbox[3]-table_bbox[1]
    for box in boxes:
        b = box['bbox']
        base = {'id': box['page_box_id'], 'bbox': b, 'text': box.get('text', ''), 'conf': box.get('conf', 0)}
        if not area(b) or not (0 <= b[0] < b[2] <= width and 0 <= b[1] < b[3] <= height):
            unplaced.append(dict(base, reason='crosses_table_edge', candidates=[]))
            continue
        matches = []
        for key, cell in cells.items():
            cb = cell['bbox']
            overlap = area(intersection(b, cb)) / area(b)
            if overlap >= .06:
                matches.append((overlap, key))
        matches.sort(reverse=True)
        if not matches:
            unplaced.append(dict(base, reason='outside_grid_or_printed_index', candidates=[]))
            continue
        best, key = matches[0]
        second = matches[1][0] if len(matches) > 1 else 0
        decision = 'overlap'
        if best < .70 or second > .20:
            total, shares = ink_distribution(box, cells, ink) if ink is not None else (0, [])
            ink_best = shares[0][0] if shares else 0
            ink_second = shares[1][0] if len(shares) > 1 else 0
            if (total >= 12 and ink_best >= .68 and ink_second <= .25 and
                    shares[0][1] in {k for _, k in matches}):
                key = shares[0][1]
                decision = 'ink_within_cell'
                decisions.append({'id': box['page_box_id'], 'decision': decision, 'row': key[0], 'col': key[1],
                                  'strict_best': round(best, 3), 'strict_second': round(second, 3),
                                  'ink_pixels': total, 'ink_best': round(ink_best, 3), 'ink_second': round(ink_second, 3)})
            else:
                candidates = [{'row': k[0], 'col': k[1], 'fraction': round(v, 3)} for v, k in matches]
                ink_candidates = [{'row': k[0], 'col': k[1], 'fraction': round(v, 3), 'pixels': n}
                                  for v, k, n in shares]
                unplaced.append(dict(base, reason='crosses_cell_boundaries', candidates=candidates,
                                     ink_pixels=total, ink_candidates=ink_candidates))
                for _, k in matches:
                    crossing[k].append(box['page_box_id'])
                continue
        by_cell[key].append(dict(base, placement=decision))
    for key, c in cells.items():
        selected = sorted(by_cell[key], key=lambda b: ((b['bbox'][1]+b['bbox'][3])//2, b['bbox'][0]))
        if c['row'] <= grid['header_row']:
            c['reading_evidence'] = {'page_box_ids': [b['id'] for b in selected],
                                     'crossing_box_ids': crossing[key], 'header_from_page': True}
            continue
        if len(selected) > 1:
            selected.sort(key=lambda b: b['bbox'][0])
        text = ' '.join(b['text'].strip() for b in selected if b['text'].strip())
        conf = min((float(b['conf']) for b in selected), default=0.0)
        c.update(text_page=text, conf_page=conf, text=text, conf=conf, source='page_ocr' if text else 'none',
                 reocr_attempted=False, reading_evidence={'page_box_ids': [b['id'] for b in selected],
                 'crossing_box_ids': crossing[key], 'header_from_page': False})
    return {'unplaced': unplaced, 'placement_decisions': decisions,
            'assigned_box_count': sum(len(x) for x in by_cell.values())}


def image_evidence(cell, ink):
    x1, y1, x2, y2 = map(lambda v: int(round(v)), cell['bbox'])
    h, w = ink.shape
    x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
    if x2-x1 < 7 or y2-y1 < 7:
        return {'usable': False, 'ink_pixels': 0, 'blank': False, 'reason': 'invalid_cell_crop'}
    pad = max(3, round(min(x2-x1, y2-y1) * .07))
    region = ink[y1+pad:y2-pad, x1+pad:x2-pad]
    if not region.size:
        return {'usable': False, 'ink_pixels': 0, 'blank': False, 'reason': 'empty_cell_crop'}
    n, _, stats, _ = cv2.connectedComponentsWithStats((region > 0).astype(np.uint8))
    components = [tuple(map(int, stats[i])) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 3]
    pixels = sum(c[cv2.CC_STAT_AREA] for c in components)
    threshold = max(8, round(region.size * .0008))
    long_lines = [c for c in components if c[cv2.CC_STAT_HEIGHT] >= .75*region.shape[0]
                  and c[cv2.CC_STAT_WIDTH] <= .16*region.shape[0]]
    return {'usable': True, 'ink_pixels': pixels, 'blank': pixels < threshold,
            'threshold': threshold, 'line_like': bool(long_lines), 'component_count': len(components),
            'crop_bbox': [x1, y1, x2, y2], 'reason': 'image_checked'}


def emit_cells(folder, page, table, table_bbox, grid, arrow_grid, ink, row_records):
    _, names = _column_names(grid)
    try:
        panels = panel_columns(grid)
    except (ValueError, IndexError, TypeError):
        panels = []
    panel_for = {col: p for p, cols in enumerate(panels) for col in cols}
    emitted_rows = set()
    if '_row' in row_records.columns:
        emitted_rows = {int(r['_row']) for _, r in row_records.iterrows()
                        if str(r.get('_table')) == table and str(r.get('_page')) == page}
    arrows = {(c['row'], c['col']): c for c in arrow_grid['cells']}
    original = {(c['row'], c['col']): c for c in grid['cells']}
    ox, oy = table_bbox[:2]
    rows = []
    for (r, col), c in sorted(original.items()):
        if r <= grid['header_row'] or col >= len(names):
            continue
        a = arrows.get((r, col), c)
        evidence = image_evidence(c, ink)
        direct = c.get('text', '')
        raw_present = bool(direct) or (evidence['usable'] and evidence['blank'])
        raw = direct if raw_present else None
        source_row = a.get('filled_from_row') if a.get('filled_by') else None
        source_col = col if source_row is not None else None
        source_cell = arrows.get((source_row, source_col), {}) if source_row is not None else {}
        value = a.get('text', '')
        state = ('arrow' if source_row is not None else 'unresolved_arrow' if a.get('unresolved_arrow') else
                 'read' if value else 'blank' if raw_present and evidence['blank'] else 'unavailable')
        value_present = r in emitted_rows and state not in {'unavailable', 'unresolved_arrow'}
        b = c['bbox']
        rows.append({'page': page, 'table': table, 'panel': panel_for.get(col), 'row': r, 'col': col,
                     'field': names[col], 'bbox': b, 'page_bbox': [b[0]+ox, b[1]+oy, b[2]+ox, b[3]+oy],
                     'row_bounds': grid['row_bounds'][r], 'col_bounds': grid['col_bounds'][col],
                     'raw': raw, 'raw_present': raw_present, 'value': value if value_present else None,
                     'value_present': value_present, 'source': c.get('source'), 'state': state,
                     'source_row': source_row, 'source_col': source_col, 'source_panel': panel_for.get(source_col),
                     'source_value': source_cell.get('text') if source_row is not None else None,
                     'availability_reason': ('observed_reading' if direct else 'observed_blank' if raw_present else
                                             'ink_without_reading' if evidence['usable'] else evidence['reason']),
                     'read_evidence': dict(c.get('reading_evidence', {}), image=evidence),
                     'panel_geometry_status': c.get('panel_geometry_status')})
    return rows

