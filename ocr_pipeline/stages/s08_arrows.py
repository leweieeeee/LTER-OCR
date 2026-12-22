import re

import cv2

import numpy as np

from pathlib import Path

from ..common import clear_dir, load_json, page_dirs, save_json, table_dirs

from ..null_policy import is_null

CRYPTIC_SIDE_LITERALS = {'I', 'O', '1', '0'}


CRYPTIC_REPEAT_HEAD_FIELDS = {
    'TR': r'[0-9]*[1-9][0-9]*', 'TRANSECT': r'[0-9]*[1-9][0-9]*',
    'SPECIES': r'(?:[A-Z]{2,8}|NO\s*FISH)', 'SPCODE': r'(?:[A-Z]{2,8}|NO\s*FISH)',
    'SIZE': r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)', 'SIZECM': r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)',
    'COUNT': r'[0-9]+',
}


def _segments(row):
    """(start, end) of ink runs along one image row."""
    on = np.flatnonzero(row > 0)
    if on.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(on) > 2)
    starts = np.r_[on[0], on[breaks + 1]]
    ends = np.r_[on[breaks], on[-1]]
    return list(zip(starts, ends))


def _stroke_runs(strip, max_px, max_drift, gap, min_len):
    """Runs of y where the strip holds exactly one thin ink segment whose x drifts smoothly.

    Digits produce several segments per row or jump sideways; a hand-drawn shaft is one stroke that
    moves slowly. Gaps up to `gap` px are bridged (ruling lines were removed from the ink mask).
    """
    runs, start, last, last_x = [], None, None, None
    for y in range(strip.shape[0]):
        segs = _segments(strip[y])
        if len(segs) != 1 or segs[0][1] - segs[0][0] + 1 > max_px:
            continue
        x = (segs[0][0] + segs[0][1]) / 2
        if start is not None and (y - last > gap or abs(x - last_x) > max_drift * max(1, y - last)):
            runs.append((start, last))
            start = None
        if start is None:
            start = y
        last, last_x = y, x
    if start is not None:
        runs.append((start, last))
    return [(a, b) for a, b in runs if b - a >= min_len]


def _is_value(cell, cfg):
    t = (cell.get("text") or "").strip()
    return bool(t) and cell.get("conf", 0) >= cfg["export"]["conf_pass_rate"] and t not in cfg["arrows"]["arrow_like_text"]


def _visual_arrowhead(strip, start, end, row_h, max_stroke):
    """Require two diagonal arms meeting a thin shaft near its endpoint.

    A printed/dotted vertical divider can satisfy _stroke_runs; it cannot supply
    this positive arrowhead evidence by itself. Coordinates are strip-local.
    """
    def down(image,a,b):
        samples=[]
        for y in range(max(a,int(b-row_h*.5)),min(b+1,image.shape[0])):
            segments=_segments(image[y])
            if len(segments)==1 and segments[0][1]-segments[0][0]+1<=max_stroke:
                samples.append(sum(segments[0])/2)
        if not samples:return None
        shaft=float(np.median(samples));radius=max(8,int(row_h*.6))
        left=max(0,int(shaft-radius));right=min(image.shape[1],int(shaft+radius)+1)
        top=max(0,int(b-row_h*.5));bottom=min(image.shape[0],int(b+row_h*.85)+1)
        patch=image[top:bottom,left:right]
        if not patch.size:return None
        minimum=max(4,int(row_h*.12));tolerance=max(3,row_h*.14)
        lines=cv2.HoughLinesP(patch,1,np.pi/180,threshold=max(4,minimum),minLineLength=minimum,maxLineGap=2)
        if lines is None:return None
        arms=[]
        for x1,y1,x2,y2 in lines.reshape(-1,4):
            dx=abs(x2-x1);dy=abs(y2-y1)
            if dx<minimum or dy<minimum or not .35<=dy/max(dx,1)<=3:continue
            upper,tip=((x1+left,y1+top),(x2+left,y2+top)) if y1<y2 else ((x2+left,y2+top),(x1+left,y1+top))
            if abs(tip[0]-shaft)>tolerance or not b-row_h*.3<=tip[1]<=b+row_h*.85:continue
            side=-1 if upper[0]<shaft-minimum else 1 if upper[0]>shaft+minimum else 0
            if side:arms.append((side,upper,tip))
        for side,u,t in arms:
            for other,v,s in arms:
                if side==other or abs(t[0]-s[0])>tolerance or abs(t[1]-s[1])>tolerance:continue
                return {'shaft_x':round(shaft,2),'tip_y':int(round((t[1]+s[1])/2)),
                        'arms':[[list(u),list(t)],[list(v),list(s)]]}
        return None
    result=down(strip,start,end)
    if result:return {**result,'head_end':'bottom'}
    flipped=down(np.flipud(strip).copy(),strip.shape[0]-1-end,strip.shape[0]-1-start)
    if flipped:return {**flipped,'tip_y':strip.shape[0]-1-flipped['tip_y'],'head_end':'top'}
    return None


def _requires_visual_head(run_dir,cfg):
    family=cfg.get('survey_type')
    if not family:
        render=Path(run_dir)/'render.json'
        family=Path(load_json(render).get('source','')).parent.name if render.exists() else ''
    canonical=lambda v:str(v).strip().upper().removeprefix('SBS_').replace(' ','_')
    aliases={'BENTHIC_QUADS':'QUAD','BENTHIC_FISH':'FISH','BENTHIC_KELP':'KELP',
             'BENTHIC_CRYPTIC_FISH':'CRYPTIC_FISH'}
    policy_family=lambda value:aliases.get(canonical(value),canonical(value))
    return policy_family(family) in {policy_family(v) for v in cfg['arrows'].get('require_visual_arrowhead_for_surveys',[])}


def _cryptic_column_heading(grid,col,cfg):
    family=str(cfg.get('survey_type') or '').strip().upper().removeprefix('SBS_')
    if family not in {'CRYPTIC_FISH','BENTHIC_CRYPTIC_FISH'}:
        return ''
    header_row=grid.get('header_row',0)
    header=next((str(cell.get('text') or '') for cell in grid.get('cells',[])
                 if cell.get('row')==header_row and cell.get('col')==col),'')
    return ''.join(character for character in header.upper() if character.isalnum())


def _cryptic_terminal_head(heads, row, row_h):
    top, bottom = row
    matches = [head for head in heads if head['head_end'] == 'bottom'
               and head['shaft_start_y'] < top - .15 * row_h
               and top + .15 * (bottom - top) < head['tip_y'] < bottom]
    return matches[0] if len(matches) == 1 else None


def _terminal_head_has_anchor(head, previous, anchor, rows, group_start, cfg, cryptic_side):
    if (group_start or not previous or not anchor or previous.get('source_row') != anchor['row']
            or previous.get('state') != 'arrow' or anchor['conf'] < cfg['export']['conf_pass_rate']):
        return False
    literal = str(anchor['text']).strip()
    valid = (literal.upper() in CRYPTIC_SIDE_LITERALS if cryptic_side else literal.isascii() and literal.isdigit())
    if not valid:
        return False
    top, bottom = rows[previous['row']]
    overlap = max(0, bottom - max(top, head['shaft_start_y']))
    return overlap >= cfg['arrows']['min_coverage'] * (bottom - top)


def _connected_bottom_head(strip, start, end, row_h, max_stroke):
    samples = [sum(parts[0]) / 2 for y in range(max(start, int(end - row_h * .65)), end + 1)
               if len(parts := _segments(strip[y])) == 1 and parts[0][1] - parts[0][0] + 1 <= max_stroke]
    if not samples:
        return None
    shaft = float(np.median(samples))
    top, bottom = max(0, int(end - .68 * row_h)), min(strip.shape[0], int(end + .68 * row_h) + 1)
    left, right = max(0, int(shaft - .6 * row_h)), min(strip.shape[1], int(shaft + .6 * row_h) + 1)
    n, labels, components, _ = cv2.connectedComponentsWithStats(strip[top:bottom, left:right])
    matches = []
    for i in range(1, n):
        _, y, _, height, _ = components[i]
        stem_length = max(5, int(.17 * row_h))
        if height < 2 * stem_length:
            continue
        spans = [np.flatnonzero(labels[q] == i) + left for q in range(y, y + height)]
        if not all(len(p) and p[-1] - p[0] + 1 <= max_stroke and abs(float(p.mean()) - shaft) <= .16 * row_h
                   for p in spans[:stem_length]):
            continue
        spread = .085 * row_h
        tip = spans[-1]
        if (not any(len(p) and p[0] <= shaft - spread and p[-1] >= shaft + spread for p in spans[stem_length:-1])
                or tip[-1] - tip[0] + 1 > max_stroke or abs(float(tip.mean()) - shaft) > .23 * row_h):
            continue
        tip_y = int(top + y + height - 1)
        if abs(tip_y - end) <= .52 * row_h:
            matches.append({'tip_y': tip_y, 'shaft_x': shaft, 'head_end': 'bottom'})
    return matches[0] if len(matches) == 1 else None


def _detection_evidence(head, a, b, xa, ytop):
    return {'head_end': head['head_end'], 'tip_y': head['tip_y'] + ytop, 'shaft_x': head['shaft_x'] + xa,
            'shaft_start_y': a + ytop, 'shaft_end_y': b + ytop}


def _repeated_cryptic_bottom_head(strip, start, end, row_h, max_stroke):
    windows = range(end - round(.6 * row_h), end + round(.4 * row_h) + 1, max(2, round(.045 * row_h)))
    heads = []
    for stop in windows:
        if not start < stop < strip.shape[0]:
            continue
        head = _visual_arrowhead(strip, start, stop, row_h, max_stroke)
        if (head and head['head_end'] == 'bottom'
                and end - .3 * row_h <= head['tip_y'] <= end + .65 * row_h):
            heads.append((stop, head))
    for _, head in heads:
        matches = [stop for stop, other in heads if abs(other['tip_y'] - head['tip_y']) <= .14 * row_h
                   and abs(other['shaft_x'] - head['shaft_x']) <= .2 * row_h]
        if len(matches) >= 3 and matches[-1] - matches[0] >= .1 * row_h:
            return {**head, 'agreeing_window_ends': matches}
    return None


def _cryptic_recovered_arrow_rows(heading, head, start, end, rows, cells, header, col, xa, ytop, group_starts, cfg):
    top, tip = start + ytop, head['tip_y'] + ytop
    hit = []
    for r in range(header + 1, len(rows)):
        y1, y2 = rows[r]
        overlap = max(0, min(tip, y2) - max(top, y1)) / (y2 - y1)
        terminal = y1 <= tip < y2
        if overlap >= (.25 if terminal else .4):
            hit.append((r, overlap, terminal))
    if len(hit) < 2 or hit[0][0] <= header + 1:
        return {}
    anchor_row = hit[0][0] - 1
    anchor_cell = cells[anchor_row, col]
    literal = str(anchor_cell.get('text') or '').strip()
    page_literal = str(anchor_cell.get('text_page') or '').strip()
    threshold = cfg['export']['conf_pass_rate']
    supported = (bool(re.fullmatch(CRYPTIC_REPEAT_HEAD_FIELDS[heading], literal, re.I))
                 and literal == page_literal and anchor_cell.get('conf', 0) >= threshold)
    anchor = {'text': literal, 'conf': anchor_cell.get('conf', 0), 'row': anchor_row} if supported else None
    glyphs = set(cfg['arrows']['arrow_like_text'])
    visited = {}
    for r, overlap, terminal in hit:
        cell = cells[r, col]
        text = str(cell.get('text') or '').strip()
        page_text = str(cell.get('text_page') or '').strip()
        conf = float(cell.get('conf') or 0)
        if r in group_starts or cell.get('frame_only_blank') or (text and is_null(text)):
            return {}
        terminal_noise = terminal and conf < threshold
        if page_text and page_text not in glyphs and (not terminal_noise or len(page_text) != 1):
            return {}
        if text and text != '1' and text not in glyphs and (not terminal_noise or len(text) != 1):
            return {}
        visited[r] = {'anchor': anchor, 'overlap': round(overlap, 3)}
    proof = {**_detection_evidence(head, start, end, xa, ytop), 'kind': 'repeated_window_bottom_head',
             'anchor_row': anchor_row,
             'anchor_literal': literal, 'anchor_page_literal': page_literal, 'anchor_supported': supported,
             'agreeing_window_ends': [window + ytop for window in head['agreeing_window_ends']]}
    return {r: {**state, 'proof': proof} for r, state in visited.items()}


def _cryptic_headless_shaft_rows(strip, gray, start, end, rows, hdr, col_bounds, xa, ytop, row_h, max_stroke):
    samples = {}
    for y in range(start, end + 1):
        segments = _segments(strip[y])
        if len(segments) == 1 and segments[0][1] - segments[0][0] + 1 <= max_stroke:
            x = float(sum(segments[0]) / 2)
            if .12 * strip.shape[1] < x < .88 * strip.shape[1]:
                samples[y + ytop] = x + xa
    profiles = []
    trajectory = []
    for r in range(hdr + 1, len(rows)):
        top, bottom = rows[r]
        a, b = int(np.ceil(top + .12 * row_h)), int(bottom - .12 * row_h)
        inside = [(y, samples[y]) for y in range(a, b) if y in samples]
        if b <= a or len(inside) < .72 * (b - a):
            continue
        trajectory.extend(inside)
        profiles.append({'row': r, 'interior_sample_count': len(inside), 'interior_height': b - a,
                         'median_x': float(np.median([x for _, x in inside]))})
    if len(profiles) < 3 or any(b['row'] != a['row'] + 1 for a, b in zip(profiles, profiles[1:])):
        return {}
    medians = [p['median_x'] for p in profiles]
    steps = np.diff(medians)
    drift = medians[-1] - medians[0]
    if (abs(drift) < .07 * row_h or max(abs(steps)) > .3 * row_h
            or any(delta * np.sign(drift) < -.05 * row_h for delta in steps)):
        return {}
    crossings = []
    for profile in profiles[1:]:
        boundary = rows[profile['row']][0]
        upper = max((y for y in samples if y < boundary), default=None)
        lower = min((y for y in samples if y >= boundary), default=None)
        if (upper is None or lower is None or lower - upper > .25 * row_h
                or abs(samples[lower] - samples[upper]) > .12 * row_h):
            return {}
        crossings.append({'row_boundary_y': boundary, 'ink_gap_pixels': lower - upper,
                          'widthwise_jump_pixels': round(abs(samples[lower] - samples[upper]), 2)})
    left, right = [int(round(edge)) for edge in col_bounds]
    shaft_luma, rule_luma = [], []
    for y, x in trajectory:
        x = int(round(x))
        shaft_luma.append(int(gray[y, x-1:x+2].min()))
        borders = [gray[y, max(0, edge-3):min(gray.shape[1], edge+4)] for edge in (left, right)]
        rule_luma.append(min(int(band.min()) for band in borders if band.size))
    median_shaft, median_rule = map(float, (np.median(shaft_luma), np.median(rule_luma)))
    if median_rule > 125 or median_shaft < median_rule + 25:
        return {}
    return {'kind': 'continuous_handwritten_shaft_no_verified_head', 'shaft_start_y': start + ytop,
            'shaft_end_y': end + ytop, 'interior_row_profiles': profiles, 'boundary_crossings': crossings,
            'median_stroke_luma': median_shaft, 'median_column_rule_luma': median_rule}


def _connected_terminal_diagonal(strip, start, stop, shaft_x, row_h):
    radius = round(.65 * row_h)
    left, right = max(0, round(shaft_x) - radius), min(strip.shape[1], round(shaft_x) + radius + 1)
    patch = strip[start:stop, left:right]
    _, labels, _, _ = cv2.connectedComponentsWithStats(patch)
    stem = labels[:max(2, round(.16 * row_h)), round(shaft_x) - left]
    components = {int(label) for label in stem if label}
    if len(components) != 1:
        return None
    component = next(iter(components))
    mask = (labels == component).astype(np.uint8) * 255
    minimum = max(5, round(.16 * row_h))
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=minimum, minLineLength=minimum, maxLineGap=2)
    if lines is None:
        return None
    for line in lines.reshape(-1, 4):
        x1, y1, x2, y2 = map(int, line)
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if (.23 * row_h <= abs(x1 - x2) <= .65 * row_h and y2 - y1 >= .42 * row_h
                and abs(x1 + left - shaft_x) >= .27 * row_h and abs(x2 + left - shaft_x) <= .15 * row_h):
            return [[x1 + left, y1 + start], [x2 + left, y2 + start]]
    return None


def _cryptic_transect_singleton_run(strip, start, end, head, rows, cells, hdr, col, xa, ytop, row_h, group_starts, cfg):
    first = next((r for r in range(hdr + 2, len(rows) - 2) if rows[r][0] <= start + ytop < rows[r][1]), None)
    if first is None:
        return {}
    second, terminal = first + 1, first + 2
    anchor_row = first - 1
    anchor_cell, first_cell, second_cell, terminal_cell = (cells[r, col] for r in (anchor_row, first, second, terminal))
    literal = str(anchor_cell.get('text') or '').strip()
    terminal_mark = str(terminal_cell.get('text') or '').strip()
    if (not rows[terminal][0] <= end + ytop < rows[terminal][1] or {first, second, terminal} & group_starts
            or any(cell.get('frame_only_blank') for cell in (first_cell, second_cell, terminal_cell))
            or not re.fullmatch(CRYPTIC_REPEAT_HEAD_FIELDS['TRANSECT'], literal) or literal == '1'
            or literal != str(anchor_cell.get('text_page') or '').strip()
            or anchor_cell.get('conf', 0) < cfg['export']['conf_pass_rate']
            or str(first_cell.get('text') or '').strip() != '1' or str(first_cell.get('text_page') or '').strip() != '1'
            or str(second_cell.get('text') or '').strip() != '1' or second_cell.get('text_page')
            or second_cell.get('source') != 'cell_reocr' or terminal_mark not in cfg['arrows']['arrow_like_text']):
        return {}
    samples = {}
    for y in range(start, end + 1):
        segments = _segments(strip[y])
        if (len(segments) == 1 and segments[0][1] - segments[0][0] + 1 <= cfg['arrows']['max_stroke_px']):
            x = float(sum(segments[0]) / 2)
            if .15 * strip.shape[1] < x < .85 * strip.shape[1]:
                samples[y + ytop] = x
    profiles, crossings = [], []
    for r in (first, second):
        top, bottom = rows[r]
        inside = [x for y, x in samples.items() if top <= y < bottom]
        coverage = len(inside) / (bottom - top)
        if coverage < .58 or np.ptp(inside) > .2 * row_h:
            return {}
        profiles.append({'row': r, 'coverage': round(coverage, 3)})
        upper = max((y for y in samples if y < bottom), default=None)
        lower = min((y for y in samples if y >= bottom), default=None)
        if upper is None or lower is None or lower - upper > .27 * row_h or abs(samples[lower] - samples[upper]) > .12 * row_h:
            return {}
        crossings.append({'row_boundary_y': bottom, 'ink_gap_pixels': lower - upper,
                          'widthwise_jump_pixels': round(abs(samples[lower] - samples[upper]), 2)})
    terminal_top, terminal_bottom = rows[terminal]
    terminal_samples = [(y, x) for y, x in samples.items() if y >= terminal_top]
    if len(terminal_samples) < max(3, round(.07 * row_h)):
        return {}
    shaft_x = float(np.median([x for _, x in terminal_samples]))
    confirmed_tip = None
    safe_head = (head and terminal_top + .25 * (terminal_bottom - terminal_top) <= head['tip_y'] + ytop < terminal_bottom
                 and abs(head['shaft_x'] - shaft_x) <= .2 * row_h)
    if safe_head:
        confirmed_tip = head['tip_y'] + ytop
        diagonal = None
    else:
        diagonal = _connected_terminal_diagonal(strip, terminal_samples[0][0] - ytop, int(terminal_bottom) - ytop,
                                                shaft_x, row_h)
        if not diagonal:
            return {}
    proof = {'kind': 'cryptic_transect_continuous_singleton_run',
             'shaft_start_y': start + ytop, 'shaft_end_y': end + ytop, 'shaft_x': round(shaft_x + xa, 2),
             'anchor_row': anchor_row, 'anchor_literal': literal, 'anchor_supported': bool(safe_head),
             'interior_row_profiles': profiles, 'boundary_crossings': crossings, 'tip_y': confirmed_tip,
             'agreeing_window_ends': [y + ytop for y in head['agreeing_window_ends']] if safe_head else [],
             'terminal_diagonal': [[x + xa, y + ytop] for x, y in diagonal] if diagonal else None}
    anchor = {'text': literal, 'conf': anchor_cell['conf'], 'row': anchor_row} if safe_head else None
    if anchor:
        profiles.append({'row': terminal, 'coverage': round((confirmed_tip - terminal_top) / (terminal_bottom - terminal_top), 3)})
    return {p['row']: {'anchor': anchor, 'overlap': p['coverage'], 'proof': proof} for p in profiles}


def _size_arrow_mark(cell, arrow_like_text):
    text = str(cell.get('text') or '').strip()
    return (not text or text in arrow_like_text
            or (text == '1' and cell.get('source') == 'cell_reocr' and not cell.get('text_page')))


def _cryptic_size_null_runs(strip, runs, rows, cells, hdr, col, row_h, xa, ytop, cfg):
    for a, b in runs:
        start = next((r for r in range(hdr + 2, len(rows)) if rows[r][0] <= a + ytop < rows[r][1]), None)
        if start is None:
            continue
        anchor = cells[start - 1, col]
        literal = str(anchor.get('text') or '').strip()
        if not literal or not is_null(literal) or anchor.get('conf', 0) < cfg['export']['conf_pass_rate']:
            continue
        head = _connected_bottom_head(strip, a, b, row_h, cfg['arrows']['max_stroke_px'])
        if not head:
            continue
        end = head['tip_y'] + ytop
        if any(not _size_arrow_mark(cells[r, col], cfg['arrows']['arrow_like_text'])
               for r in range(start, len(rows)) if rows[r][0] < end):
            continue
        yield {**_detection_evidence(head, a, b, xa, ytop), 'anchor_row': start - 1, 'anchor_text': literal}


def _cryptic_short_side_heads(strip, rows, cells, hdr, col, row_h, xa, ytop, cfg):
    acfg = cfg['arrows']
    matches = {}
    runs = _stroke_runs(strip, acfg['max_stroke_px'], acfg['max_drift_px'], gap=int(.3 * row_h),
                        min_len=int(.65 * row_h))
    for a, b in runs:
        r = next((r for r in range(hdr + 2, len(rows)) if rows[r][0] <= b + ytop < rows[r][1]), None)
        if r is None:
            continue
        anchor, cell = cells[r - 1, col], cells[r, col]
        source = str(anchor.get('text') or '').strip().upper()
        target = str(cell.get('text') or '').strip().upper()
        alternate = str(cell.get('text_cell') or '').strip()
        threshold = cfg['export']['conf_pass_rate']
        if (source not in CRYPTIC_SIDE_LITERALS or anchor.get('conf', 0) < threshold or not target
                or target in CRYPTIC_SIDE_LITERALS or is_null(target) or cell.get('conf', 0) >= threshold
                or alternate not in acfg['arrow_like_text']):
            continue
        head = _connected_bottom_head(strip, a, b, row_h, acfg['max_stroke_px'])
        if head and rows[r][0] <= head['tip_y'] + ytop < rows[r][1]:
            matches[r] = None if r in matches else _detection_evidence(head, a, b, xa, ytop)
    return matches


def _crosses_supported_values(cells,col,y1,y2,review):
    """Several distinct strong non-stroke readings contradict an uninterrupted arrow.

    A single forced '1' is not enough; separate written values such as 9 and 2
    must not become one propagated number merely because their strokes align.
    """
    supported=set()
    for (r,c),cell in cells.items():
        if c!=col:continue
        bx1,by1,bx2,by2=cell['bbox']
        if not (y1<(by1+by2)/2<y2):continue
        text=str(cell.get('text','')).strip()
        if cell.get('conf',0)>=review and text not in ('','1','I','l','|','!','V','v','↓','↑'):
            supported.add(text)
    return len(supported)>=2


def run(run_dir, cfg):
    acfg = cfg["arrows"]
    require_head=_requires_visual_head(run_dir,cfg)
    summary = []
    for pdir in page_dirs(run_dir):
        for tdir in table_dirs(pdir):
            g = load_json(tdir / "grid.json")
            ink = cv2.imread(str(tdir / "ink.png"), cv2.IMREAD_GRAYSCALE)
            img = cv2.imread(str(tdir / "table.png"))
            gray = None
            hdr = g["header_row"]
            rows = g["row_bounds"]
            row_h = float(np.median([b - a for a, b in rows]))
            cells = {(c["row"], c["col"]): c for c in g["cells"]}
            cand_dir = tdir / "arrow_candidates"
            clear_dir(cand_dir)
            vis = img.copy()
            decisions, runs_out, rejected_runs = [], [], []
            group_starts = set()
            for col in range(g["n_cols"]):
                cx1, cx2 = g["col_bounds"][col]
                if col == 0 and g.get("index_column"):
                    cx1 = g["index_column"]["x2"]
                w = cx2 - cx1
                xa, xb = int(cx1 + acfg["col_margin"] * w), int(cx2 - acfg["col_margin"] * w)
                ytop = int(rows[hdr][1])
                strip = ink[ytop:int(rows[-1][1]), xa:xb]
                runs = _stroke_runs(strip, acfg["max_stroke_px"], acfg["max_drift_px"], gap=int(0.3 * row_h),
                                    min_len=int(acfg["min_run_rows"] * row_h))
                accepted, head_evidence, no_head, recovered = [], [], [], {}
                cryptic_heading = _cryptic_column_heading(g, col, cfg)
                cryptic_side = cryptic_heading.startswith('SIDE') or cryptic_heading == '10SIDE'
                for a,b in runs:
                    if require_head and _crosses_supported_values(cells,col,a+ytop,b+ytop,cfg['export']['conf_review']):
                        rejected_runs.append({'col':col,'y1':a+ytop,'y2':b+ytop,'reason':'crosses_distinct_supported_readings; preserve_written_values'})
                        continue
                    head=_visual_arrowhead(strip,a,b,row_h,acfg['max_stroke_px']) if require_head else None
                    if require_head and head is None:
                        existing_null_head = (cryptic_heading in {'SIZE', 'SIZECM'} and next(
                            _cryptic_size_null_runs(strip, [(a, b)], rows, cells, hdr, col, row_h, xa, ytop, cfg),
                            None))
                        if cryptic_heading in CRYPTIC_REPEAT_HEAD_FIELDS and not existing_null_head:
                            repeat_head = _repeated_cryptic_bottom_head(strip, a, b, row_h, acfg['max_stroke_px'])
                            if repeat_head:
                                recovered_rows = _cryptic_recovered_arrow_rows(
                                    cryptic_heading, repeat_head, a, b, rows, cells, hdr, col, xa, ytop, group_starts, cfg)
                                if recovered_rows and not recovered.keys() & recovered_rows.keys():
                                    recovered.update(recovered_rows)
                                    runs_out.append({'col': col, 'y1': a + ytop, 'y2': repeat_head['tip_y'] + ytop,
                                                     'evidence': 'cryptic_repeated_window_bottom_head'})
                                    continue
                            if cryptic_heading in {'TR', 'TRANSECT'}:
                                singleton_rows = _cryptic_transect_singleton_run(
                                    strip, a, b, repeat_head, rows, cells, hdr, col, xa, ytop, row_h, group_starts, cfg)
                                if singleton_rows and not recovered.keys() & singleton_rows.keys():
                                    recovered.update(singleton_rows)
                                    proof = next(iter(singleton_rows.values()))['proof']
                                    runs_out.append({'col': col, 'y1': a + ytop, 'y2': proof['tip_y'] or b + ytop,
                                                     'evidence': proof['kind']})
                                    continue
                            if gray is None:
                                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                            shaft = _cryptic_headless_shaft_rows(strip, gray, a, b, rows, hdr, (cx1, cx2), xa,
                                                                ytop, row_h, acfg['max_stroke_px'])
                            for profile in shaft.get('interior_row_profiles', []):
                                r = profile['row']
                                cell = cells[r, col]
                                if (r not in recovered and r not in group_starts and cell.get('source') == 'cell_reocr'
                                        and str(cell.get('text') or '').strip() == '1' and not cell.get('text_page')
                                        and not cell.get('frame_only_blank')):
                                    recovered[r] = {'anchor': None, 'overlap': round(
                                        profile['interior_sample_count'] / profile['interior_height'], 3), 'proof': shaft}
                        rejected_runs.append({'col':col,'y1':a+ytop,'y2':b+ytop,'reason':'no_visual_arrowhead; thin/divider stroke alone is insufficient'})
                        no_head.append((a, b))
                        continue
                    accepted.append((min(a,head['tip_y']) if head else a,max(b,head['tip_y']) if head else b))
                    if head and (cryptic_heading in {'TR', 'TRANSECT'} or cryptic_side):
                        head_evidence.append(_detection_evidence(head, a, b, xa, ytop))
                null_size_heads = (list(_cryptic_size_null_runs(strip, no_head, rows, cells, hdr, col, row_h, xa, ytop, cfg))
                                   if cryptic_heading in {'SIZE', 'SIZECM'} else [])
                short_side_heads = (_cryptic_short_side_heads(strip, rows, cells, hdr, col, row_h, xa, ytop, cfg)
                                    if require_head and cryptic_side else {})
                runs=accepted
                runs = [(a + ytop, b + ytop) for a, b in runs]
                for a, b in runs:
                    runs_out.append({"col": col, "y1": a, "y2": b})
                    cv2.line(vis, ((xa + xb) // 2, a), ((xa + xb) // 2, b), (255, 0, 255), 3)
                # Pass 1: classify each cell as value / arrow / gap (blank or stray character).
                states = {}
                for r in range(hdr + 1, g["n_rows"]):
                    c = cells[(r, col)]
                    ry1, ry2 = rows[r]
                    cov = sum(max(0, min(b, ry2) - max(a, ry1)) for a, b in runs) / (ry2 - ry1)
                    from_top = any(a <= ry1 + 0.2 * (ry2 - ry1) and ry1 < b < ry2 for a, b in runs)
                    enters = any(a < ry1 - 0.15 * row_h and b > ry1 + 0.15 * (ry2 - ry1) for a, b in runs)
                    source_text = (c.get("text") or "").strip()
                    text = source_text.strip(" '\"`.,:;")
                    conf = float(c.get("conf") or 0)
                    arrow_like = text in acfg["arrow_like_text"]
                    explicit_null = bool(source_text and is_null(source_text))
                    cryptic_side_literal = bool(cryptic_side and
                                                text.upper() in {"I", "O"} and cov == 0)
                    supported_side_literal = bool(cryptic_side_literal and
                                                  conf >= cfg["export"]["conf_pass_rate"])
                    unsupported_anchor = bool(text and not explicit_null and
                                              conf < cfg["export"]["conf_review"] and text != "1" and
                                              not supported_side_literal and
                                              text not in acfg["arrow_like_text"] and
                                              text not in acfg["arrow_glyphs"])
                    unsupported_one = bool(text == "1" and not explicit_null and
                                            conf < cfg["export"]["conf_pass_rate"] and cov == 0)
                    protected_explicit = bool(text and not explicit_null and conf >= cfg["export"]["conf_review"]
                                              and text != "1" and text not in acfg["arrow_like_text"]
                                              and text not in acfg["arrow_glyphs"])
                    # Unambiguous arrow glyphs count on their own, even when the arrow is too short for a run.
                    glyph = text in acfg["arrow_glyphs"] and not require_head
                    weak = conf < cfg["export"]["conf_pass_rate"]
                    single = len(text) == 1
                    stray = single and conf < acfg["stray_max_conf"]
                    covered = cov >= acfg["min_coverage"] or (from_top and cov >= acfg["min_tail_coverage"])
                    terminal_head = (_cryptic_terminal_head(head_evidence, rows[r], row_h)
                                     if covered and weak and single and not text.isdigit() and unsupported_anchor
                                     and (not cryptic_side or text.isalpha() and text.upper() not in CRYPTIC_SIDE_LITERALS)
                                     else None)
                    size_null_head = next((head for head in null_size_heads
                                           if r > head['anchor_row'] and ry1 < head['tip_y'] and ry2 > head['shaft_start_y']), None)
                    short_side_head = short_side_heads.get(r)
                    local_head = terminal_head or size_null_head or short_side_head
                    # Runs are at least one row tall, so a single glyph crossed by one is a shaft read as text.
                    pass_through = cov >= acfg["pass_through_coverage"]
                    # Arrowheads at the end of a shaft are often read as a single glyph ("4", "0", "V").
                    tail = enters and cov < acfg["pass_through_coverage"] and conf < acfg["tail_max_conf"]
                    # The first cell under a value: the shaft starts inside it and continues into the next row.
                    exits = any(ry1 < a < ry2 and b > ry2 + 0.2 * row_h for a, b in runs)
                    barrier_reason = ('explicit_null_mark' if explicit_null else
                                      'cryptic_side_literal_below_confidence_threshold'
                                      if cryptic_side_literal and not supported_side_literal else
                                      'low_confidence_one_without_shaft_blocks_value_inheritance' if unsupported_one else
                                      'low_confidence_non_arrow_reading_blocks_value_inheritance' if unsupported_anchor else '')
                    if local_head:
                        state = 'terminal_head'
                    elif barrier_reason:
                        state = 'barrier'
                    elif protected_explicit:
                        state = "value"
                    elif supported_side_literal:
                        state = 'value'
                    elif glyph or (covered and (not text or arrow_like or weak or (single and (pass_through or exits))
                                              or (stray and tail))):
                        state = "arrow"
                    elif not text or weak or arrow_like or stray:
                        state = "gap"
                    else:
                        state = "value"
                    states[r] = {"state": state, "coverage": round(cov, 3), "text": text, "ink": c.get("ink", 0),
                                 "source_text": source_text, "protected_explicit_reading": protected_explicit,
                                 "supported_side_literal": supported_side_literal,
                                 "barrier_reason": '' if local_head else barrier_reason,
                                 "terminal_head": terminal_head, "size_null_head": size_null_head,
                                 "short_side_head": short_side_head}
                # Pass 2: a gap between a value/arrow above and an arrow below is part of the same arrow
                # (faint or broken strokes, or a shaft read as "1" right under the value).
                order = list(range(hdr + 1, g["n_rows"]))
                if col == 0:
                    group_starts = {r for r in order if states[r]["state"] == "value"}
                for i, r in enumerate(order):
                    # Bridging is inference, so it never crosses into a row that starts a new group
                    # (a fresh value in the first column).
                    if states[r]["state"] != "gap" or (col > 0 and r in group_starts):
                        continue
                    above_row = next((q for q in reversed(order[:i]) if states[q]["state"] != "gap"), None)
                    below_row = next((q for q in order[i + 1:] if states[q]["state"] != "gap"), None)
                    above = states[above_row]["state"] if above_row is not None else None
                    below = states[below_row]["state"] if below_row is not None else None
                    unresolved_after_barrier = bool(above_row is not None and
                                                    (above == 'barrier' or states[above_row].get('unresolved_after_barrier')))
                    can_bridge = (above in ("value", "arrow") and below == "arrow" and
                                  (not unresolved_after_barrier or states[r]['coverage'] > 0))
                    can_resume_unresolved = above == 'barrier' and below == 'arrow' and states[r]['coverage'] > 0
                    if can_bridge or can_resume_unresolved:
                        states[r]["state"] = "arrow"
                        states[r]["bridged"] = "between"
                        states[r]['unresolved_after_barrier'] = unresolved_after_barrier or can_resume_unresolved
                # Pass 3: an inked gap directly under an arrow is its continuation or arrowhead.
                for i, r in enumerate(order[1:], start=1):
                    previous = states[order[i - 1]]
                    prev = previous["state"]
                    if col > 0 and r in group_starts:
                        continue
                    if states[r]["state"] == "gap" and prev == "arrow" and states[r]["ink"] >= acfg["tail_min_ink"]:
                        if previous.get('unresolved_after_barrier') and states[r]['coverage'] <= 0:
                            continue
                        states[r]["state"] = "arrow"
                        states[r]["bridged"] = "tail"
                        states[r]['unresolved_after_barrier'] = bool(previous.get('unresolved_after_barrier'))
                prev_value = None
                previous = None
                for r in order:
                    c = cells[(r, col)]
                    text, cov = states[r]["text"], states[r]["coverage"]
                    # An arrow never carries a value from the previous group: at a group start the source
                    # becomes this row's own cell, even if it was read weakly (or nothing, if it is blank).
                    terminal_head = states[r]['terminal_head']
                    size_null_head = states[r]['size_null_head']
                    short_side_head = states[r]['short_side_head']
                    local_head = terminal_head or size_null_head or short_side_head
                    if col > 0 and r in group_starts and states[r]["state"] != "arrow" and not local_head:
                        prev_value = {"text": c["text"], "conf": c.get("conf", 0), "row": r} if text else None
                    is_arrow = states[r]["state"] == "arrow" or bool(local_head)
                    d = {"row": r, "col": col, "text": text, "coverage": cov, "state": states[r]["state"],
                         "bridged": states[r].get("bridged", False)}
                    if local_head:
                        new_group = col > 0 and r in group_starts
                        anchored = (_terminal_head_has_anchor(terminal_head, previous, prev_value, rows,
                                                              new_group, cfg, cryptic_side)
                                    if terminal_head else short_side_head and not new_group
                                    and prev_value and prev_value['row'] == r - 1)
                        d.update(state='arrow', terminal_head_evidence=local_head, source_text=states[r]['source_text'],
                                 source_recognition_confidence=float(c.get('conf') or 0))
                        c['terminal_head_evidence'] = local_head
                        if not anchored:
                            prev_value = None
                    if states[r].get('barrier_reason'):
                        d.update(unresolved_reason=states[r]['barrier_reason'],
                                 source_text=states[r]['source_text'],
                                 source_recognition_confidence=float(c.get('conf') or 0))
                    if states[r].get('supported_side_literal'):
                        d.update(protection_reason='header_supported_cryptic_side_literal_without_arrow_shaft',
                                 protected_recognition_confidence=float(c.get('conf') or 0),
                                 supported_by_grid_header=True)
                    if states[r].get("protected_explicit_reading"):
                        d.update(protection_reason=("protected_high_confidence_non_arrow_reading_conflicts_with_detected_run"
                                                    if cov > 0 else "protected_high_confidence_non_arrow_reading"),
                                 protected_recognition_confidence=float(c.get("conf") or 0),
                                 detected_run_overlap=cov > 0)
                    if states[r]['state'] == 'barrier':
                        prev_value = None
                    elif is_arrow and prev_value is not None:
                        d.update(filled_value=prev_value["text"], source_row=prev_value["row"])
                        c["text_before_arrow"] = text
                        c["text"], c["conf"], c["filled_by"], c["filled_from_row"] = prev_value["text"], prev_value["conf"], "arrow", prev_value["row"]
                        c['source_recognition_confidence']=prev_value['conf']
                        c['propagation_confidence']=None
                        c['propagation_review_required']=True
                        x1, y1, x2, y2 = [int(v) for v in c["bbox"]]
                        overlay = vis.copy()
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 200, 0), -1)
                        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
                        cv2.imwrite(str(cand_dir / f"r{r:02d}_c{col:02d}_arrow.png"), img[y1:y2, x1:x2])
                    elif is_arrow:
                        c['text_before_arrow'] = states[r]['source_text']
                        c['text'] = ''
                        reason = 'size_arrow_after_explicit_null' if size_null_head else 'no_valid_source_value_before_arrow'
                        c['unresolved_arrow'] = {'reason': reason,
                                                 'source_text': states[r]['source_text'],
                                                 'source_confidence': float(c.get('conf') or 0),
                                                 'coverage': cov}
                        d['unresolved_reason'] = reason
                        d['state'] = 'unresolved_arrow'
                    elif cov > 0 and text:
                        x1, y1, x2, y2 = [int(v) for v in c["bbox"]]
                        cv2.imwrite(str(cand_dir / f"r{r:02d}_c{col:02d}_rejected.png"), img[y1:y2, x1:x2])
                    if states[r]["state"] == "value":
                        valid_donor = _is_value(c, cfg) or states[r].get('supported_side_literal')
                        prev_value = ({"text": c["text"], "conf": c["conf"], "row": r}
                                      if valid_donor else None)
                    decisions.append(d)
                    previous = d
                for r, d in zip(order, decisions[-len(order):]):
                    if r not in recovered:
                        continue
                    c = cells[r, col]
                    if c.get('filled_by') or c.get('unresolved_arrow'):
                        continue
                    state = recovered[r]
                    proof = state['proof']
                    original, confidence = str(c.get('text') or ''), float(c.get('conf') or 0)
                    c.update(text_before_arrow=original, cryptic_recovered_arrow_evidence=proof)
                    d.update(coverage=state['overlap'], recovery_evidence=proof, bridged=False,
                             source_text=original, source_recognition_confidence=confidence)
                    d.pop('unresolved_reason', None)
                    anchor = state['anchor']
                    if anchor:
                        c.update(text=anchor['text'], conf=anchor['conf'], filled_by='arrow',
                                 filled_from_row=anchor['row'], source_recognition_confidence=anchor['conf'],
                                 propagation_confidence=None, propagation_review_required=True)
                        d.update(state='arrow', filled_value=anchor['text'], source_row=anchor['row'])
                        x1, y1, x2, y2 = [int(v) for v in c['bbox']]
                        overlay = vis.copy()
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 200, 0), -1)
                        vis = cv2.addWeighted(overlay, .35, vis, .65, 0)
                        cv2.imwrite(str(cand_dir / f'r{r:02d}_c{col:02d}_arrow.png'), img[y1:y2, x1:x2])
                    else:
                        reason = (proof['kind'] if proof['kind'] in {'continuous_handwritten_shaft_no_verified_head',
                                                                   'cryptic_transect_continuous_singleton_run'}
                                  else 'no_valid_source_value_before_arrow')
                        c.update(text='', unresolved_arrow={'reason': reason, 'source_text': original,
                                                            'source_confidence': confidence,
                                                            'coverage': state['overlap']})
                        d.update(state='unresolved_arrow', unresolved_reason=reason)
            save_json({"runs": runs_out, "decisions": decisions,
                       "n_filled": sum(1 for d in decisions if "filled_value" in d),
                       "require_visual_arrowhead":require_head,'rejected_runs':rejected_runs}, tdir / "arrows.json")
            save_json(g, tdir / "grid_arrows.json")
            cv2.imwrite(str(tdir / "arrows.png"), vis)
            summary.append(sum(1 for d in decisions if "filled_value" in d))
    return summary

