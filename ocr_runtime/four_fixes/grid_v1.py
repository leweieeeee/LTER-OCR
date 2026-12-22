import copy

import json

import re

import tempfile

from pathlib import Path

import cv2

import numpy as np

import pandas as pd

from ocr_pipeline.common import load_config

from ocr_pipeline.stages import s07_grid, s08_arrows, s10_records

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.layout import panel_columns

from ocr_runtime.page.placement import emit_cells, local_boxes, place

def coherent(bounds):
    return bool(bounds) and all(b > a for a, b in bounds) and all(
        c >= b - 2 for (_, b), (c, _) in zip(bounds, bounds[1:]))


def center(box):
    x1, y1, x2, y2 = box
    return (x1+x2)/2, (y1+y2)/2


def groups(points):
    result = []
    for p in points:
        if not result or p-result[-1][-1] > 3:
            result.append([])
        result[-1].append(int(p))
    return [int(round(float(np.median(g)))) for g in result]


def threshold(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)


def vertical_points(bw, top, bottom):
    top, bottom = max(0, round(top)), min(bw.shape[0], round(bottom))
    if bottom-top < 20:
        return []
    band = bw[top:bottom]
    mask = cv2.morphologyEx(band, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, round((bottom-top)*.10)))))
    return [(x, float((mask[:, max(0, x-2):x+3] > 0).any(axis=1).mean()))
            for x in groups(np.flatnonzero((mask > 0).sum(axis=0) >= .55*(bottom-top)))]


def local_panel_points(bw, top, bottom, row_h):
    top, bottom = max(0, round(top)), min(bw.shape[0], round(bottom))
    if bottom-top < 6*row_h:
        return []
    band = bw[top:bottom]
    lines = cv2.morphologyEx(band, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, round(.65*row_h)))))
    spread = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, round(.85*row_h)), 1)))
    support = (spread > 0).mean(axis=0)
    peaks = groups(np.flatnonzero(support >= .65))
    result = []
    for x in peaks:
        left, right = max(0, round(x-row_h*.4)), min(bw.shape[1], round(x+row_h*.4)+1)
        coords = np.nonzero(lines[:, left:right])[1]
        if len(coords):
            result.append((round(float(np.median(coords)))+left, float(support[x])))
    return result


def located(boxes, rect, min_conf=0.):
    x1, y1, x2, y2 = rect
    return [b for b in boxes if b.get('conf', 0) >= min_conf and
            x1 <= center(b['bbox'])[0] < x2 and y1 <= center(b['bbox'])[1] < y2 and
            str(b.get('text') or '').strip()]


def printed_number_sequence(boxes, width):
    numeric = [(center(b['bbox'])[0], center(b['bbox'])[1], int(str(b['text']).strip())) for b in boxes
               if b.get('conf', 0) >= .65 and re.fullmatch(r'[0-9]{1,2}', str(b.get('text') or '').strip())
               and center(b['bbox'])[0] < .30*width]
    numeric.sort()
    columns = []
    for item in numeric:
        if not columns or item[0] - columns[-1][-1][0] > .015*width:
            columns.append([])
        columns[-1].append(item)
    for col in columns:
        ordered = sorted(col, key=lambda x: x[1])
        run = 1
        for a, b in zip(ordered, ordered[1:]):
            run = run+1 if 0 < b[2]-a[2] <= 3 and b[1] > a[1] else 1
            if run >= 6:
                return True
    return False


def ruled_plan(page_image, page_boxes, crop, old_grid):
    from ocr_runtime.page.frond_loss_v3.local_grid import propose

    rows, cols = old_grid['row_bounds'], old_grid['col_bounds']
    valid = coherent(rows) and coherent(cols)
    if valid and (len(cols) > 5 or len(rows) < 8 or
                  not printed_number_sequence(page_boxes, page_image.shape[1])):
        return None
    x1, y1, x2, y2 = crop
    existing = [dict(columns=[[a+x1, b+x1] for a, b in cols],
                     rows=[[a+y1, b+y1] for a, b in rows])] if valid else None
    plan = propose(page_image, page_boxes, existing)
    if not plan:
        return None
    l, t, r, b = plan['page_bbox']
    if not (x1-2 <= l < r <= x2+2 and y1-2 <= t < b <= y2+2):
        return None
    offset = int(bool(plan['printed_index']))
    cols = [[a-x1, b-x1] for a, b in zip(plan['columns'][offset:], plan['columns'][offset+1:])]
    rows = [[a-y1, b-y1] for a, b in [plan['header_bounds'],
            *[row for panel in plan['panels'] for row in panel['rows']]]]
    labels = []
    for col in range(offset, len(plan['columns'])-1):
        group = next(g for g in plan['header_groups'] if g['first_col'] <= col < g['end_col'])
        ids = sorted(group['box_ids'], key=lambda i: (round(page_boxes[i]['bbox'][1]/8), page_boxes[i]['bbox'][0]))
        labels.append((' '.join(str(page_boxes[i]['text']).strip() for i in ids), ids))
    return rows, cols, 0, labels, dict(rule='printed_rulings_and_sections', plan=plan)


def panel_plan(image, boxes, grid, page_image, crop, family):
    rows, cols = grid['row_bounds'], grid['col_bounds']
    if not coherent(rows) or not coherent(cols) or len(rows) < 8 or len(cols) < 3:
        return None
    h, w = image.shape[:2]
    if not (0 <= rows[0][0] < rows[-1][1] <= h and 0 <= cols[0][0] < cols[-1][1] <= w):
        return None
    bw = threshold(image)
    row_h = float(np.median([b-a for a, b in rows]))
    options = []
    for ri, (a, b) in enumerate(rows[:min(8, len(rows)-5)]):
        heading = located(boxes, [cols[0][0], a, cols[-1][1], b], .65)
        alpha = [v for v in heading if re.search(r'[A-Za-z]{3}', str(v['text']))]
        if len(alpha) >= 3:
            options.append((ri, alpha))
    if not options:
        return None
    if str(family).upper().replace('SBS_', '') in {'FISH', 'BENTHIC_FISH'}:
        for header_row, header in options:
            anchor = [b for b in header if str(b['text']).strip().casefold() == 'transect']
            sites = []
            for box in header:
                match = re.fullmatch(r'([A-Za-z]{2,8})\s*([1-9][0-9]?)', str(box['text']).strip())
                if match:
                    sites.append((center(box['bbox'])[0], match[1], match[2], box))
            if len(anchor) != 1 or len(sites) != 2 or sites[0][2] != sites[1][2] or header_row < 1:
                continue
            sites.sort()
            if sites[0][1].casefold() == sites[1][1].casefold():
                continue
            top, bottom = rows[header_row][1], rows[-1][1]
            lines = vertical_points(bw, top, bottom)
            splits = {}
            for col, (left, right) in enumerate(cols):
                candidates = []
                for x, strength in lines:
                    if not left+.12*(right-left) < x < right-.12*(right-left):
                        continue
                    paired = []
                    for ri, (a, b) in enumerate(rows[header_row+1:], header_row+1):
                        left_boxes = located(boxes, [left, a, x, b], .65)
                        right_boxes = located(boxes, [x, a, right, b], .65)
                        long_names = [v for v in left_boxes if re.search(r'\([^)]*[A-Za-z][^)]*\)', str(v['text']))]
                        short_codes = [v for v in right_boxes if re.fullmatch(r'[A-Z]{3,5}', str(v['text']).strip())]
                        if long_names and short_codes:
                            paired.append(ri)
                    if len(paired) >= max(6, .55*(len(rows)-header_row-1)):
                        candidates.append((len(paired), strength, x, paired))
                if candidates:
                    candidates.sort(reverse=True)
                    if len(candidates) == 1 or candidates[0][0] > candidates[1][0]+2:
                        _, _, x, paired = candidates[0]
                        splits[col] = (x, ['Species Name', 'SP Code'], dict(rule='repeated_name_code', rows=paired))
            for col, (left, right) in enumerate(cols):
                if not (left <= sites[0][0] < sites[1][0] < right):
                    continue
                panel_lines = local_panel_points(bw, top, bottom, row_h)
                possible = [(x, strength) for x, strength in panel_lines if sites[0][0] < x < sites[1][0] and
                            left+.15*(right-left) < x < right-.15*(right-left)]
                if len(possible) == 1:
                    x, strength = possible[0]
                    title = str(anchor[0]['text']).strip()
                    names = [f'{title} {n} {site}' for _, site, n, _ in sites]
                    splits[col] = (x, names, dict(rule='paired_printed_site_transects', support=round(strength, 3)))
            if not any(v[2]['rule'] == 'repeated_name_code' for v in splits.values()):
                continue
            new_cols, labels = [], []
            for col, (left, right) in enumerate(cols):
                if col in splits:
                    x, names, _ = splits[col]
                    new_cols.extend([[left, x], [x, right]])
                    labels.extend((name, []) for name in names)
                else:
                    new_cols.append([left, right])
                    labels.append(('', []))
            return copy.deepcopy(rows), new_cols, header_row, labels, dict(
                rule='local_name_code_and_panel_dividers', splits={str(k): v[2] for k, v in splits.items()})
        return None
    for header_row, header in options:
        if len(header) < 4 or header_row > 2:
            continue
        support = vertical_points(bw, rows[header_row][1], rows[-1][1])
        left0, top0, _, bottom0 = crop
        ph, pw = page_image.shape[:2]
        above = (max(0, round(top0+rows[header_row][0]-3*row_h)), max(0, round(top0+rows[header_row][0]-3)))
        below = (min(ph, round(top0+rows[-1][1]+3)), min(ph, round(top0+rows[-1][1]+3*row_h)))
        if above[1]-above[0] < row_h or below[1]-below[0] < row_h:
            continue
        page_bw = threshold(page_image)
        merged, proof, i = [], [], 0
        while i < len(cols):
            left, right = cols[i]
            if i+1 < len(cols):
                x = (right+cols[i+1][0])/2
                strength = max((s for p, s in support if abs(p-x) <= 3), default=0.)
                page_x = round(left0+x)
                if 3 <= page_x < pw-3 and strength >= .70:
                    continuation = [float((page_bw[a:b, page_x-2:page_x+3] > 0).any(axis=1).mean())
                                    for a, b in (above, below)]
                    headers = located(boxes, [left, rows[header_row][0], cols[i+1][1], rows[header_row][1]], .65)
                    headers = [b for b in headers if re.search(r'[A-Za-z]{3}', str(b['text']))]
                    if min(continuation) >= .65 and len(headers) == 1:
                        merged.append([left, cols[i+1][1]])
                        proof.append(dict(x=x, body_support=round(strength, 3),
                                          outside_support=[round(v, 3) for v in continuation]))
                        i += 2
                        continue
            merged.append([left, right])
            i += 1
        if proof and len(merged) >= 3:
            labels = []
            for left, right in merged:
                ids = [b['page_box_id'] for b in located(boxes, [left, rows[header_row][0], right, rows[header_row][1]], .65)]
                labels.append(('', ids))
            return copy.deepcopy(rows), merged, header_row, labels, dict(rule='fold_continues_outside_printed_table', splits=proof)
    return None


def row_span(grid, cell):
    panels = panel_columns(grid)
    cols = next((p for p in panels if cell['col'] in p), None)
    if not cols or cell['row'] >= len(grid['row_bounds']):
        return None
    a, b = grid['row_bounds'][cell['row']]
    return tuple(map(round, (grid['col_bounds'][cols[0]][0], a, grid['col_bounds'][cols[-1]][1], b)))


def same_cell_crop(old_ink, new_ink, bbox):
    if old_ink is None or old_ink.shape != new_ink.shape:
        return False
    x1, y1, x2, y2 = map(round, bbox)
    h, w = new_ink.shape
    x1, y1, x2, y2 = max(0, x1+2), max(0, y1+2), min(w, x2-2), min(h, y2-2)
    if x1 >= x2 or y1 >= y2:
        return False
    before = cv2.dilate((old_ink[y1:y2, x1:x2] > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    after = cv2.dilate((new_ink[y1:y2, x1:x2] > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    return np.array_equal(before, after)


def printed_indexes(boxes, rows, cols, header_row):
    row_h = float(np.median([b-a for a, b in rows[header_row+1:]]))
    hits = {}
    for col, (left, right) in enumerate(cols):
        matches = []
        for box in boxes:
            text = str(box.get('text') or '').strip()
            x1, y1, x2, y2 = box['bbox']
            x, y = center(box['bbox'])
            if (box.get('conf', 0) < .85 or not re.fullmatch(r'[0-9]{1,2}', text) or
                    not left-.2*row_h <= x <= left+min(.65*row_h, .12*(right-left)) or
                    x2-x1 > .95*row_h or y2-y1 > 1.3*row_h):
                continue
            row = next((r for r, (a, b) in enumerate(rows) if a <= y < b), None)
            if row is not None and row > header_row and int(text) == row-header_row:
                matches.append((row, box['page_box_id']))
        if len({r for r, _ in matches}) >= max(6, .22*(len(rows)-header_row-1)):
            hits[col] = matches
    return {i for matches in hits.values() for _, i in matches}, hits


def make_grid(image, boxes, crop, rows, cols, header_row, labels, proof, old_grid, old_ink=None):
    _, _, ink, mask = s07_grid.ruling_lines(image)
    mask = mask.copy()
    for a, b in rows:
        for y in (a, b):
            cv2.line(mask, (round(cols[0][0]), round(y)), (round(cols[-1][1]), round(y)), 255, 3)
    for l, r in cols:
        for x in (l, r):
            cv2.line(mask, (round(x), round(rows[0][0])), (round(x), round(rows[-1][1])), 255, 3)
    ink[mask > 0] = 0
    cells = [dict(row=r, col=c, bbox=[l, a, u, b], text_page='', conf_page=0., text='', conf=0.,
                  source='none', ink=0., frame_only_blank=False, split=[])
             for r, (a, b) in enumerate(rows) for c, (l, u) in enumerate(cols)]
    grid = dict(grid_source='saved_page_ocr_ruling_repair', row_bounds=rows, col_bounds=cols,
                n_rows=len(rows), n_cols=len(cols), header_row=header_row, index_column=None,
                index_actions=[], structure_changes=[proof], continuations=[], cells=cells)
    if proof['rule'] == 'printed_rulings_and_sections':
        start, panel_rows = header_row+1, []
        for panel in proof['plan']['panels']:
            panel_rows.append(list(range(start, start+len(panel['rows']))))
            start += len(panel['rows'])
        grid['panel_rows'] = panel_rows
    excluded, index_evidence = printed_indexes(boxes, rows, cols, header_row)
    if excluded:
        grid['structure_changes'].append(dict(rule='printed_row_numbers', columns=index_evidence))
    place(grid, [b for b in boxes if b['page_box_id'] not in excluded], crop, ink)
    for cell in cells:
        r, c = cell['row'], cell['col']
        if r <= header_row:
            text, ids = labels[c] if r == header_row else ('', [])
            if not text and ids:
                selected = [b for b in boxes if b.get('page_box_id') in ids]
                selected.sort(key=lambda b: (round(b['bbox'][1]/8), b['bbox'][0]))
                text = ' '.join(str(b['text']).strip() for b in selected)
            elif text and not ids:
                text = text.strip()
            conf = min((float(b['conf']) for b in boxes if b.get('page_box_id') in ids), default=1. if text else 0.)
            cell.update(text_page=text, text=text, conf_page=conf, conf=conf,
                        source='printed_header_role' if text else 'none',
                        reading_evidence=dict(page_box_ids=ids, crossing_box_ids=[], header_from_page=True,
                                              role_inferred=bool(text and not ids)))
        x1, y1, x2, y2 = map(round, cell['bbox'])
        region = ink[max(0, y1+3):max(0, y2-3), max(0, x1+3):max(0, x2-3)]
        cell['ink'] = float((region > 0).mean()) if region.size else 0.
    old = {tuple(c['bbox']): c for c in old_grid['cells']}
    for cell in cells:
        before = old.get(tuple(cell['bbox']))
        if not before or cell['row'] <= header_row or before.get('text_page', '') != cell['text_page']:
            continue
        old_evidence = before.get('reading_evidence') or {}
        new_evidence = cell.get('reading_evidence') or {}
        if (abs(float(before.get('conf_page') or 0)-float(cell.get('conf_page') or 0)) > 1e-6 or
                sorted(old_evidence.get('page_box_ids', [])) != sorted(new_evidence.get('page_box_ids', []))):
            continue
        if (before.get('source') == 'cell_reocr' and before.get('text_cell') is not None and
                same_cell_crop(old_ink, ink, cell['bbox'])):
            for key in ('text_cell', 'conf_cell', 'reocr_attempted'):
                if key in before:
                    cell[key] = copy.deepcopy(before[key])
            if (before.get('text_before_arrow') or before.get('text')) == before['text_cell']:
                cell.update(text=before['text_cell'], conf=before.get('conf_cell', 0), source='cell_reocr')
                if 'reread' in old_evidence:
                    cell['reading_evidence']['reread'] = copy.deepcopy(old_evidence['reread'])
        row_read = old_evidence.get('row_reread') or {}
        if (before.get('source') == 'row_ctc' and not before.get('filled_by') and not before.get('unresolved_arrow')
                and row_read.get('accepted') and
                row_span(old_grid, before) == row_span(grid, cell) and row_span(grid, cell) is not None):
            for key in ('text', 'conf', 'source', 'text_row', 'conf_row', 'row_attempted', 'row_reader'):
                if key in before:
                    cell[key] = copy.deepcopy(before[key])
            cell['reading_evidence']['row_reread'] = copy.deepcopy(row_read)
    return grid, ink


def run_arrows(grid, image, ink, cfg):
    with tempfile.TemporaryDirectory(prefix='lter_grid_') as directory:
        folder = Path(directory) / 'page_0' / 'table_0'
        folder.mkdir(parents=True)
        (folder / 'grid.json').write_text(json.dumps(grid), encoding='utf-8')
        cv2.imwrite(str(folder / 'table.png'), image)
        cv2.imwrite(str(folder / 'ink.png'), ink)
        s08_arrows.run(Path(directory), cfg)
        return (json.loads((folder / 'grid_arrows.json').read_text(encoding='utf-8')),
                json.loads((folder / 'arrows.json').read_text(encoding='utf-8')))


def arrow_grid(grid, image, ink, cfg):
    panels = grid.get('panel_rows') or []
    if len(panels) < 2:
        return run_arrows(grid, image, ink, cfg)
    combined = copy.deepcopy(grid)
    output_cells = {(c['row'], c['col']): c for c in combined['cells']}
    links = dict(runs=[], decisions=[], rejected_runs=[], n_filled=0)
    for rows in panels:
        mapping = {grid['header_row']: 0, **{r: i+1 for i, r in enumerate(rows)}}
        reverse = {v: k for k, v in mapping.items()}
        section = copy.deepcopy(grid)
        section.pop('panel_rows', None)
        section.update(header_row=0, n_rows=len(mapping),
                       row_bounds=[grid['row_bounds'][grid['header_row']], *[grid['row_bounds'][r] for r in rows]],
                       cells=[dict(copy.deepcopy(c), row=mapping[c['row']])
                              for c in grid['cells'] if c['row'] in mapping])
        result, evidence = run_arrows(section, image, ink, cfg)
        for cell in result['cells']:
            cell = copy.deepcopy(cell)
            cell['row'] = reverse[cell['row']]
            if cell.get('filled_from_row') is not None:
                cell['filled_from_row'] = reverse[cell['filled_from_row']]
            output_cells[cell['row'], cell['col']] = cell
        for name in ('runs', 'decisions', 'rejected_runs'):
            for item in evidence.get(name, []):
                item = copy.deepcopy(item)
                for field in ('row', 'source_row'):
                    if item.get(field) is not None and item[field] in reverse:
                        item[field] = reverse[item[field]]
                links[name].append(item)
        links['n_filled'] += evidence.get('n_filled', 0)
        links['require_visual_arrowhead'] = evidence.get('require_visual_arrowhead')
    combined['cells'] = [output_cells[c['row'], c['col']] for c in combined['cells']]
    return combined, links


def apply(frame, physical, grids, arrows, context):
    replay = context.get('_replay') or {}
    page_image, page_ocr = replay.get('page_image'), replay.get('page_ocr')
    crops = replay.get('table_bboxes') or {}
    if page_image is None or not page_ocr or not crops:
        return frame, physical, grids, arrows, []
    cfg = replay.get('cfg') or load_config()
    family = context.get('survey_family') or context.get('survey') or cfg.get('survey_type') or ''
    cfg = dict(cfg, survey_type=family)
    result_frame, result_physical = frame.copy(), list(physical)
    result_grids, result_arrows, trace = dict(grids), dict(arrows), []
    for (page, table), payload in grids.items():
        crop = crops.get(table)
        image, old_grid = payload.get('table_image'), payload.get('grid')
        if not crop or image is None or not old_grid:
            continue
        x1, y1, x2, y2 = map(int, crop)
        if image.shape[:2] != (y2-y1, x2-x1):
            continue
        boxes = local_boxes(page_ocr['boxes'], crop)
        plan = ruled_plan(page_image, page_ocr['boxes'], crop, old_grid)
        if not plan:
            plan = panel_plan(image, boxes, old_grid, page_image, crop, family)
        if not plan:
            continue
        rows, cols, hdr, labels, proof = plan
        root = replay.get('page_root')
        old_ink_path = Path(root) / 'selective_stage' / page / table / 'ink.png' if root else None
        old_ink = cv2.imread(str(old_ink_path), cv2.IMREAD_GRAYSCALE) if old_ink_path and old_ink_path.is_file() else None
        grid, ink = make_grid(image, boxes, crop, rows, cols, hdr, labels, proof, old_grid, old_ink)
        arrow, links = arrow_grid(grid, image, ink, cfg)
        _, records = s10_records.grid_to_records(arrow, cfg, page, table)
        new_frame = pd.DataFrame(records)
        old_mask = (result_frame['_page'].astype(str) == str(page)) & (result_frame['_table'].astype(str) == str(table))
        remaining = result_frame.loc[~old_mask]
        result_frame = (pd.concat([remaining, new_frame], ignore_index=True, sort=False) if not remaining.empty
                        else new_frame.reset_index(drop=True))
        result_physical = [c for c in result_physical if (str(c['page']), str(c['table'])) != (str(page), str(table))]
        emitted = emit_cells(None, page, table, crop, grid, arrow, ink, new_frame)
        panel_for = {r: i for i, rows in enumerate(grid.get('panel_rows') or []) for r in rows}
        for cell in emitted:
            if cell['row'] in panel_for:
                cell['panel'] = panel_for[cell['row']]
                cell['source_panel'] = panel_for.get(cell.get('source_row'))
        result_physical.extend(emitted)
        result_grids[page, table] = dict(payload, grid=arrow, ink=ink)
        result_arrows[page, table] = links
        trace.append(dict(page=page, table=table, rule=proof['rule'], rows_before=old_grid['n_rows'],
                          rows_after=grid['n_rows'], cols_before=old_grid['n_cols'], cols_after=grid['n_cols'],
                          evidence=proof))
    if trace:
        allowed = set(s10_records.META)
        for payload in result_grids.values():
            allowed.update(_column_names(payload['grid'])[1])
        result_frame = result_frame[[c for c in result_frame.columns if c in allowed]]
    return result_frame, result_physical, result_grids, result_arrows, trace

