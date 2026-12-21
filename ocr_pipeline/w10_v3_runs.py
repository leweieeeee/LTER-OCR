from collections import defaultdict

from statistics import median

from .w10_v3_page import DATES, FIELDS, center, parse_value

from .w10_v3_records import field_name

def metadata_runs(staged, survey, codes=()):
    groups = defaultdict(list)
    panels = {(p['table'], p['panel']): p for p in staged['panels']}
    boxes = staged['page'].get('boxes', [])
    for cell in staged['cells']:
        field = field_name(cell.get('field'), survey)
        if field in FIELDS:
            groups[(cell['table'], cell.get('panel'), cell['col'], field)].append(cell)
    result = []
    for (table, panel, col, field), cells in groups.items():
        structure = staged['structures'].get(table)
        if not structure:
            continue
        cells.sort(key=lambda c: c['row'])
        rh = median(c['page_bbox'][3] - c['page_bbox'][1] for c in cells)
        offset = structure['crop']['offset'][1]
        anchors = []
        for cell in cells:
            ids = cell.get('read_evidence', {}).get('page_box_ids', [])
            conf = min((float(boxes[i].get('conf') or 0) for i in ids if i < len(boxes)), default=0)
            raw = str(cell.get('raw') or '').strip()
            value, reason = parse_value(field, raw, codes=codes)
            if (not value or conf < .80 or cell['state'] != 'read' or cell.get('source') != 'page_ocr'
                    or field == 'SITE' and codes and value not in codes
                    or field in DATES and reason == 'unique_compact_date'
                    or field == 'TRANSECT' and len(value) > 3):
                continue
            anchors.append((cell, value, raw, conf, reason))
        if not anchors:
            continue
        arrows = structure['arrows']
        runs = [(r, True) for r in arrows.get('runs', []) if r.get('col') == col]
        runs += [(r, False) for r in arrows.get('rejected_runs', []) if r.get('col') == col]
        for stroke, accepted in runs:
            start, end = stroke['y1'] + offset, stroke['y2'] + offset
            if end - start < 3 * rh:
                continue
            prior = [(a, v, raw, conf, why) for a, v, raw, conf, why in anchors
                     if a['page_bbox'][3] <= start + .25 * rh and start - a['page_bbox'][3] <= 4 * rh]
            if not prior:
                continue
            anchor, value, raw, conf, why = max(prior, key=lambda a: a[0]['row'])
            interior = [(a, v, c) for a, v, _, c, _ in anchors
                        if a['row'] > anchor['row'] and center(a['page_bbox'])[1] < end - .25 * rh]
            if any(v != value and c >= .90 for _, v, c in interior):
                continue
            following = [a for a, _, _, c, _ in anchors if a['row'] > anchor['row']
                         and c >= .90 and a['page_bbox'][1] >= end - .5 * rh
                         and a['page_bbox'][1] - end <= 2 * rh]
            if not accepted and not following:
                continue
            next_anchor = min(following, key=lambda a: a['row']) if following else None
            last = next_anchor['row'] - 1 if next_anchor else max(
                c['row'] for c in cells if center(c['page_bbox'])[1] <= end + .4 * rh)
            if last <= anchor['row']:
                continue
            panel_box = panels[(table, panel)]['bbox']
            bottom = next_anchor['page_bbox'][1] if next_anchor else end + .4 * rh
            result.append({'table': table, 'panel': panel, 'col': col, 'field': field, 'value': value, 'raw': raw,
                           'first_row': anchor['row'], 'last_row': last, 'anchor_bbox': anchor['page_bbox'],
                           'scope_bbox': [panel_box[0], anchor['page_bbox'][1], panel_box[2], bottom],
                           'reason': 'supported_metadata_stroke', 'anchor_confidence': conf,
                           'anchor_reason': why, 'stroke': stroke, 'stage_accepted_stroke': accepted,
                           'following_bbox': next_anchor['page_bbox'] if next_anchor else None})
    return result


def repair_unit(unit, runs):
    direct = dict(unit.get('direct') or {})
    evidence = dict(unit.get('direct_evidence') or {})
    audit = []
    for run in runs:
        if (unit['table'] != run['table'] or unit.get('panel') != run['panel']
                or not run['first_row'] <= int(unit['row']) <= run['last_row']):
            continue
        field = run['field']
        audit.append({'field': field, 'before': direct.get(field, ''), 'after': run['value'], 'evidence': run})
        direct[field] = run['value']
        evidence[field] = [run]
    return {**unit, 'direct': direct, 'direct_evidence': evidence}, audit

