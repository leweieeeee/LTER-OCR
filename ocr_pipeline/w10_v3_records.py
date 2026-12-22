import re

from collections import defaultdict

from statistics import median

from .w10_header_geometry import column_field

from .w10_v3_page import DATES, FIELDS, center, parse_value

def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def field_name(name, survey):
    name = str(name or '').upper().strip()
    if name == 'DATE' and survey == 'BRUSH_INVERTEBRATES':
        return 'DATE_COLLECTED'
    if name in FIELDS:
        return name
    return column_field(name.replace('_', ' '), survey)


def group_panels(cells, width, height, survey):
    groups = defaultdict(list)
    for cell in cells:
        if len(cell.get('page_bbox') or []) == 4:
            groups[(cell['table'], cell.get('panel'))].append(cell)
    panels = []
    for (table, panel), items in sorted(groups.items(), key=lambda p: str(p[0])):
        box = union([c['page_bbox'] for c in items])
        row_height = median(c['page_bbox'][3] - c['page_bbox'][1] for c in items)
        body_top = box[1]
        bounds = [max(0, box[0]), max(0, body_top - 2 * row_height), min(width, box[2]), min(height, box[3])]
        columns = []
        for col in sorted({c['col'] for c in items}):
            cb = union([c['page_bbox'] for c in items if c['col'] == col])
            fields = sorted({field_name(c.get('field'), survey) or str(c.get('field') or '')
                             for c in items if c['col'] == col})
            columns.append({'col': col, 'bbox': cb, 'fields': fields})
        panels.append({'id': f'{table}:{panel}', 'table': table, 'panel': panel, 'bbox': bounds,
                       'body_top': body_top, 'row_height': row_height, 'columns': columns,
                       'row_count': len({c['row'] for c in items}),
                       'metadata_fields': sorted({f for c in items if (f := field_name(c.get('field'), survey)) in FIELDS})})
    return panels


def direct_fields(cells, survey):
    routes = defaultdict(list)
    for cell in cells:
        field = field_name(cell.get('field'), survey)
        if field in FIELDS and cell.get('value_present'):
            routes[field].append(cell)
    values, evidence = {}, {}
    for field, matches in routes.items():
        candidates = {str(c.get('value') or '').strip() for c in matches}
        if len(candidates) == 1:
            values[field] = next(iter(candidates))
        else:
            values[field] = ''
        evidence[field] = [{'col': c['col'], 'page_bbox': c['page_bbox'], 'state': c.get('state'),
                            'source': c.get('source'), 'value': c.get('value')} for c in matches]
    return values, evidence


def direction_headings(cells, page, panels, survey):
    if survey != 'BCE_COMMUNITY':
        return {}
    columns = {}
    for cell in cells:
        key = (cell['table'], cell.get('panel'), cell['col'])
        columns.setdefault(key, []).append(cell['page_bbox'])
    result = {}
    for (table, panel, col), boxes in columns.items():
        bounds = union(boxes)
        group = next(p for p in panels if p['table'] == table and p['panel'] == panel)
        matches = []
        for box in page.get('boxes', []):
            text = str(box.get('text') or '').strip().upper()
            if text not in {'N', 'E', 'S', 'W'} or len(box.get('bbox') or []) != 4:
                continue
            x, y = center(box['bbox'])
            if (bounds[0] <= x < bounds[2] and group['body_top'] - 4 * group['row_height'] <= y < group['body_top']):
                matches.append({'value': text, 'bbox': box['bbox'], 'column_bbox': bounds,
                                'confidence': box.get('conf')})
        if len({m['value'] for m in matches}) == 1:
            result[(table, panel, col)] = max(matches, key=lambda m: float(m.get('confidence') or 0))
    return result


def logical_headings(page, panels, survey, codes=()):
    family = survey.removeprefix('BENTHIC_')
    result = {}
    for panel in panels:
        if panel['row_count'] < 3:
            continue
        b, rh, top = panel['bbox'], panel['row_height'], panel['body_top']
        bottom = top + (.65 * rh if family == 'UPC' else 0)
        band = [box for box in page.get('boxes', []) if len(box.get('bbox') or []) == 4
                and b[0] <= center(box['bbox'])[0] < b[2] and top - 5 * rh <= center(box['bbox'])[1] < bottom]
        anchors = []
        for box in band:
            text = str(box.get('text') or '').strip().upper()
            metadata = {}
            if family == 'QUADS' or family == 'QUAD':
                match = re.fullmatch(r'Q\s*(\d+)\s*(?:OFF|ON|IN|OUT|I|O)', text)
            elif family == 'SWATH':
                match = re.fullmatch(r'\d+\s*[-–]\s*\d+\s*M?\s*(?:INSHORE|OFFSHORE)', text)
            elif family == 'UPC':
                match = re.fullmatch(r'(?:INSHORE|OFFSHORE)', text)
            elif family == 'URCHIN':
                match = text in codes and re.fullmatch(r'[A-Z]{3,8}', text)
                if match:
                    metadata = {'SITE': text}
            elif family == 'FISH':
                captions = [c for c in band if re.fullmatch(r'TR(?:ANSECT)?', str(c.get('text') or '').strip(), re.I)]
                match = re.fullmatch(r'[1-9]\d{0,2}', text) if any(
                    abs(center(c['bbox'])[1] - center(box['bbox'])[1]) <= 1.5 * rh
                    and center(c['bbox'])[0] < center(box['bbox'])[0] for c in captions) else None
                if match:
                    metadata = {'TRANSECT': text}
            else:
                match = None
            if match:
                anchors.append({'text': text, 'bbox': box['bbox'], 'metadata': metadata})
        anchors.sort(key=lambda a: center(a['bbox'])[0])
        if len(anchors) < 2 or len({a['text'] for a in anchors}) != len(anchors):
            continue
        columns = list(panel['columns'])
        typical = median(c['bbox'][2] - c['bbox'][0] for c in columns)
        columns = [c for c in columns if c['bbox'][2] - c['bbox'][0] >= .30 * typical]
        options = []
        n = len(anchors)
        for start in range(len(columns)):
            count = len(columns) - start
            if count < n or count % n:
                continue
            size = count // n
            chunks = [columns[start+i*size:start+(i+1)*size] for i in range(n)]
            ranges = [union([c['bbox'] for c in chunk]) for chunk in chunks]
            if not all(r[0] - .12*(r[2]-r[0]) <= center(a['bbox'])[0] <= r[2] + .12*(r[2]-r[0])
                       for r, a in zip(ranges, anchors, strict=True)):
                continue
            cost = sum(abs(center(r)[0] - center(a['bbox'])[0]) / (r[2]-r[0])
                       for r, a in zip(ranges, anchors, strict=True))
            options.append((cost, start, chunks, ranges))
        if options:
            _, _, chunks, ranges = min(options, key=lambda o: o[0])
        else:
            centers = [center(a['bbox'])[0] for a in anchors]
            left = centers[0] - (centers[1] - centers[0]) / 2
            chunks = [[] for _ in anchors]
            for col in columns:
                x = center(col['bbox'])[0]
                if x >= left:
                    chunks[min(range(n), key=lambda i: abs(x - centers[i]))].append(col)
            if not all(chunks):
                continue
            ranges = [union([c['bbox'] for c in chunk]) for chunk in chunks]
            if not all(r[0] <= x <= r[2] for r, x in zip(ranges, centers, strict=True)):
                continue
        groups = []
        for anchor, chunk, bounds in zip(anchors, chunks, ranges, strict=True):
            groups.append({'id': anchor['text'], 'heading': anchor, 'columns': [c['col'] for c in chunk],
                           'bbox': [bounds[0], top, bounds[2], b[3]]})
        result[(panel['table'], panel['panel'])] = groups
    return result


def record_units(cells, rows, panels, survey, directions, logical):
    emitted = {(r.get('_table'), str(r.get('_row'))): r for r in rows}
    groups = defaultdict(list)
    for cell in cells:
        groups[(cell['table'], str(cell['row']), cell.get('panel'))].append(cell)
    units = []
    covered = set()
    for (table, row, panel), items in sorted(groups.items(), key=lambda p: (p[0][0], int(p[0][1]), str(p[0][2]))):
        key = (table, row)
        if key not in emitted:
            continue
        groups_for_panel = logical.get((table, panel), [])
        if groups_for_panel:
            for group in groups_for_panel:
                selected = [c for c in items if c['col'] in group['columns']]
                if not selected:
                    continue
                box = union([c['page_bbox'] for c in selected])
                if center(box)[1] < group['heading']['bbox'][3]:
                    continue
                if not any(c.get('value_present') and str(c.get('value') or '').strip() for c in selected):
                    continue
                group_columns = {col for g in groups_for_panel for col in g['columns']}
                shared = [c for c in items if c['col'] not in group_columns]
                direct, evidence = direct_fields(shared + selected, survey)
                direct.update(group['heading']['metadata'])
                for field in group['heading']['metadata']:
                    evidence[field] = [{'source': 'logical_heading', **group['heading']}]
                units.append({'table': table, 'row': row, 'panel': panel, 'logical_panel': group['id'],
                              'bbox': box, 'point': center(box), 'direct': direct, 'direct_evidence': evidence,
                              'structural_fields': list(group['heading']['metadata']),
                              'heading_evidence': group['heading'], 'emitted': True})
            covered.add(key)
            continue
        directional = [(c, directions[(table, panel, c['col'])]) for c in items
                       if (table, panel, c['col']) in directions and c.get('value_present')
                       and str(c.get('value') or '').strip()]
        panel_has_directions = any(t == table and p == panel for t, p, _ in directions)
        if panel_has_directions:
            for cell, heading in directional:
                direct, evidence = direct_fields(items, survey)
                box = cell['page_bbox']
                units.append({'table': table, 'row': row, 'panel': panel, 'column': cell['col'],
                              'direction': heading['value'], 'bbox': box, 'point': center(box),
                              'direct': direct, 'direct_evidence': evidence, 'heading_evidence': heading,
                              'emitted': True})
            covered.add(key)
            continue
        present = any(c.get('value_present') and str(c.get('value') or '').strip() for c in items)
        if not present and sum(p['table'] == table for p in panels) > 1:
            continue
        box = union([c['page_bbox'] for c in items])
        direct, evidence = direct_fields(items, survey)
        units.append({'table': table, 'row': row, 'panel': panel, 'bbox': box, 'point': center(box),
                      'direct': direct, 'direct_evidence': evidence, 'emitted': True})
        covered.add(key)
    for key, row in emitted.items():
        if key not in covered:
            units.append({'table': key[0], 'row': key[1], 'panel': None, 'bbox': None, 'point': None,
                          'direct': {}, 'direct_evidence': {}, 'emitted': True})
    return units


def improved_delivery(reading, unit, codes=()):
    from .w10_v3_page import deliver

    direct, rejected = {}, {}
    for field, raw in unit.get('direct', {}).items():
        if field in unit.get('structural_fields', []):
            direct[field] = raw
            continue
        if field == 'TRANSECT' and unit.get('separate_side_column'):
            split = re.fullmatch(r'\s*(\d{1,3})\s*[A-Z]\s*', str(raw), re.I)
            if split:
                direct[field] = split[1]
                continue
        value, reason = parse_value(field, raw, codes=codes)
        if field in DATES and reason == 'unique_compact_date':
            value, reason = None, 'compact_cell_date_requires_corroboration'
        if field == 'TRANSECT' and value and value.isdigit() and len(value) > 3:
            value, reason = None, 'long_direct_transect_requires_corroboration'
        if value:
            direct[field] = value
        elif raw:
            rejected[field] = {'raw': raw, 'reason': reason}
        else:
            direct[field] = ''
    values, audit = deliver(reading, unit['point'], direct)
    for field, detail in rejected.items():
        audit[field]['rejected_direct'] = detail
    return values, audit

