import re

from collections import defaultdict

from .w10_scoped_guard import site_value

from .w10_v3_page import center, label_parts

from .w10_v3_records import union

def site_lists(staged, survey, codes):
    if not codes:
        return []
    boxes = [b for b in staged['page'].get('boxes', []) if len(b.get('bbox') or []) == 4]
    lists = []
    for label in boxes:
        parts = label_parts(label.get('text'), survey)
        if not parts or parts[0] != 'SITE':
            continue
        x, y = center(label['bbox'])
        h = max(1, label['bbox'][3] - label['bbox'][1])
        near = []
        for box in boxes:
            bx, by = center(box['bbox'])
            if (box is not label and not label['bbox'][0] - .4*h <= bx <= label['bbox'][2] + 6*h
                    or abs(by-y) > 1.4*h):
                continue
            text = str(box.get('text') or '').strip()
            if box is label:
                text = parts[2]
            if not text or not re.fullmatch(r'[A-Za-z0-9/+| ,]+', text):
                continue
            tokens = re.split(r'\s*[/+|,]\s*', text.strip(' /+|,'))
            values = []
            for token in tokens:
                value, _ = site_value(token.strip(), codes)
                if not value or value not in codes:
                    break
                values.append(value)
            else:
                near.append((bx, box, text, values))
        near.sort(key=lambda item: item[0])
        raw = ' '.join(item[2] for item in near)
        values = [value for item in near for value in item[3]]
        if len(values) >= 2 and len(set(values)) == len(values) and re.search(r'[/+|,]', raw):
            lists.append({'values': values, 'raw': raw, 'label_bbox': label['bbox'],
                          'bbox': union([item[1]['bbox'] for item in near]),
                          'source_boxes': [item[1] for item in near]})
    return lists


def site_blocks(staged, survey, codes):
    lists = site_lists(staged, survey, codes)
    if len(lists) != 1:
        return []
    header = lists[0]
    tables = defaultdict(lambda: defaultdict(list))
    for cell in staged['cells']:
        tables[(cell['table'], cell.get('panel'))][cell['row']].append(cell)
    possible = []
    for (table, panel), rows in tables.items():
        if len(rows) < 3:
            continue
        active = []
        for row, cells in sorted(rows.items()):
            cells = sorted(cells, key=lambda c: c['col'])
            has_text = any(str(c.get('raw') or '').strip() for c in cells[1:])
            if has_text:
                active.append(row)
        groups = []
        for row in active:
            if not groups or row > groups[-1][-1] + 1:
                groups.append([])
            groups[-1].append(row)
        if len(groups) != len(header['values']) or any(len(g) < 2 for g in groups):
            continue
        bounds = []
        for group in groups:
            boxes = [c['page_bbox'] for r in group for c in rows[r]]
            bounds.append(union(boxes))
        if any(b[2] - b[0] < .15 * staged['width'] for b in bounds):
            continue
        panel_bbox = union(bounds)
        margin = [b for b in staged['page'].get('boxes', []) if len(b.get('bbox') or []) == 4
                  and center(b['bbox'])[0] < panel_bbox[0]
                  and b['bbox'][3] - b['bbox'][1] > .5 * (b['bbox'][2] - b['bbox'][0])]
        for index, (group, box, value) in enumerate(zip(groups, bounds, header['values'], strict=True)):
            markers = [b for b in margin if box[1] <= center(b['bbox'])[1] < box[3]]
            marker = markers[0] if len(markers) == 1 else None
            possible.append({'table': table, 'panel': panel, 'first_row': group[0], 'last_row': group[-1],
                'field': 'SITE', 'value': value, 'raw': header['raw'], 'scope_bbox': box,
                'anchor_bbox': marker['bbox'] if marker else header['bbox'], 'marker': marker,
                'header': header, 'block_index': index, 'reason': 'ordered_site_list_and_separated_rows'})
    if len(possible) != len(header['values']):
        return []
    return possible

