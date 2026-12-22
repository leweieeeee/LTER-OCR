from .w10_header_geometry import center as old_center, labels_in

from .w10_scoped_guard import TRANSECT_HEADING, field_value, raw_from_box

from .w10_stock_read import associated_stock

from .w10_v3_page import inside, valid_boxes

def extract_page(page, width, height, survey, codes=(), panels=()):
    boxes = valid_boxes(page)
    stock, entries = [], []
    bounds = {p['id']: p['bbox'] for p in panels}
    if not bounds:
        bounds = {'table_0': [0, .10 * height, width, height]}
    for index, box in enumerate(boxes):
        point = old_center(box['bbox'])
        if point[1] > .8 * height:
            continue
        if any(inside(point, p['bbox']) and point[1] > p.get('body_top', height) + 3 for p in panels):
            continue
        owners = [(name, bbox) for name, bbox in bounds.items() if inside(point, bbox)]
        owner = owners[0][0] if len(owners) == 1 else None
        above = not owners and point[1] < min(b[1] for b in bounds.values())
        if not owner and not above:
            continue
        for field in dict.fromkeys(f for f, _, _ in labels_in(box['text'], survey)):
            common = {'field': field, 'label_bbox': box['bbox'], 'label_text': box['text'],
                      'table': owner, 'above_all': above}
            for item in associated_stock(index, boxes, field, survey):
                stock.append({**common, **item})
            raw = raw_from_box(box['text'], field, survey, True)
            value_box = box
            if not raw:
                options = associated_stock(index, boxes, field, survey)
                if options:
                    raw = options[0].get('raw', '')
                    value_box = next((b for b in boxes if b['bbox'] == options[0].get('value_bbox')), box)
            if not raw:
                continue
            value, reason = field_value(field, raw, codes)
            entries.append({**common, 'bbox': value_box['bbox'], 'kind': 'labeled_box',
                            'evidence': {'page': {'raw': raw, 'value': value, 'reason': reason},
                                         'models': [[], []]}})
    table_headers = []
    for box in boxes:
        match = TRANSECT_HEADING.fullmatch(box['text'])
        if not match:
            continue
        point = old_center(box['bbox'])
        for panel in panels:
            if inside(point, panel['bbox']) and point[1] <= panel['body_top'] + 3:
                table_headers.append({'field': 'TRANSECT', 'value': match[1], 'table': panel['id'],
                                      'scope_x': [panel['bbox'][0], panel['bbox'][2]],
                                      'bbox': box['bbox'], 'reason': 'printed_table_heading'})
    headers = {'version': 1, 'survey': survey, 'entries': entries, 'table_headers': table_headers,
               'column_fields': {p['id']: p.get('metadata_fields', []) for p in panels} if panels else
                                {name: [] for name in bounds}, 'table_bounds': bounds}
    return {'headers': headers, 'stock': stock, 'bounds': bounds}

