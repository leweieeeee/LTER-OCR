from collections import defaultdict

from .w10_v2_dates import date_from_traces

from .w10_v3_page import DATES, FIELDS, center, parse_value, valid_boxes

from .w10_v5_target import evaluate as evaluate_v5

from .w10_v5_target import targeted_improved

def evaluate(request, read, codes):
    decision = evaluate_v5(request, read, codes)
    if request['field'] in DATES and not decision['v3_proposal']['value']:
        value, reason = date_from_traces(decision['v2_evidence'])
        if value:
            decision['v3_proposal'] = {'value': value, 'reason': reason}
    return decision


def supplement_headers(reading, legacy, staged, codes):
    result = {**reading, 'entries': [dict(e) for e in reading['entries']]}
    boxes = valid_boxes(staged['page'])
    by_box = {tuple(b['bbox']): b for b in boxes}
    candidates = defaultdict(list)
    audit = []
    for entry in legacy['headers']['entries']:
        field = entry['field']
        if field not in FIELDS:
            continue
        label, bbox = entry['label_bbox'], entry['bbox']
        label_box, value_box = by_box.get(tuple(label)), by_box.get(tuple(bbox))
        if not label_box or not value_box or min(float(b.get('conf') or 0) for b in (label_box, value_box)) < .90:
            continue
        lx, ly = center(label)
        vx, vy = center(bbox)
        h = max(label[3] - label[1], bbox[3] - bbox[1], 1)
        if label != bbox and not (vx > lx and -.4*h <= bbox[0] - label[2] <= 3*h and abs(vy-ly) <= .55*h):
            continue
        raw = entry['evidence']['page']['raw']
        value, reason = parse_value(field, raw, codes=codes)
        if (not value or field in DATES and reason != 'explicit_date'
                or field == 'SITE' and codes and value not in codes
                or field == 'TRANSECT' and (not value.isdigit() or len(value) > 3)):
            continue
        scope = legacy['bounds'].get(entry.get('table'), [0, 0, staged['width'], staged['height']])
        candidates[(field, tuple(label), tuple(scope))].append({
            'field': field, 'value': value, 'raw': raw, 'reason': 'supported_literal_header',
            'confidence': min(float(b.get('conf') or 0) for b in (label_box, value_box)),
            'label_bbox': label, 'evidence_bbox': bbox, 'scope_bbox': scope,
            'kind': 'table_header' if entry.get('table') else 'page_header'})
    for (field, label, scope), entries in candidates.items():
        values = {e['value'] for e in entries}
        existing = [e for e in result['entries'] if e['field'] == field
                    and e['kind'] in ('page_header', 'table_header', 'metadata_column')
                    and max(e['scope_bbox'][0], scope[0]) < min(e['scope_bbox'][2], scope[2])
                    and max(e['scope_bbox'][1], scope[1]) < min(e['scope_bbox'][3], scope[3])]
        if len(values) != 1 or existing:
            audit.append({'field': field, 'label_bbox': list(label), 'reason': 'existing_or_ambiguous_scope',
                          'values': sorted(values)})
            continue
        result['entries'].append(entries[0])
        audit.append({'field': field, 'label_bbox': list(label), 'reason': 'accepted_literal_header',
                      'value': entries[0]['value']})
    return result, audit

