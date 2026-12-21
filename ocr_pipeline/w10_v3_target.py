import re

from collections import Counter

from .w10_scoped_guard import field_value, raw_from_box, select_value

from .w10_stock_read import stock_value

from .w10_v3_page import DATES, center, inside, label_parts, parse_value

def same_box(a, b, tolerance=2):
    return bool(len(a or []) == 4 and len(b or []) == 4 and all(abs(x-y) <= tolerance for x, y in zip(a, b)))


def target_raw(text, field, survey):
    text = str(text or '').strip()
    parts = label_parts(text, survey)
    if parts and parts[0] == field:
        return parts[2]
    return raw_from_box(text, field, survey, True) if parts else text


def winner(votes):
    counts = Counter(v['value'] for v in votes if v.get('value'))
    ranked = counts.most_common()
    if not ranked or ranked[0][1] < 2 or len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def evaluate(request, read, codes):
    field, survey = request['field'], request['survey']
    raw = request.get('page_raw', '')
    v2_models, v3_models = [], []
    for model in read['models']:
        older, newer = [], []
        for view in model:
            text = target_raw(view.get('text'), field, survey)
            old, old_reason = field_value(field, text, codes)
            new, new_reason = parse_value(field, text, codes=codes)
            meta = {'raw': text, 'view': view['view'], 'orientation': view.get('orientation'),
                    'confidence': view.get('confidence'), 'pixel_sha256': view['pixel_sha256']}
            older.append({**meta, 'value': old, 'reason': old_reason})
            newer.append({**meta, 'value': new, 'reason': new_reason})
        v2_models.append(older)
        v3_models.append(newer)
    page_old, page_reason = field_value(field, raw, codes)
    entry = {'field': field, 'evidence': {'page': {'raw': raw, 'value': page_old, 'reason': page_reason},
                                        'models': v2_models}}
    old_value, old_reason = select_value(entry, '', True, codes)
    stock = None
    for view in read['models'][0]:
        if view.get('orientation') is None and view['view'] == 'original_pad6':
            stock = stock_value(field, target_raw(view.get('text'), field, survey))
            break
    votes = [winner(model) for model in v3_models]
    value, reason = None, 'stock_models_do_not_agree'
    if len(votes) == 2 and votes[0] and votes[0] == votes[1]:
        candidate = votes[0]
        if field == 'SITE' and codes and candidate not in codes:
            reason = 'site_not_in_historical_list'
        elif field == 'TRANSECT' and (not candidate.isdigit() or len(candidate) > 3):
            reason = 'transect_needs_scoped_numeric_value'
        else:
            value, reason = candidate, 'two_stock_models_agree'
    if field in DATES and old_value:
        value, reason = old_value, old_reason
    if field in DATES and value:
        explicit = all(any(v.get('value') == value and v['reason'] == 'explicit_date' for v in model)
                       for model in v3_models)
        if not explicit and old_reason not in ('corroborated_explicit_date', 'two_model_date_agreement', 'two_model_digit_trace'):
            value, reason = None, 'date_without_explicit_or_corroborated_trace'
    return {'request_id': request['request_id'], 'field': field, 'kind': request['kind'],
            'bbox': request['bbox'], 'label_bbox': request['label_bbox'], 'reasons': request['reasons'],
            'page_raw': raw, 'v2_evidence': entry, 'v3_models': v3_models,
            'stock_original_view': stock, 'v2_proposal': {'value': old_value, 'reason': old_reason},
            'v3_proposal': {'value': value, 'reason': reason}, 'v3_votes': votes}


def target_scope(request, staged):
    point = center(request['label_bbox'])
    owners = [p for p in staged['panels'] if inside(point, p['bbox'])
              and point[1] >= p['body_top'] - 2*p['row_height']]
    owner = owners[0]['id'] if len(owners) == 1 else None
    top = min((p['bbox'][1] for p in staged['panels']), default=staged['height'])
    return owner, not owner and point[1] < top


def targeted_improved(reading, staged, requests, decisions):
    result = {**reading, 'entries': [dict(e) for e in reading['entries']]}
    for request in requests:
        if request['kind'] not in ('header', 'missing_header'):
            continue
        decision = decisions[request['request_id']]
        value = decision['v3_proposal']['value']
        matches = [e for e in result['entries'] if e['field'] == request['field']
                   and same_box(e.get('label_bbox'), request['label_bbox'])
                   and same_box(e.get('evidence_bbox'), request['bbox'])]
        if not value:
            strong_page = (request.get('page_confidence') or 0) >= .90 and not any(
                reason in request['reasons'] for reason in ('conflicting_scopes', 'glyph_shape_conflict', 'nonexplicit_date'))
            if not strong_page:
                result['entries'] = [e for e in result['entries'] if e not in matches]
            continue
        if matches:
            for entry in matches:
                entry.update(value=value, reason=decision['v3_proposal']['reason'], target_request=request['request_id'])
        else:
            table, above = target_scope(request, staged)
            panel = next((p for p in staged['panels'] if p['id'] == table), None)
            scope = panel['bbox'] if panel else [0, 0, staged['width'], staged['height']]
            result['entries'].append({'field': request['field'], 'value': value, 'raw': request['page_raw'],
                'reason': decision['v3_proposal']['reason'], 'kind': 'table_header' if panel else 'page_header',
                'label_bbox': request['label_bbox'], 'evidence_bbox': request['bbox'], 'scope_bbox': scope,
                'target_request': request['request_id']})
    return result


def target_direct(unit, requests, decisions, staged, mode):
    direct = dict(unit.get('direct') or {})
    evidence = dict(unit.get('direct_evidence') or {})
    changes = []
    for request in requests:
        if request['kind'] != 'cell_marker':
            continue
        source = request['evidence']
        if (source.get('table') != unit['table'] or source.get('panel') != unit.get('panel')
                or str(source.get('row')) != str(unit['row'])):
            continue
        groups = staged['logical'].get((unit['table'], unit.get('panel')), [])
        group = next((g for g in groups if source.get('col') in g['columns']), None)
        if group and group['id'] != unit.get('logical_panel'):
            continue
        field = request['field']
        decision = decisions[request['request_id']]
        value = (decision['stock_original_view'] if mode == 'stock' else
                 decision['v3_proposal']['value'] if mode == 'improved' else None)
        if value:
            changes.append({'request_id': request['request_id'], 'field': field, 'before': direct.get(field, ''),
                            'after': value, 'reason': 'targeted_' + mode})
            direct[field] = value
            evidence[field] = [{'source': 'targeted_' + mode, 'request_id': request['request_id'], 'value': value}]
        elif mode == 'improved' and field in direct:
            split = (field == 'TRANSECT' and unit.get('separate_side_column')
                     and re.fullmatch(r'\s*\d{1,3}\s*[A-Z]\s*', str(direct[field]), re.I))
            if not split:
                direct[field] = ''
                changes.append({'request_id': request['request_id'], 'field': field, 'before': unit['direct'].get(field, ''),
                                'after': '', 'reason': 'targeted_read_not_corroborated'})
    return {**unit, 'direct': direct, 'direct_evidence': evidence}, changes

