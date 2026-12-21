from collections import Counter

from .w10_scoped_guard import canonical

from .w10_v3_page import DATES, parse_value

from .w10_v3_target import evaluate as evaluate_v3, target_direct as target_direct_v3, targeted_improved

def value_key(field, value):
    return canonical(field, value) if value else ''


def model_vote(field, model, codes):
    eligible = [v for v in model if v.get('value') and (field != 'SITE' or not codes or v['value'] in codes)]
    counts = Counter(value_key(field, v['value']) for v in eligible)
    ranked = counts.most_common()
    if not ranked or ranked[0][1] < 2 or len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return next(v['value'] for v in eligible if value_key(field, v['value']) == ranked[0][0])


def evaluate(request, read, codes):
    decision = evaluate_v3(request, read, codes)
    field = request['field']
    page, page_reason = parse_value(field, request.get('page_raw', ''), codes=codes)
    if field == 'SITE' and codes and page not in codes:
        page = None
    votes = [model_vote(field, model, codes) for model in decision['v3_models']]
    keys = [value_key(field, v) for v in votes]
    page_key = value_key(field, page)
    value, reason = None, 'stock_models_do_not_agree'
    if keys[0] and keys[0] == keys[1]:
        candidate = votes[0]
        if field == 'TRANSECT' and (not candidate.isdigit() or len(candidate) > 3):
            reason = 'transect_needs_scoped_numeric_value'
        elif field not in DATES or page_key == keys[0] or all(
                any(v.get('value') and value_key(field, v['value']) == keys[0] and v['reason'] == 'explicit_date'
                    for v in model) for model in decision['v3_models']):
            value, reason = candidate, 'two_stock_models_agree'
        else:
            reason = 'compact_date_without_page_agreement'
    if field in DATES and decision['v2_proposal']['value']:
        value, reason = decision['v2_proposal']['value'], decision['v2_proposal']['reason']
    if not value and page_key:
        agrees = sum(bool(k) and k == page_key for k in keys)
        conflicts = [k for k in keys if k and k != page_key]
        confidence = request.get('page_confidence') or 0
        unsafe = any(r in request['reasons'] for r in ('glyph_shape_conflict', 'conflicting_scopes'))
        valid = field != 'TRANSECT' or page.isdigit() and len(page) <= 3
        if valid and not conflicts and not unsafe:
            if agrees and (confidence >= .90 or field == 'SITE' and page in codes):
                value, reason = page, 'page_and_one_stock_model_agree'
            elif confidence >= .90 and page_reason in ('explicit_date', 'unique_compact_date', 'literal_site_code',
                                                       'numeric_transect', 'observer_digits'):
                value, reason = page, 'page_read_without_contradictory_stock_evidence'
    decision.update(v3_proposal={'value': value, 'reason': reason}, v3_votes=votes,
                    page_proposal={'value': page, 'reason': page_reason})
    return decision


def target_direct(unit, requests, decisions, staged, mode):
    result = {**unit, 'direct': dict(unit.get('direct') or {}),
              'direct_evidence': dict(unit.get('direct_evidence') or {})}
    audit = []
    for request in requests:
        if request['kind'] != 'cell_marker':
            continue
        source, field = request['evidence'], request['field']
        if (source.get('table') != unit['table'] or source.get('panel') != unit.get('panel')
                or str(source.get('row')) != str(unit['row'])):
            continue
        groups = staged['logical'].get((unit['table'], unit.get('panel')), [])
        group = next((g for g in groups if source.get('col') in g['columns']), None)
        if group and group['id'] != unit.get('logical_panel'):
            continue
        evidence = result['direct_evidence'].get(field, [])
        cols = {e['col'] for e in evidence if 'col' in e}
        before = result['direct'].get(field, '')
        if cols and (source.get('col') not in cols or len(cols) > 1):
            audit.append({'request_id': request['request_id'], 'field': field, 'before': before,
                          'after': before, 'reason': 'ambiguous_or_different_metadata_column'})
            continue
        stroke = next((e for e in evidence if e.get('reason') == 'supported_metadata_stroke'
                       and e.get('col') == source.get('col')), None)
        if mode == 'improved' and stroke:
            value = decisions[request['request_id']]['v3_proposal']['value']
            audit.append({'request_id': request['request_id'], 'field': field, 'before': before,
                          'after': before, 'reason': 'target_confirms_supported_stroke' if value == before
                          else 'retain_supported_stroke_over_cell_read', 'target_value': value})
            continue
        result, changes = target_direct_v3(result, [request], decisions, staged, mode)
        audit.extend(changes)
    return result, audit

