from .w10_stock_read import stock_value

from .w10_v3_page import DATES, parse_value

from .w10_v3_target import target_raw

from .w10_v6_target import evaluate as evaluate_v6

from .w10_v5_target import value_key

def evaluate_context(request, read, codes, prior=None):
    result = evaluate_v6(request, read, codes)
    field = request['field']
    original = next((v for v in read['models'][0] if v['view'] == 'context_original_2x'), None)
    result['stock_original_view'] = stock_value(field, target_raw(original.get('text'), field, request['survey'])) if original else None
    votes = result['v3_votes']
    keys = [value_key(field, v) for v in votes]
    proposal = result['v3_proposal']
    if keys[0] and keys[0] == keys[1]:
        value = votes[0]
        if field != 'SITE' or not codes or value in codes:
            result['v3_proposal'] = {'value': value, 'reason': 'context_two_stock_models_agree'}
            return result
    if field in DATES and prior:
        page, reason = parse_value(field, request.get('page_raw'), codes=codes)
        page_key = value_key(field, page)
        prior_keys = {value_key(field, v) for v in prior['v3_votes'] if v}
        supporting = [model for model in result['v3_models'] if len(model) == 3
                      and all(v.get('value') and value_key(field, v['value']) == page_key for v in model)]
        conflicting = [v for model in result['v3_models'] for v in model
                       if v.get('value') and value_key(field, v['value']) != page_key]
        if (page_key and reason in ('explicit_date', 'confused_date', 'unique_compact_date')
                and (request.get('page_confidence') or 0) >= .90 and page_key in prior_keys
                and supporting and not conflicting):
            result['v3_proposal'] = {'value': page, 'reason': 'page_and_repeated_context_date_agree'}
            return result
    result['v3_proposal'] = {'value': None, 'reason': 'context_read_not_corroborated'}
    return result

