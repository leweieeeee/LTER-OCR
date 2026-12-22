import re

from collections import Counter

from datetime import date

from .date_normalization import parse_explicit_date

from .w10_header_dates import recover_compact_labeled_value

from .w10_header_geometry import labels_in

DATE_FIELDS = {'DATE', 'DATE_COLLECTED', 'DATE_SORTED'}


SITE_CONFUSIONS = ({'U', 'V'}, {'I', '1', 'L'}, {'O', '0'}, {'S', '5'}, {'B', '8'}, {'Z', '2'}, {'G', '6'})


LENGTH_CONFUSIONS = ({'I', '1', 'L'}, {'O', '0'}, {'S', '5'}, {'B', '8'}, {'Z', '2'}, {'G', '6'}, {'N', 'V'})


TRANSECT_HEADING = re.compile(r'^(?:TR|TRANSECT)\s*[:=]?\s*(\d{1,4})\s*$', re.I)


def length_distance(raw, code):
    if len(raw) == len(code):
        return sum(0 if a == b else 1 if any(a in group and b in group for group in LENGTH_CONFUSIONS) else 3
                   for a, b in zip(raw, code))
    if abs(len(raw) - len(code)) != 1:
        return 99
    longer, shorter = (raw, code) if len(raw) > len(code) else (code, raw)
    return min((2 + length_distance(longer[:i] + longer[i + 1:], shorter)
                for i in range(len(longer))), default=99)


def confusion_distance(raw, code):
    if len(raw) == len(code):
        return sum(0 if a == b else 1 if any(a in group and b in group for group in SITE_CONFUSIONS) else 3
                   for a, b in zip(raw, code))
    return length_distance(raw, code)


def site_value(raw, codes, allow_novel=False):
    value = re.sub(r'^\s*[:=]\s*', '', str(raw)).strip(' \t:;,_=|').upper()
    parenthesized = re.fullmatch(r'[A-Z][A-Z .-]+\s*\(([A-Z]{2,8})\)', value)
    if parenthesized:
        value = parenthesized[1]
    if value in codes:
        return value, 'verified_site_literal'
    if re.fullmatch(r'[A-Z0-9/]{2,10}', value) and codes:
        if '/' in value and any(part in codes for part in value.split('/')):
            return None, 'multiple_site_candidates'
        compact = value.replace('/', '')
        ranked = sorted((confusion_distance(compact, code), code) for code in codes)
        if ranked and ranked[0][0] <= 2:
            if len(ranked) == 1 or ranked[0][0] < ranked[1][0]:
                return ranked[0][1], 'unique_verified_site_confusion'
            return None, 'ambiguous_verified_site'
        if re.fullmatch(r'[A-Z]{5,8}', value):
            shortened = [code for code in codes if 1 <= len(value) - len(code) <= 2 and value[:2] == code[:2]
                         and re.fullmatch('.*'.join(map(re.escape, code)), value)]
            if len(shortened) == 1:
                return shortened[0], 'unique_verified_site_abbreviation'
    if (allow_novel and re.fullmatch(r'[A-Z]{3,5}', value)
            and not any(code.startswith(value) or code.endswith(value) for code in codes)):
        return value, 'unseen_site_literal'
    return None, 'unsupported_site'


def field_value(field, raw, codes, allow_novel=False):
    raw = ('' if raw is None else str(raw)).strip(' \t:;_=|')
    if not raw:
        return None, 'empty'
    if field in DATE_FIELDS | {'TRANSECT', 'OBS_CODE'}:
        raw = raw.replace('Ø', '0').replace('ø', '0')
    if field == 'SITE':
        return site_value(raw, codes, allow_novel)
    if field == 'OBS_CODE':
        if re.fullmatch(r'\d(?:\s+\d){1,3}', raw):
            return re.sub(r'\s+', '', raw), 'joined_observer_digits'
        return (raw, 'observer_digits') if re.fullmatch(r'\d{1,6}', raw) else (None, 'invalid_observer')
    if field == 'TRANSECT':
        if re.fullmatch(r'\d{1,4}', raw):
            return raw, 'numeric_transect'
        if re.fullmatch(r'[A-Za-z1]{2}\s*\d{1,3}', raw):
            return re.sub(r'\s+', '', raw).upper(), 'prefixed_transect'
        return None, 'invalid_transect'
    if field in DATE_FIELDS:
        if re.fullmatch(r'\d{1,2}\s*[/.,-]\s*\d{1,2}\s*[/.,-]\s*(?:\d{2}|\d{4})', raw):
            parsed = parse_explicit_date(raw)
            if parsed['status'] == 'valid':
                return parsed['display'], 'explicit_date'
        value, reason = recover_compact_labeled_value(raw)
        return value, reason if value else 'invalid_date'
    return None, 'unsupported_field'


def raw_from_box(text, field, survey, labeled):
    text = str(text or '')
    if not labeled:
        return text.strip()
    matches = labels_in(text, survey)
    for index, (candidate, _, end) in enumerate(matches):
        if candidate == field:
            stop = matches[index + 1][1] if index + 1 < len(matches) else len(text)
            return text[end:stop].strip(' \t:;,_=|')
    return ''


def model_vote(votes):
    counts = Counter(v['value'] for v in votes if v.get('value'))
    if not counts:
        return None
    ranked = counts.most_common()
    return ranked[0][0] if ranked[0][1] >= 2 and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]) else None


def canonical(field, value):
    value = ('' if value is None else str(value)).strip().upper()
    if field in DATE_FIELDS and value:
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            parsed = parse_explicit_date(value)
            if parsed['status'] == 'valid':
                return parsed['calendar_key']
    return ''.join(value.split())


def date_from_views(entry):
    page = entry['evidence']['page']
    models = entry['evidence']['models']
    explicit = []
    for model in models:
        counts = Counter(canonical('DATE', v['value']) for v in model
                         if v.get('value') and v.get('reason') == 'explicit_date')
        explicit.append(counts)
    candidates = {v for counts in explicit for v in counts}
    if len(candidates) == 1:
        key = next(iter(candidates))
        strong = any(counts[key] >= 2 for counts in explicit)
        other = sum(bool(counts[key]) for counts in explicit) > 1
        page_digits = re.sub(r'\D', '', page.get('raw', ''))
        matching_read = next(v for model in models for v in model
                             if v.get('reason') == 'explicit_date' and canonical('DATE', v.get('value')) == key)
        display_digits = re.sub(r'\D', '', str(matching_read['value']))
        if strong and (other or page_digits == display_digits):
            return matching_read['value'], 'corroborated_explicit_date'
    compact_votes = [model_vote(model) for model in models]
    if len(compact_votes) == 2 and all(compact_votes) and len({canonical('DATE', v) for v in compact_votes}) == 1:
        return compact_votes[0], 'two_model_date_agreement'
    candidate = page.get('value')
    if candidate and len(models) == 2 and date_trace_matches(page.get('raw', ''), candidate):
        reads = [v for model in models for v in model if v.get('value')]
        if (reads and all(canonical('DATE', v['value']) == canonical('DATE', candidate) for v in reads)
                and all(sum(date_trace_matches(v.get('raw', ''), candidate) for v in model) >= 2
                        for model in models)):
            return candidate, 'two_model_digit_trace'
    return None, 'uncorroborated_date_digits'


def date_trace_matches(raw, candidate):
    try:
        parsed = date.fromisoformat(canonical('DATE', candidate))
    except (TypeError, ValueError):
        return False
    text = str(raw or '').upper().replace('O', '0').replace('Ø', '0')
    separator = r'[\s/.,_|:\-1]{1,4}'
    month = rf'0?{parsed.month}' if parsed.month < 10 else str(parsed.month)
    day = rf'0?{parsed.day}' if parsed.day < 10 else str(parsed.day)
    year = rf'(?:{parsed.year}|{str(parsed.year)[-2:]})'
    return bool(re.fullmatch(rf'\s*{month}{separator}{day}{separator}{year}\s*', text))


def select_value(entry, fallback, use_views, codes):
    field = entry['field']
    page = entry['evidence']['page'].get('value')
    models = entry['evidence']['models']
    page_raw = entry['evidence']['page'].get('raw', '')
    if field in DATE_FIELDS:
        if use_views:
            value, reason = date_from_views(entry)
        else:
            value, reason = page, 'page_ocr'
            if entry['evidence']['page'].get('reason') != 'explicit_date':
                return None, 'uncorroborated_compact_date'
            if ',' in page_raw and canonical(field, value) != canonical(field, fallback):
                return None, 'uncorroborated_comma_date'
        if value and fallback and canonical(field, value) != canonical(field, fallback):
            if reason not in ('corroborated_explicit_date', 'two_model_date_agreement', 'two_model_digit_trace'):
                return None, 'candidate_disagrees_with_existing'
        return value, reason
    if field == 'SITE' and not page and use_views:
        literal = re.sub(r'\s+', '', page_raw).upper()
        if re.fullmatch(r'[A-Z]{3,5}', literal):
            repeats = [sum(v['raw'].upper() == literal for v in model) for model in models]
            if len(repeats) == 2 and min(repeats) >= 2:
                page = literal
    if not use_views:
        value, reason = page, 'page_ocr'
    else:
        votes = [model_vote(model) for model in models]
        supported = [v for v in votes if v]
        if len(set(supported)) > 1:
            return None, 'models_disagree'
        value = supported[0] if supported else None
        reason = 'stock_crop_agreement' if len(supported) > 1 else 'stock_crop_views'
        verified_site = field == 'SITE' and value in codes and str(fallback).upper() not in codes
        if (value and not supported[1:] and value != page and fallback and value != fallback
                and not verified_site):
            return None, 'single_model_disagrees_with_existing'
        if not value:
            value, reason = page, 'page_ocr_fallback'
    if value and fallback and canonical(field, value) != canonical(field, fallback):
        if field == 'SITE' and value in codes and str(fallback).upper() not in codes:
            return value, 'verified_site_correction'
        if not use_views or (reason != 'stock_crop_agreement' and canonical(field, page) != canonical(field, value)):
            return None, 'candidate_disagrees_with_existing'
    return value, reason

