import re

from functools import lru_cache

from .date_normalization import parse_explicit_date

SEPARATOR = re.compile(r'[\s/.,_:|\-–—1]{0,3}')


def separator_cost(text):
    if not text:
        return 1
    if text.count('1') > 1:
        return None
    return 2 if '1' in text else 0


@lru_cache(maxsize=8192)
def date_traces(raw):
    text = re.sub(r'^\s*DATE(?:\s+(?:COLLECTED|SORTED))?\s*[:=]?\s*', '', str(raw or ''), flags=re.I).strip()
    if not text or len(text) > 20:
        return {}
    cost = 0
    text = text.upper().replace('Ø', '0').replace('O', '0')
    if text.startswith('B'):
        text, cost = '8' + text[1:], 2
    if not re.fullmatch(r'[0-9\s/.,_:|\-–—]+', text):
        return {}
    result = {}
    for month_size in (1, 2):
        month = text[:month_size]
        if not month.isdigit() or not 1 <= int(month) <= 12:
            continue
        for first in range(4):
            a = text[month_size:month_size + first]
            if len(a) != first or not SEPARATOR.fullmatch(a) or (ca := separator_cost(a)) is None:
                continue
            start = month_size + first
            for day_size in (1, 2):
                day = text[start:start + day_size]
                if len(day) != day_size or not day.isdigit() or not 1 <= int(day) <= 31:
                    continue
                for second in range(4):
                    end = start + day_size
                    b = text[end:end + second]
                    if len(b) != second or not SEPARATOR.fullmatch(b) or (cb := separator_cost(b)) is None:
                        continue
                    year = text[end + second:]
                    if len(year) not in (2, 4) or not year.isdigit() or len(year) == 4 and not year.startswith(('19', '20')):
                        continue
                    parsed = parse_explicit_date(f'{month}/{day}/{year}')
                    if parsed['status'] != 'valid':
                        continue
                    key = parsed['calendar_key']
                    score = cost + ca + cb
                    result[key] = min(result.get(key, 100), score)
    return result


def best_traces(raw):
    traces = date_traces(str(raw or ''))
    if not traces:
        return set()
    minimum = min(traces.values())
    return {value for value, score in traces.items() if score == minimum}


def best_trace(raw):
    best = best_traces(raw)
    return next(iter(best)) if len(best) == 1 else None


def date_from_traces(entry):
    evidence = entry.get('evidence', {})
    page_raw = evidence.get('page', {}).get('raw', '')
    page = best_trace(page_raw)
    if not page:
        return None, 'page_date_trace_ambiguous'
    models = evidence.get('models', [])
    if len(models) != 2:
        return None, 'missing_stock_models'
    votes = []
    for reads in models:
        traces = [best_traces(read.get('raw', '')) for read in reads]
        if sum(page in trace for trace in traces) < 2 or not any(trace == {page} for trace in traces):
            return None, 'stock_date_traces_disagree'
        for read in reads:
            raw = str(read.get('raw') or '')
            explicit = parse_explicit_date(raw)
            if explicit['status'] == 'valid' and explicit['calendar_key'] != page:
                return None, 'explicit_date_conflict'
        votes.append(sum(page in trace for trace in traces))
    if min(votes) < 2:
        return None, 'stock_date_traces_disagree'
    year, month, day = page.split('-')
    display_year = year[-2:] if 1969 <= int(year) <= 2068 else year
    return f'{int(month)}/{int(day)}/{display_year}', 'page_and_two_stock_date_traces'

