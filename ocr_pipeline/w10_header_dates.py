import re

from itertools import combinations

from .date_normalization import parse_explicit_date

def recover_compact_labeled_value(raw):
    text = str(raw or '').strip()
    if not re.fullmatch(r'[\d/\s]+', text):
        return None, 'unsupported_date_characters'
    compact = re.sub(r'\s+', '', text)
    if parse_explicit_date(compact)['status'] == 'valid':
        return None, 'already_explicit_date'
    possibilities = {}
    for month_size in (1, 2):
        for day_size in (1, 2):
            for year_size in (2, 4):
                if len(compact) != month_size + day_size + year_size + 2:
                    continue
                month = compact[:month_size]
                first = compact[month_size:month_size + 1]
                day = compact[month_size + 1:month_size + 1 + day_size]
                second = compact[month_size + 1 + day_size:month_size + 2 + day_size]
                year = compact[-year_size:]
                if not (month.isdigit() and day.isdigit() and year.isdigit()):
                    continue
                if first not in ('/', '1') or second not in ('/', '1') or '1' not in (first, second):
                    continue
                if year_size == 4 and not year.startswith(('19', '20')):
                    continue
                parsed = parse_explicit_date(f'{month}/{day}/{year}')
                if parsed['status'] == 'valid':
                    possibilities.setdefault(parsed['calendar_key'], parsed['display'])
    if len(possibilities) != 1:
        return None, 'ambiguous_calendar_split' if possibilities else 'no_valid_calendar_split'
    if re.search(r'\d\s+\d', text):
        parts = re.split(r'(?<=\d)\s+(?=\d)', text)
        parts = [re.sub(r'\s+', '', part) for part in parts]
        for size in (1, 2):
            for boundaries in combinations(range(len(parts) - 1), size):
                spaced = parts[0] + ''.join(('/' if i in boundaries else '') + part
                                            for i, part in enumerate(parts[1:]))
                for month_size in (1, 2):
                    for day_size in (1, 2):
                        for year_size in (2, 4):
                            pattern = (rf'(\d{{{month_size}}})([/1])(\d{{{day_size}}})'
                                       rf'([/1])(\d{{{year_size}}})')
                            match = re.fullmatch(pattern, spaced)
                            if not match:
                                continue
                            month, _, day, _, year = match.groups()
                            if year_size == 4 and not year.startswith(('19', '20')):
                                continue
                            parsed = parse_explicit_date(f'{month}/{day}/{year}')
                            if parsed['status'] == 'valid' and parsed['calendar_key'] not in possibilities:
                                return None, 'ambiguous_whitespace_separator'
    return next(iter(possibilities.values())), 'unique_valid_date_with_one_as_separator'

