import re

from datetime import date

DASHES = {"-", "—", "–", "_", "~", "--", "−", "一", "ー", "/", "\\"}


CONFUSABLE = [set(group) for group in ["0OQD", "1IL|", "5S", "8B", "2Z", "6G", "4AH", "7T", "UV", "MN", "PR", "EF", "CG", "YV"]]


def _sub_cost(first, second):
    if first == second:
        return 0.0
    return 0.4 if any(first in group and second in group for group in CONFUSABLE) else 1.0


def weighted_distance(first, second):
    rows, columns = len(first), len(second)
    distances = [[0.0] * (columns + 1) for _ in range(rows + 1)]
    for row in range(rows + 1):
        distances[row][0] = float(row)
    for column in range(columns + 1):
        distances[0][column] = float(column)
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            distances[row][column] = min(
                distances[row - 1][column] + 1,
                distances[row][column - 1] + 1,
                distances[row - 1][column - 1] + _sub_cost(first[row - 1], second[column - 1]),
            )
    return distances[rows][columns]


def _date_candidates(text, max_sep_fixes=2):
    source = text.strip()
    letters = "".join({"O": "0", "o": "0", "D": "0", "Q": "0", "θ": "0", "Θ": "0", "Ø": "0", "ø": "0",
                       "∅": "0", "⌀": "0", "l": "1", "I": "1", "i": "1", "|": "1", "!": "1", "L": "1",
                       ")": "1", "(": "1", "]": "1", "[": "1", "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8",
                       "g": "9", "q": "9", "G": "6", "b": "6", "T": "7"}.get(char, char) if char.isalpha() or char in ")(][" else char for char in source)
    base = re.sub(r"[^0-9/\-.]", "/", letters)
    penalty = 0 if letters == source else 0.5
    variants = [(base, penalty, "direct" if penalty == 0 else "letters_to_digits")]
    ones = [index for index, char in enumerate(base) if char in "17"]
    import itertools
    for count in range(1, max_sep_fixes + 1):
        for indexes in itertools.combinations(ones, count):
            chars = list(base)
            for index in indexes:
                chars[index] = "/"
            variants.append(("".join(chars), penalty + 1.2 * count, f"{count}x'1/7'_as_separator"))
    results = []
    for variant, variant_penalty, method in variants:
        parts = [part for part in re.split(r"[^0-9]+", variant) if part]
        if len(parts) == 2:
            first, year = parts
            for split in range(1, len(first)):
                results.append((first[:split], first[split:], year, variant_penalty + 1, method + "+missed_separator"))
        if len(parts) == 3:
            results.append((parts[0], parts[1], parts[2], variant_penalty, method))
        elif len(parts) == 1 and len(parts[0]) in (5, 6, 7, 8):
            digits = parts[0]
            for year_length in (2, 4):
                rest, year = digits[:-year_length], digits[-year_length:]
                for month_length in (1, 2):
                    month, day_value = rest[:month_length], rest[month_length:]
                    if 1 <= len(day_value) <= 2:
                        results.append((month, day_value, year, variant_penalty + 1.5, method + "+digit_split"))
    candidates = []
    for month, day_value, year, candidate_penalty, method in results:
        if len(year) not in (2, 4) or len(month) > 2 or len(day_value) > 2:
            continue
        month_i, day_i, year_i = int(month), int(day_value), int(year)
        if len(year) == 2:
            year_i += 2000
        if not (1 <= month_i <= 12 and 1 <= day_i <= 31 and 1990 <= year_i <= 2100):
            continue
        try:
            date(year_i, month_i, day_i)
        except ValueError:
            continue
        candidates.append((month_i, day_i, year_i, candidate_penalty, method))
    return candidates

