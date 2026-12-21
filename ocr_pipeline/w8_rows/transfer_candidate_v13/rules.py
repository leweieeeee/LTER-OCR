import json

import re

from datetime import date

from statistics import median

import cv2

from ..columns import _column_names

from ...common import norm_label

from ...w8_hard.engine import string_value

from .marks import adaptive_slash, cell_ink, character_gaps, glyphs_by_x, horizontal_mark, oval_evidence

_MEASURE = re.compile(r"(?:COUNT(?:_\d+)?|SIZE(?:_CM)?(?:_\d+)?|SIZE_OR_COUNT(?:_SIZE)?(?:_\d+)?|F_1M|FRONDS_1M|FRONDS_SFC|F_SFC|"
                      r"SFC_LONG|SFC_LENGTH|MEAN_F|MEAN_FROND|DEPTH|DIST|DISTANCE(?:_M)?|WET_WT|OLD|NEW)")


_INTEGER = re.compile(r"(?:COUNT(?:_\d+)?|F_1M|FRONDS_1M|FRONDS_SFC|F_SFC|OLD|NEW)")


_DASHES = {"-", "–", "—", "−"}


_IDENTIFIER = re.compile(r"(?:^|_)(?:ID|TAG|PLOT|TRANSECT|QUAD|SECTION|SITE|DATE|ROW|NO|NUMBER|CODE|"
                         r"SPECIES|SIDE|STATION|REPLICATE)(?:_|$)")


_CODE_FIELD = re.compile(r"(?:CODE|SP_CODE|SPECIES|SITE|SIDE(?:_\d+)*|C_P_T(?:_\d+)*|DIR[12])")


_SIZE_COUNT = re.compile(r"SIZE_OR_COUNT(?:_SIZE)?(?:_\d+)?")


_LIST_ITEM = r"\d+(?:\.\d+)?(?:\(\d+(?:\.\d+)?\))?"


_CHAR_DIGITS = {"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1",
                "S": "5", "B": "8", "Z": "2", "G": "6", "q": "9"}


def _measurement_kind(field, context):
    if _MEASURE.fullmatch(field):
        return "int" if _INTEGER.fullmatch(field) else "decimal"
    if _IDENTIFIER.search(field):
        return None
    roles = {norm_label(k): v for k, v in (context.get("field_roles") or {}).items()}
    profiles = {norm_label(k): v for k, v in (context.get("profiles") or {}).items()}
    role, profile = roles.get(field), profiles.get(field, {})
    if role in ("int", "decimal") and profile.get("type_ratio", 0) >= .75:
        return role
    return None


def _zero_alternative(char):
    return _alternative(char, "0", .25)


def _alternative(char, target, minimum):
    alternatives = char.get("top5") or char.get("alternatives") or char.get("top_k") or []
    if isinstance(alternatives, dict):
        alternatives = [{"char": k, "confidence": v} for k, v in alternatives.items()]
    return any(a.get("char") == target and float(a.get("confidence", a.get("score", 0))) >= minimum
               for a in alternatives if isinstance(a, dict))


def _characters(cell, raw):
    chars = [c for c in cell.get("row_characters", []) if not c["char"].isspace()]
    return chars if "".join(c["char"] for c in chars) == raw else []


def _typed_number(cell, raw, kind):
    chars = _characters(cell, raw)
    if not chars:
        return None
    changes = [(i, c, _CHAR_DIGITS[c["char"]]) for i, c in enumerate(chars) if c["char"] in _CHAR_DIGITS]
    if len(changes) != 1 or any(c["char"] not in _CHAR_DIGITS and c["char"] not in "0123456789.," for c in chars):
        return None
    i, char, target = changes[0]
    if not _alternative(char, target, .04):
        return None
    value = raw[:i] + target + raw[i+1:]
    if not _number(value, kind):
        return None
    return value, {"index": i, "raw_character": char["char"], "target": target, "top5": char.get("top5", [])}


def _valid_date(value):
    match = re.fullmatch(r"(\d{1,2})([/-])(\d{1,2})\2(\d{2}|\d{4})", value)
    if not match:
        return False
    month, day, year = int(match[1]), int(match[3]), int(match[4])
    if len(match[4]) == 2:
        year += 2000
    if not 1900 <= year <= 2100:
        return False
    try:
        date(year, month, day)
        return True
    except ValueError:
        return False


def _date_proposal(cell, raw):
    chars = _characters(cell, raw)
    if not chars or _valid_date(raw):
        return None
    changes = [(i, c, _CHAR_DIGITS[c["char"]]) for i, c in enumerate(chars) if c["char"] in _CHAR_DIGITS]
    if len(changes) != 1:
        return None
    i, char, target = changes[0]
    if not _alternative(char, target, .04):
        return None
    value = raw[:i] + target + raw[i+1:]
    if _valid_date(value):
        return value, {"index": i, "raw_character": char["char"], "target": target, "top5": char.get("top5", [])}
    return None


def _code_vocabulary(field, context):
    if not _CODE_FIELD.fullmatch(field):
        return set()
    profiles = {norm_label(k): v for k, v in (context.get("profiles") or {}).items()}
    books = {norm_label(k): v for k, v in (context.get("codebook") or {}).items()}
    if field == "CODE" and field not in profiles and "SP_CODE" in profiles:
        field = "SP_CODE"
    vocab = set(profiles.get(field, {}).get("vocab") or {}) | set(books.get(field) or [])
    return {str(v).upper() for v in vocab if re.fullmatch(r"[A-Za-z0-9]{1,12}", str(v))}


def _trusted_codes(field, context):
    books = {norm_label(k): v for k, v in (context.get("codebook") or {}).items()}
    if field == "CODE" and field not in books and "SP_CODE" in books:
        field = "SP_CODE"
    return {str(v).upper() for v in books.get(field, [])} if _CODE_FIELD.fullmatch(field) else set()


def _code_proposal(cell, raw, vocabulary, support, trusted=frozenset()):
    if not vocabulary or not re.fullmatch(r"[A-Za-z0-9]{1,12}", raw) or raw.upper() in vocabulary:
        return None
    chars = _characters(cell, raw)
    if not chars:
        return None
    options = []
    for value in vocabulary:
        if len(value) != len(raw):
            continue
        differences = [i for i, (a, b) in enumerate(zip(raw.upper(), value)) if a != b]
        if len(differences) != 1:
            continue
        i = differences[0]
        if ((support.get(value, 0) and _alternative(chars[i], value[i], .06)) or
                (value in trusted and _alternative(chars[i], value[i], .20))):
            options.append((value, i))
    if len(options) != 1:
        return None
    value, i = options[0]
    return value, {"index": i, "raw_character": raw[i], "target": value[i],
                   "matching_rows": support.get(value, 0), "catalog_supported": value in trusted,
                   "top5": chars[i].get("top5", [])}


def _list_proposal(field, cell, raw, before, image):
    if not _SIZE_COUNT.fullmatch(field) or before not in ("", raw) or not re.search(r"[(),]", raw):
        return None
    compact = re.sub(r"\s+", "", raw)
    chars = _characters(cell, compact)
    if not chars or sum(float(c.get("confidence") or 0) for c in chars) / len(chars) < .8:
        return None
    separated = re.sub(r"\)(?=\d+\()", "),", compact)
    if not re.fullmatch(rf"{_LIST_ITEM}(?:,{_LIST_ITEM})*", separated):
        return None
    inserted = []
    if compact.count(",") >= 2 and separated == compact:
        gaps = character_gaps(cell_ink(image, cell["bbox"]), cell["bbox"], chars)
        tokens = [(m.start(1), m.end(1)) for m in re.finditer(r"(?:^|,)(\d{3,})(?=,|$)", compact)]
        candidates, ambiguous = [], False
        for gap in gaps:
            i = gap["index"]
            token = next(((a, b) for a, b in tokens if a <= i < b - 1), None)
            if not token:
                continue
            a, b = token
            if compact[a:i+1].startswith("0") or (compact[i+1:b].startswith("0") and b-i-1 > 1):
                continue
            others = [g for g in gaps if g["index"] != i]
            if len(others) < 3:
                continue
            typical_blank = median(g["blank_run"] for g in others)
            typical_distance = median(g["distance"] for g in others)
            if (gap["blank_run"] >= max(10, 2.5 * typical_blank)
                    and gap["distance"] >= 1.35 * typical_distance):
                candidates.append({**gap, "typical_blank": typical_blank, "typical_distance": typical_distance})
            elif (gap["blank_run"] >= max(8, 1.8 * typical_blank)
                  and gap["distance"] >= 1.15 * typical_distance):
                ambiguous = True
        if len(candidates) == 1 and not ambiguous:
            inserted = candidates
            i = candidates[0]["index"] + 1
            separated = compact[:i] + "," + compact[i:]
        elif candidates or ambiguous:
            return None
    if separated == before:
        return None
    return separated, {"raw": raw, "groups": separated.split(","), "inserted_separator": separated != compact,
                       "spacing": inserted}


def _boundary_proposal(cell, right, raw, next_value, kind):
    match = re.fullmatch(r"(\d{1,3}(?:[.,]\d+)?)(\s+)(\d{1,3})", raw)
    if not match or match[3] != next_value or not right or not _number(match[1], kind):
        return None
    chars, next_chars = _characters(cell, raw.replace(match[2], "")), _characters(right, next_value)
    if not chars or not next_chars:
        return None
    n = len(match[1])
    edge = float(cell["bbox"][2])
    width = edge - float(cell["bbox"][0])
    if (all(float(c["x1"]) >= edge - max(4, .05 * width) for c in chars[n:]) and
            all(float(c["x2"]) < edge - max(6, .07 * width) for c in chars[:n]) and
            min(float(c["x1"]) for c in next_chars) > edge + max(2, .018 * width)):
        return match[1], {"next_value": next_value, "edge": edge, "tail": chars[n:], "next": next_chars}
    return None


def _single_mark(ink, bbox):
    if ink is None:
        return None
    height, width = ink.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if count < 2:
        return None
    components = sorted((tuple(map(int, s)) for s in stats[1:]), key=lambda s: -s[4])
    x, y, w, h, area = components[0]
    if (sum(s[4] for s in components[1:]) > max(5, .06 * area) or not .28 <= h / height <= .88
            or not .10 <= w / width <= .75 or not .12 <= (x + w / 2) / width <= .88):
        return None
    return ink[y:y + h, x:x + w], [x, y, w, h]


def _number(value, kind):
    if kind == "int":
        return bool(re.fullmatch(r"\d+", value))
    return bool(re.fullmatch(r"\d+(?:[.,]\d+)?", value))


def _direct_text_profile(cells, rows, col):
    values = []
    for _, row in rows.iterrows():
        cell = cells.get((int(row["_row"]), col), {})
        if cell.get("filled_by") or cell.get("unresolved_arrow") or not cell.get("bbox"):
            continue
        value = string_value(cell.get("text")).strip()
        if value:
            values.append(value)
    textual = {v.casefold() for v in values if _textual_reading(v)}
    count = sum(_textual_reading(v) for v in values)
    return {"text_rows": count, "nonempty_rows": len(values), "distinct_text": len(textual)}


def _textual_reading(value):
    if not re.fullmatch(r"[A-Za-z][A-Za-z .()'’-]*", value):
        return False
    words = re.findall(r"[A-Za-z]+", value)
    return sum(map(len, words)) >= 6 and (len(words) >= 2 or len(words[0]) >= 6)


def _preserve_direct_text(field, cell, row, before, profile, context):
    role = (context.get("field_roles") or {}).get(field)
    typed = bool(_IDENTIFIER.search(field) or _measurement_kind(field, context) or role == "date")
    raw = string_value(cell.get("text")).strip()
    if (not typed or before or cell.get("filled_by") or cell.get("unresolved_arrow")
            or float(cell.get("conf") or 0) < .95 or not _textual_reading(raw)
            or string_value(row.get(field)).strip() != raw):
        return None
    if (profile["distinct_text"] < 4 or profile["text_rows"] < .75 * profile["nonempty_rows"]):
        return None
    return raw, {"raw": raw, "confidence": float(cell["conf"]), "column_evidence": profile}


def _proposal(kind, cell, image, before):
    if (not kind or not cell.get("bbox") or cell.get("filled_by")
            or cell.get("unresolved_arrow") or cell.get("filled_from_row") is not None):
        return None
    raw = string_value(cell.get("text")).strip()
    if before not in (raw, "", "-") or raw.startswith("^"):
        return None
    ink = cell_ink(image, cell["bbox"])
    if ink is None:
        return None
    if before in {"0", "O", "o", ""} and raw in {"0", "O", "o", "-", "–", "—", "−"}:
        dash = horizontal_mark(ink)
        if dash and before:
            return "", "visible_horizontal_dash", dash
    if not raw or raw in _DASHES:
        mark = _single_mark(ink, cell["bbox"])
        if mark:
            glyph, box = mark
            evidence = oval_evidence(glyph)
            if evidence:
                return "0", "visible_slashed_zero", {"box": box, **evidence}
        return None
    if not re.fullmatch(r"[0-9OoDd.,]+", raw):
        return None
    chars = [c for c in cell.get("row_characters", []) if not c["char"].isspace()]
    if "".join(c["char"] for c in chars) != raw:
        return None
    if raw == before == "8" and len(chars) == 1 and _zero_alternative(chars[0]):
        found = adaptive_slash(image, cell["bbox"], _alternative(chars[0], "0", .40))
        if found:
            return "0", "slashed_zero_in_measurement", {"adaptive": found, "top5": chars[0].get("top5", [])}
    glyphs = glyphs_by_x(ink, chars, cell["bbox"])
    if not glyphs:
        return None
    result, evidence = list(raw), []
    for i, (glyph, char, box) in enumerate(glyphs):
        if char["char"] not in "689OoDd":
            continue
        if char["char"] in "689" and not _zero_alternative(char):
            continue
        found = oval_evidence(glyph)
        if found:
            result[i] = "0"
            evidence.append({"index": i, "raw": char["char"], "box": box, **found})
    value = "".join(result)
    if evidence and value != before and _number(value, kind):
        return value, "slashed_zero_in_measurement", {"glyphs": evidence}
    return None


def _links(row):
    raw = string_value(row.get("_filled_from"))
    return json.loads(raw) if raw else {}


def _carry_links(before, output, trace):
    indices = {(str(row["_page"]), str(row["_table"]), str(row["_row"])): i
               for i, row in before.iterrows()}
    if len(indices) != len(before):
        raise ValueError("Duplicate row identity")
    visiting, done = set(), set()

    def update(key, field):
        cell = (*key, field)
        if cell in done:
            return
        if cell in visiting:
            raise ValueError(f"Cyclic link {cell}")
        visiting.add(cell)
        index = indices[key]
        source = _links(before.loc[index]).get(field)
        source_key = (*key[:2], str(source))
        if source is not None and source_key in indices and field in output:
            update(source_key, field)
            source_index = indices[source_key]
            old_source = string_value(before.at[source_index, field])
            new_source = string_value(output.at[source_index, field])
            old_value = string_value(before.at[index, field])
            if old_source != new_source and old_value == old_source and output.at[index, field] == old_value:
                output.at[index, field] = new_source
                trace.append({"page": key[0], "table": key[1], "row": int(key[2]), "column": field,
                              "before": old_value, "after": new_source, "rule": "updated_link_source",
                              "source_row": int(source_key[2])})
        visiting.remove(cell)
        done.add(cell)

    for key, index in indices.items():
        for field in _links(before.loc[index]):
            update(key, field)


def apply_transfer_rules(records, baseline, grids, context):
    output, trace = baseline.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        if len(cells) != len(grid["cells"]):
            continue
        rows = records[(records["_page"] == key[0]) & (records["_table"] == key[1])]
        if rows["_row"].duplicated().any():
            continue
        kinds = {field: _measurement_kind(field, context) for field in names}
        vocabularies = {field: _code_vocabulary(field, context) for field in names}
        trusted = {field: _trusted_codes(field, context) for field in names}
        text_profiles = {col: _direct_text_profile(cells, rows, col) for col in range(len(names))}
        support = {field: {} for field in names}
        for _, row in rows.iterrows():
            for col, field in enumerate(names):
                cell = cells.get((int(row["_row"]), col), {})
                value = string_value(cell.get("text")).upper()
                if value in vocabularies[field] and not cell.get("filled_by"):
                    support[field][value] = support[field].get(value, 0) + 1
        for index, row in rows.iterrows():
            links = _links(row) | _links(output.loc[index])
            for col, field in enumerate(names):
                if field not in output or field in links:
                    continue
                cell = cells.get((int(row["_row"]), col), {})
                if not cell or not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow"):
                    continue
                before = string_value(output.at[index, field])
                raw = string_value(cell.get("text")).strip()
                proposed = None
                if cell_ink(image, cell["bbox"]) is not None:
                    found = _preserve_direct_text(field, cell, row, before, text_profiles[col], context)
                    if found:
                        proposed = found[0], "preserved_direct_text_in_mistyped_field", found[1]
                if kinds[field]:
                    if not proposed:
                        found = _list_proposal(field, cell, raw, before, image)
                        if found and cell_ink(image, cell["bbox"]) is not None:
                            proposed = found[0], "size_or_count_list", found[1]
                    if not proposed:
                        proposed = _proposal(kinds[field], cell, image, before)
                    if not proposed and before in ("", raw) and cell_ink(image, cell["bbox"]) is not None:
                        found = _typed_number(cell, raw, kinds[field])
                        if found:
                            proposed = found[0], "numeric_character_in_field", found[1]
                    if not proposed and col + 1 < len(names) and kinds.get(names[col + 1]) and before in ("", raw):
                        right = cells.get((int(row["_row"]), col + 1), {})
                        next_value = string_value(output.at[index, names[col + 1]]) if names[col + 1] in output else ""
                        if not right.get("filled_by") and right.get("text") == next_value:
                            found = _boundary_proposal(cell, right, raw, next_value, kinds[field])
                            if found:
                                proposed = found[0], "adjacent_numeric_column", found[1]
                if not proposed and before in ("", raw) and cell_ink(image, cell["bbox"]) is not None:
                    if field == "DATE" or (context.get("field_roles") or {}).get(field) == "date":
                        found = _date_proposal(cell, raw)
                        if found:
                            proposed = found[0], "date_character_in_field", found[1]
                    elif vocabularies[field]:
                        found = _code_proposal(cell, raw, vocabularies[field], support[field], trusted[field])
                        if found:
                            proposed = found[0], "repeated_code_with_character_support", found[1]
                if proposed and proposed[0] != before:
                    value, rule, evidence = proposed
                    output.at[index, field] = value
                    trace.append({"page": key[0], "table": key[1], "row": int(row["_row"]), "column": field,
                                  "physical_col": col, "before": before, "after": value, "rule": rule,
                                  "evidence": evidence})
    _carry_links(baseline, output, trace)
    return output, trace

