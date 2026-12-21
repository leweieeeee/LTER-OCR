import json

import re

from functools import lru_cache

import cv2

import numpy as np

from ..w8_hard.current_survey_policies import master_codes

from ..w8_hard.engine import string_value

from .columns import _column_names

@lru_cache(maxsize=1)
def _vocabularies():
    return master_codes()[1]


def _parts(image, cell, min_area=5):
    if not cell or cell.get("filled_by") or cell.get("unresolved_arrow") or not cell.get("bbox"):
        return None
    x1, y1, x2, y2 = map(int, cell["bbox"])
    if x1 < 0 or y1 < 0 or x2 > image.shape[1] or y2 > image.shape[0] or x2-x1 < 12 or y2-y1 < 12:
        return None
    crop = image[y1+4:y2-4, x1+4:x2-4]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray < 170).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    components = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if area >= min_area:
            components.append((x, y, w, h, area))
    return ink, sorted(components)


def _has_ink(parts):
    return bool(parts and sum(c[4] for c in parts[1]) >= 8)


def _section(raw, field, cell, rows, image):
    endpoints = re.fullmatch(r"SECTION_(\d+)_(\d+)_(\d+)_(\d+)", field)
    if not endpoints:
        return None
    allowed = {f"{endpoints[1]}-{endpoints[2]}", f"{endpoints[3]}-{endpoints[4]}"}
    if raw in allowed or any(raw == "-".join(reversed(v.split("-"))) for v in allowed):
        return None
    if not re.fullmatch(r"[6O]-\d+", raw):
        return None
    proposed = raw.replace("6", "0", 1) if raw[0] == "6" else "0" + raw[1:]
    chars = [c for c in cell.get("row_characters", []) if not c["char"].isspace()]
    refs = [int(row["_row"]) for _, row in rows.iterrows() if string_value(row.get(field)) == proposed]
    if (proposed not in allowed or not refs or not chars or chars[0]["char"] != raw[0]
            or (raw[0] == "6" and chars[0]["confidence"] >= .6)
            or cell.get("text") != raw or not _has_ink(_parts(image, cell))):
        return None
    return proposed, {"allowed_ranges": sorted(allowed), "reference_rows": refs, "first_character": chars[0]}


def _t_shape(parts):
    if not parts or len(parts[1]) != 1:
        return False
    ink, ((x, y, w, h, area),) = parts
    if h < 12 or w < 10 or not .7 <= w/h <= 2.2:
        return False
    glyph = ink[y:y+h, x:x+w]
    top = np.nonzero(glyph[:max(1, int(h*.45))])
    bottom = np.nonzero(glyph[max(1, int(h*.50)):])
    if not len(top[1]) or not len(bottom[1]):
        return False
    top_span = int(top[1].max()-top[1].min()+1)
    bottom_span = int(bottom[1].max()-bottom[1].min()+1)
    center = float(np.median(bottom[1])) / w
    return top_span >= .75*w and bottom_span <= .35*w and .23 <= center <= .77


def _vertical(parts):
    if not parts or len(parts[1]) != 1:
        return False
    ink, ((x, y, w, h, area),) = parts
    return h >= 12 and w <= .30*h and area >= .35*w*h


def _near_boundary_size(raw, count, cell, count_cell):
    m = re.fullmatch(r"(\d{1,3})\s+(\d{1,3})", raw)
    if not m or m[2] != count or not count_cell or not count:
        return None
    chars = [c for c in cell.get("row_characters", []) if not c["char"].isspace()]
    count_chars = [c for c in count_cell.get("row_characters", []) if not c["char"].isspace()]
    if ("".join(c["char"] for c in chars) != m[1]+m[2] or not count_chars
            or "".join(c["char"] for c in count_chars) != count):
        return None
    edge = cell["bbox"][2]
    width = edge-cell["bbox"][0]
    tail = chars[len(m[1]):]
    if (all(c["x1"] >= edge-max(4, .05*width) and c["x2"] >= edge-max(2, .015*width) for c in tail)
            and all(c["x2"] < edge-max(6, .07*width) for c in chars[:len(m[1])])
            and min(c["x1"] for c in count_chars) > edge+max(2, .018*width)):
        return m[1]
    return None


def _quad_list(raw):
    if "," not in raw or "." not in raw or re.search(r"[^\d,.\s]", raw):
        return None
    values = [s.strip() for s in re.split(r"[,.]", raw)]
    if len(values) < 3 or any(v not in {"0", "8", "16", "24", "32", "40"} for v in values):
        return None
    return ",".join(values)


def _code_candidate(raw, vocabulary, same_table, survey):
    if raw in vocabulary:
        return None
    if survey == "CRYPTIC FISH" and re.fullmatch(r"[0-9][A-Z]{3}", raw):
        choices = [v for v in vocabulary if len(v) == len(raw) and v[1:] == raw[1:]]
    elif survey == "DETRITUS" and re.fullmatch(r"[A-Z]{3,5}", raw):
        choices = [v for v in vocabulary if len(v) == len(raw)+1
                   and any(v[:i]+v[i+1:] == raw for i in range(len(v)))]
    else:
        return None
    if len(choices) == 1 and same_table.get(choices[0], 0) >= (1 if survey == "CRYPTIC FISH" else 2):
        return choices[0]
    return None


def apply_field_rules(records, candidate, grids, context):
    output, trace = candidate.copy(), []
    survey = str(context.get("survey_family") or context.get("survey") or "").upper().replace("SBS_", "").replace("_", " ")
    if survey not in {"CRYPTIC FISH", "DETRITUS", "FROND DENSITY", "FROND LOSS"}:
        return output, trace
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        headers, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        rows = records[(records["_page"] == key[0]) & (records["_table"] == key[1])]
        candidates = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or rows["_row"].duplicated().any():
            continue
        named = {name: col for col, name in enumerate(names)}
        species_field = "SPECIES" if survey == "CRYPTIC FISH" else "SP_CODE"
        species_col = named.get(species_field)
        support = {}
        if species_col is not None and survey in {"CRYPTIC FISH", "DETRITUS"}:
            for _, row in rows.iterrows():
                raw = string_value(row.get(species_field)).upper()
                cell = cells.get((int(row["_row"]), species_col), {})
                if raw and raw == cell.get("text") and not cell.get("filled_by"):
                    support[raw] = support.get(raw, 0) + 1
        for index, row in rows.iterrows():
            r = int(row["_row"])
            links = json.loads(string_value(row.get("_filled_from")) or "{}")
            candidate_links = json.loads(string_value(candidates.at[index, "_filled_from"]) or "{}") if "_filled_from" in candidates else {}
            for field, col in named.items():
                cell = cells.get((r, col), {})
                if field not in output or field in links or field in candidate_links or cell.get("filled_by") or not cell.get("bbox"):
                    continue
                raw = string_value(row.get(field))
                before = string_value(output.at[index, field])
                if before not in ("", raw):
                    continue
                after, rule, evidence = None, None, {}
                if survey == "CRYPTIC FISH":
                    side_read = raw or string_value(cell.get("text"))
                    if field == "SIDE_1_0" and side_read == "1" and cell.get("text") == "1" and _vertical(_parts(image, cell)):
                        after, rule = "I", "cryptic_side_vertical_stroke"
                        evidence = {"cell_text": side_read}
                    elif field.startswith("SECTION"):
                        found = _section(raw, field, cell, rows, image)
                        if found:
                            after, evidence = found
                            rule = "cryptic_section_allowed_range"
                    elif field == "SIZE_CM":
                        cc = named.get("COUNT")
                        count_cell = cells.get((r, cc)) if cc is not None else None
                        count = string_value(row.get("COUNT"))
                        after = _near_boundary_size(raw, count, cell, count_cell)
                        rule = "size_excludes_count_at_boundary"
                if survey in {"CRYPTIC FISH", "DETRITUS"} and field == species_field and raw:
                    vocab = _vocabularies().get(survey, set())
                    proposal = _code_candidate(raw.upper(), vocab, support, survey)
                    if proposal and cell.get("text") == raw and _has_ink(_parts(image, cell)):
                        after, rule = proposal, "unique_survey_code_with_table_support"
                        evidence = {"support_count": support[proposal], "vocabulary": survey}
                if survey == "DETRITUS" and field == "QUAD" and cell.get("text") == raw and _has_ink(_parts(image, cell)):
                    after, rule = _quad_list(raw), "quad_list_separator"
                if survey == "FROND DENSITY" and field in {"C_P_T", "C_P_T_2"} and not raw and not before:
                    parts = _parts(image, cell)
                    if _t_shape(parts):
                        after, rule = "T", "isolated_cpt_t_shape"
                        evidence = {"components": parts[1]}
                if survey == "FROND LOSS" and field.startswith("COL_") and re.fullmatch(r"\.\d", raw):
                    if col+4 < len(names) and names[col+2] == "LOCATION":
                        parts = _parts(image, cell, min_area=2)
                        if parts and len(parts[1]) == 2:
                            small, large = sorted(parts[1], key=lambda v: v[4])
                            refs = sum(bool(re.fullmatch(r"\d+", string_value(v.get(field)))) for _, v in rows.iterrows())
                            if (refs >= 3 and small[4] <= .03*large[4] and small[0]+small[2] < large[0]
                                    and small[1] >= large[1]+.65*large[3] and cell.get("text") == raw):
                                after, rule = raw[1:], "location_integer_with_isolated_speck"
                                evidence = {"components": parts[1], "integer_rows": refs}
                if after is not None and after != before:
                    output.at[index, field] = after
                    trace.append({"page": key[0], "table": key[1], "row": r, "column": field,
                                  "physical_col": col, "raw": raw, "before": before, "after": after,
                                  "rule": rule, "evidence": evidence})
    return output, trace

