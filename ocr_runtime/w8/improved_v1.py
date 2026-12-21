import json

import re

from collections import Counter

from functools import lru_cache

import cv2

import numpy as np

from ocr_pipeline.common import norm_label

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_hard.current_survey_policies import master_codes, one_edit

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.field_fixes_v15 import _header_domain, _side_value

from ocr_pipeline.w8_rows.mark_candidate_v14.marks import line_evidence, upright_one_evidence

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import adaptive_slash, cell_ink

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links, _measurement_kind

from ocr_pipeline.w8_rows.transfer_candidate_v13.tilted_arrows import _bridge, _tilted_segment

from ocr_pipeline.w8_rows.transfer_candidate_v13.visual_arrows import _path, _source_value

_CONFUSIONS = (frozenset("0OoQ"), frozenset("1IilL|"), frozenset("2Zz"), frozenset("5Ss"),
               frozenset("6Gg"), frozenset("8B"), frozenset("9gq"))


_STRUCTURAL = {"PLOT", "TRANSECT", "SITE", "SIDE", "SECTION", "DATE", "QUAD", "STATION"}


@lru_cache(maxsize=1)
def species_catalog():
    master, _, _ = master_codes()
    return master


def column_meaning(grid):
    _, names = _column_names(grid)
    cells = {(c["row"], c["col"]): c for c in grid["cells"]}
    result = {}
    for col, field in enumerate(names):
        tiers = [norm_label(cells.get((r, col), {}).get("text") or "") for r in range(grid["header_row"] + 1)]
        tiers = [t for t in tiers if t]
        tokens = {token for tier in tiers for token in tier.split("_")}
        joined = "_".join(tiers)
        if ("SPECIES" in tokens or "SP" in tokens) and ("CODE" in tokens or "SPECIES" in tiers):
            meaning = "species_code"
        elif field in {"SP_CODE", "SPECIES_CODE", "SPECIES"}:
            meaning = "species_code"
        elif _header_domain(joined) == "io" or _header_domain(field) == "io":
            meaning = "side_io"
        elif "SIDE" in tokens and ({"INSHORE", "OFFSHORE"} <= tokens):
            meaning = "side_io"
        elif any(t in _STRUCTURAL for t in tiers) and len(tokens - _STRUCTURAL - {"NO", "NUMBER", "OR", "AND"}) == 0:
            meaning = next(t for t in tiers if t in _STRUCTURAL)
        elif re.fullmatch(r"SECTION_\d+_\d+_\d+_\d+", field):
            meaning = "SECTION"
        elif _measurement_kind(field, {}) or ("SIZE" in tokens and "COUNT" in tokens) or "COUNT" in tokens or "DEPTH" in tokens:
            meaning = "size_count" if {"SIZE", "COUNT"} <= tokens else "number"
        else:
            meaning = None
        result[col] = {"field": field, "meaning": meaning, "header_tiers": tiers, "header": joined}
    return result


def _parts(image, bbox, threshold):
    if image is None or not bbox:
        return None
    x1, y1, x2, y2 = map(lambda v: int(round(float(v))), bbox)
    if min(x1, y1) < 0 or x2 > image.shape[1] or y2 > image.shape[0] or x2-x1 < 16 or y2-y1 < 16:
        return None
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray < threshold).astype(np.uint8)
    h, w = ink.shape
    margin = max(3, round(min(h, w) * .07))
    ink[:margin] = ink[-margin:] = 0
    ink[:, :margin] = ink[:, -margin:] = 0
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.82*w))), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(12, round(.94*h)), 1), np.uint8))
    ink = cv2.subtract(ink, cv2.max(horizontal, vertical))
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    parts = [tuple(map(int, stats[i])) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 2]
    return h, w, sorted(parts, key=lambda p: (p[0], p[1]))


def _comma_evidence(image, bbox, text):
    match = re.fullmatch(r"(\d{1,3})([.,])(\d{1,3})", text)
    if not match:
        return None
    votes = []
    for threshold in (160, 185, 210, 225):
        shape = _parts(image, bbox, threshold)
        if not shape:
            continue
        h, _, parts = shape
        tall = [p for p in parts if p[3] >= .29*h and p[4] >= 8]
        if len(tall) != len(match[1]) + len(match[3]):
            continue
        left, right = tall[len(match[1])-1], tall[len(match[1])]
        baseline = float(np.median([p[1]+p[3] for p in tall]))
        height = float(np.median([p[3] for p in tall]))
        marks = [p for p in parts if p not in tall and p[0] >= left[0]+left[2]-2 and p[0]+p[2] <= right[0]+2
                 and p[3] <= .46*height and p[2] <= .55*height and p[4] >= 3]
        if len(marks) != 1:
            continue
        mark = marks[0]
        descender = mark[1] + mark[3] - baseline
        if descender >= max(2, .12*height) and mark[3] >= .16*height:
            votes.append({"threshold": threshold, "mark": list(mark), "digit_baseline": baseline,
                          "digit_height": height, "descender": round(descender, 2)})
    return votes if len(votes) >= 2 else None


def _single_one(cell, image):
    ink = cell_ink(image, cell.get("bbox"))
    if ink is None:
        return None
    ys, xs = np.nonzero(ink)
    if not len(xs) or (int(ys.max()) - int(ys.min()) + 1) > .85*ink.shape[0]:
        return None
    center = float(cell["bbox"][0]) + float(np.median(xs))
    return upright_one_evidence(image, cell["bbox"], {"x": center})


def _code_change(cell, before, image, support):
    raw = string_value(cell.get("text")).strip()
    catalog = species_catalog()
    if before and before.casefold() in catalog:
        canonical = catalog[before.casefold()]
        return (canonical, "species_code_case", {"catalog": canonical}) if canonical != before else None
    if cell_ink(image, cell.get("bbox")) is None:
        return None
    if not before and raw.casefold() in catalog and float(cell.get("conf") or 0) >= .40:
        return catalog[raw.casefold()], "species_code_restored", {"raw": raw, "confidence": float(cell["conf"])}
    reread = (cell.get("reading_evidence") or {}).get("reread") or {}
    alternative = string_value(reread.get("candidate")).strip()
    confidence = float(reread.get("candidate_conf") or 0)
    if (reread.get("requested") and not reread.get("accepted") and confidence >= .55 and
            alternative.casefold() in catalog and (not before or len(before) == len(alternative) and
            sum(a != b for a, b in zip(before.casefold(), alternative.casefold())) <= 1)):
        return catalog[alternative.casefold()], "species_code_rejected_reread", {
            "selected": raw, "alternative": alternative, "confidence": confidence, "uses_rejected_reread": True}
    if not re.fullmatch(r"[A-Za-z0-9]{3,8}", before) or raw != before:
        return None
    normalized = before.upper().translate(str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B"}))
    supported = [canonical for key, canonical in catalog.items()
                 if support[key] >= 2 and (one_edit(before.upper(), canonical.upper()) or
                                           normalized != before.upper() and one_edit(normalized, canonical.upper()))]
    if len(supported) == 1:
        value = supported[0]
        return value, "species_code_repeated_in_column", {"catalog": value, "matching_rows": support[value.casefold()]}
    possible = []
    for key, canonical in catalog.items():
        if len(key) != len(before):
            continue
        changes = [(a, b) for a, b in zip(before, canonical) if a.casefold() != b.casefold()]
        if len(changes) != 1:
            continue
        a, b = changes[0]
        if not any(a in group and b in group for group in _CONFUSIONS):
            continue
        possible.append(canonical)
    if len(possible) != 1:
        return None
    value = possible[0]
    if not support[value.casefold()]:
        return None
    return value, "species_code_supported_by_column", {"catalog": value, "matching_rows": support[value.casefold()]}


def _number_change(cell, before, meaning, image):
    raw = string_value(cell.get("text")).strip()
    if not raw or before not in (raw, "") or cell_ink(image, cell.get("bbox")) is None:
        return None
    confidence = float(cell.get("conf") or 0)
    if not before and confidence >= .65:
        item = r"\d+(?:\.\d+)?(?:\(\d+(?:\.\d+)?\))?"
        pattern = rf"{item}(?:,{item})*" if meaning == "size_count" else r"\d+(?:\.\d+)?"
        if re.fullmatch(pattern, raw):
            return raw, "typed_numeric_reading_restored", {"raw": raw, "confidence": confidence}
    if raw in {"0", "O", "o"}:
        line = line_evidence(image, cell["bbox"])
        if line:
            return "", "horizontal_mark_in_number", line
    if raw in {"I", "l", "|", "T", "11"} and confidence >= .75:
        shape = _single_one(cell, image)
        parts = _parts(image, cell["bbox"], 185)
        tall = [p for p in parts[2] if p[3] >= .29*parts[0] and p[4] >= 8] if parts else []
        if shape and len(tall) == 1:
            return "1", "upright_one_in_number", shape
    if raw in {"O", "o"}:
        slash = adaptive_slash(image, cell["bbox"], True)
        if slash:
            return "0", "slashed_zero_in_number", slash
    if meaning == "size_count" and re.fullmatch(r"\d{1,3}\.\d{1,3}", raw) and before == raw:
        comma = _comma_evidence(image, cell["bbox"], raw)
        if comma:
            return raw.replace(".", ","), "comma_in_size_or_count", {"marks": comma}
    return None


def _count_change(cell, before, field, image):
    if not re.search(r"(?:^|_)COUNT(?:_\d+)?$", field) or "SIZE" in field:
        return None
    raw = string_value(cell.get("text")).strip()
    match = re.fullmatch(r"\((\d{1,3})\)", raw)
    confidence = float(cell.get("conf") or 0)
    if not match or before not in ("", raw) or confidence < .65 or cell_ink(image, cell.get("bbox")) is None:
        return None
    return match[1], "parenthesized_count", {"raw": raw, "confidence": confidence, "field": field}


def _range_change(cell, before, field, image):
    match = re.fullmatch(r"SECTION_(\d+)_(\d+)_(\d+)_(\d+)", field)
    if not match or not cell.get("bbox"):
        return None
    allowed = {f"{match[1]}-{match[2]}", f"{match[3]}-{match[4]}"}
    raw = string_value(cell.get("text")).strip()
    if before not in ("", raw) or float(cell.get("conf") or 0) < .60 or cell_ink(image, cell["bbox"]) is None:
        return None
    if raw in allowed and not before:
        return raw, "printed_section_range_restored", {"allowed": sorted(allowed)}
    if raw in allowed or not re.fullmatch(r"[68Oo]\d?-\d{1,3}", raw):
        return None
    corrected = "0" + raw[1:]
    if corrected in allowed and len([v for v in allowed if v[1:] == raw[1:]]) == 1:
        return corrected, "printed_section_range_zero", {"allowed": sorted(allowed), "raw": raw}
    return None


def _continuous_path(source, col, rows, cells, image):
    path, bridges = [], []
    for row in range(source + 1, max(rows, default=source) + 1):
        cell = cells.get((row, col), {})
        if row not in rows or not cell.get("bbox") or cell.get("split"):
            break
        segment = _tilted_segment(image, cell["bbox"])
        if not segment or not path and segment["top"] > .60:
            break
        if path:
            previous = cells[(row - 1, col)]
            bridge = _bridge(image, path[-1], segment, previous["bbox"], cell["bbox"])
            if not bridge:
                break
            bridges.append(bridge)
        path.append({"row": row, **segment})
        if segment["kind"] == "head":
            return (path, bridges) if len(path) >= 2 or segment["top"] <= .25 else ([], [])
    return (path, bridges) if len(path) >= 3 and all(s["kind"] == "shaft" for s in path) else ([], [])


def apply_improved(records, current, grids, context):
    output, trace = current.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        meanings = column_meaning(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        for col, info in meanings.items():
            field, meaning = info["field"], info["meaning"]
            if field not in output or not meaning:
                continue
            support = Counter(string_value(cells.get((r, col), {}).get("text")).strip().casefold() for r in rows)
            for row, index in rows.items():
                cell = cells.get((row, col), {})
                if not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow") or field in _links(output.loc[index]):
                    continue
                before = string_value(output.at[index, field]).strip()
                found = None
                if meaning == "species_code":
                    found = _code_change(cell, before, image, support)
                elif meaning == "side_io":
                    value = _side_value(cell, before, image)
                    if value is not None:
                        found = value, "two_tier_side_inshore_offshore", {"header_tiers": info["header_tiers"]}
                elif meaning in {"number", "size_count"}:
                    found = _count_change(cell, before, field, image) or _number_change(cell, before, meaning, image)
                elif meaning == "SECTION":
                    found = _range_change(cell, before, field, image)
                if found and found[0] != before:
                    value, rule, evidence = found
                    output.at[index, field] = value
                    trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                  "physical_col": col, "before": before, "after": value, "rule": rule,
                                  "header_tiers": info["header_tiers"], "evidence": evidence})
            structural = "SIDE" if meaning == "side_io" else meaning
            if structural not in _STRUCTURAL:
                continue
            for source, index in sorted(rows.items()):
                cell = cells.get((source, col), {})
                value = string_value(output.at[index, field])
                if (field in _links(output.loc[index]) or cell.get("filled_by") or cell.get("unresolved_arrow") or
                        not _source_value(structural, value, context) or not string_value(cell.get("text")).strip() or
                        float(cell.get("conf") or 0) < .70 or cell_ink(image, cell.get("bbox")) is None):
                    continue
                path = _path(source, structural, col, rows, cells, image, context)
                bridges = []
                if not path:
                    path, bridges = _continuous_path(source, col, rows, cells, image)
                for segment in path:
                    row = segment["row"]
                    target = rows[row]
                    links = _links(output.loc[target])
                    before = string_value(output.at[target, field])
                    if field in links and str(links[field]) != str(source):
                        break
                    if before == value and str(links.get(field)) == str(source):
                        continue
                    links[field] = source
                    output.at[target, field] = value
                    output.at[target, "_filled_from"] = json.dumps(links, ensure_ascii=False, sort_keys=True)
                    if "_filled" in output:
                        output.at[target, "_filled"] = ",".join(k for k in output if k in links)
                    trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                  "physical_col": col, "before": before, "after": value, "source_row": source,
                                  "rule": "two_tier_structural_repeat", "evidence": {
                                      "header_tiers": info["header_tiers"], "path": path, "bridges": bridges}})
    _carry_links(current, output, trace)
    return output, trace

