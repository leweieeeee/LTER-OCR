import json

import re

import cv2

import numpy as np

from .columns import _column_names

from ..w8_hard.engine import string_value

def _weight_components(image, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    if min(x1, y1) < 0 or x2 > image.shape[1] or y2 > image.shape[0] or x2 - x1 < 30 or y2 - y1 < 20:
        return []
    crop = image[y1 + 4:y2 - 4, x1 + 4:x2 - 4]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mask = (gray < 170).astype(np.uint8)
    height, width = mask.shape
    lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, max(20, width // 2)), np.uint8))
    mask &= ~lines
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    pieces = []
    for x, y, w, h, area in stats[1:]:
        if area < 8 or (y <= 1 and h < .45 * height) or (x <= 1 and h > .8 * height):
            continue
        pieces.append((int(x) + 4, int(y) + 4, int(w), int(h), int(area)))
    groups = []
    for x, y, w, h, area in sorted(pieces):
        if groups and x <= groups[-1][0] + groups[-1][2] + 2:
            a, b, c, d, n = groups[-1]
            groups[-1] = (a, min(b, y), max(a + c, x + w) - a, max(b + d, y + h) - min(b, y), n + area)
        else:
            groups.append((x, y, w, h, area))
    return groups


def _suffix_evidence(cell, image, raw):
    chars = [c for c in cell.get("row_characters", []) if not c["char"].isspace()]
    if not chars or "".join(c["char"] for c in chars) != raw:
        return None
    bbox = cell["bbox"]
    x1, y1, x2, y2 = map(int, bbox)
    groups = _weight_components(image, bbox)
    height, width = y2 - y1, x2 - x1
    if len(groups) < 2:
        return None
    tail = groups[-1]
    x, y, w, h, area = tail
    if (h < .28 * height or h > .75 * height or area < 25 or x + w >= width - 4
            or abs(x1 + x + w / 2 - float(chars[-1]["x"])) > .15 * width):
        return None
    digits = [g for g in groups[:-1] if g[3] >= .27 * height and g[4] >= 25]
    if not digits:
        return None
    top = float(np.median([g[1] for g in digits]))
    bottom = float(np.median([g[1] + g[3] for g in digits]))
    digit_height = float(np.median([g[3] for g in digits]))
    short_and_low = y - top >= .13 * height and h <= .85 * digit_height and y + h >= bottom - 1
    low_with_descender = (y - top >= .07 * height and y + h - bottom >= .07 * height
                          and h <= .95 * digit_height)
    if not (short_and_low or low_with_descender):
        return None
    return {"tail_box": list(tail), "digit_top_median": top, "digit_bottom_median": bottom,
            "digit_height_median": digit_height, "short_and_low": bool(short_and_low),
            "low_with_descender": bool(low_with_descender),
            "cell_height": height, "last_character": chars[-1]["char"]}


def _has_link(row, field):
    value = row.get("_filled_from", "")
    if not isinstance(value, str) or not value:
        return False
    try:
        return field in json.loads(value)
    except (TypeError, ValueError):
        return True


def apply_weight_rules(records, candidate, grids, context):
    output, trace = candidate.copy(), []
    survey = str(context.get("survey_family") or context.get("survey") or "").upper().replace("SBS_", "")
    if survey != "DETRITUS":
        return output, trace
    layouts = {}
    for key, payload in grids.items():
        grid = payload["grid"]
        _, names = _column_names(grid)
        fields = {name: col for col, name in enumerate(names) if name == "WET_WT"}
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        layouts[key] = fields, cells, payload["table_image"]
    proposals = {}
    for index, row in records.iterrows():
        key = str(row["_page"]), str(row["_table"])
        if key not in layouts:
            continue
        fields, cells, image = layouts[key]
        for field, col in fields.items():
            if field not in output.columns or _has_link(row, field) or _has_link(output.loc[index], field):
                continue
            cell = cells.get((int(row["_row"]), col), {})
            if cell.get("filled_by") or not cell.get("bbox"):
                continue
            raw = string_value(row.get(field))
            before = string_value(output.at[index, field])
            if before != raw or cell.get("text") != raw or not re.fullmatch(r"\d+\.\d{2}[0-9gG]", raw):
                continue
            evidence = _suffix_evidence(cell, image, raw)
            if evidence:
                proposals.setdefault((key, col), []).append((index, row, field, col, raw, evidence))
    for (key, _), entries in proposals.items():
        signature = [entry for entry in entries if entry[4][-1] in "9gG"]
        if len(signature) < 3:
            continue
        typical_width = float(np.median([entry[5]["tail_box"][2] for entry in signature]))
        typical_height = float(np.median([entry[5]["tail_box"][3] for entry in signature]))
        typical_area = float(np.median([entry[5]["tail_box"][4] for entry in signature]))
        for index, row, field, col, raw, evidence in entries:
            if raw[-1] not in "9gG":
                _, _, width, height, area = evidence["tail_box"]
                if not (.65 <= width / typical_width <= 1.55 and .65 <= height / typical_height <= 1.55
                        and .5 <= area / typical_area <= 2):
                    continue
            value = raw[:-1]
            output.at[index, field] = value
            trace.append({"page": key[0], "table": key[1], "row": int(row["_row"]), "column": field,
                          "physical_col": col, "raw": raw, "before": raw, "after": value,
                          "rule": "detritus_weight_written_gram_suffix",
                          "evidence": {**evidence, "supported_rows": len(signature)}})
    return output, trace

