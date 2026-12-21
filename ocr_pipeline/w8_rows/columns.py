import re

import cv2

import numpy as np

from ..common import norm_label

from ..w8_hard.combined_transect_side import _normalize_value

from ..w8_hard.engine import string_value

def _column_names(grid):
    headers = {c["col"]: c.get("text", "") for c in grid["cells"] if c["row"] == grid["header_row"]}
    names, seen = [], {}
    for col in range(grid["n_cols"]):
        name = norm_label(headers.get(col, "")) or f"COL_{col}"
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return headers, names


def _combined_header(header):
    compact = re.sub(r"[^A-Z0-9]", "", str(header).upper())
    before, separator, after = compact.partition("SIDE")
    return bool(separator and before.startswith(("TRANSECT", "TRAT", "TRAC", "RACT", "RAC"))
                and ("NS" in after[:8] or "SN" in after[:8]))


def _mixed_value(raw, cell, image):
    compact = re.sub(r"\s+", "", raw.upper())
    match = re.fullmatch(r"([0-9O]{1,2})([NS])", compact)
    if not match or match[1].count("O") != 1 or not any(c.isdigit() for c in match[1]):
        return None
    chars = [c for c in cell.get("row_characters", []) if not c["char"].isspace()]
    if "".join(c["char"] for c in chars).upper() != compact:
        return None
    glyph = chars[match[1].index("O")]
    if float(glyph.get("confidence", 0)) < .5:
        return None
    x1, y1, x2, y2 = cell["bbox"]
    left, right = max(0, int(glyph["x1"])), min(image.shape[1], int(np.ceil(glyph["x2"])))
    top, bottom = max(0, int(y1) + 3), min(image.shape[0], int(y2) - 3)
    left, right = max(left, int(x1)), min(right, int(x2))
    if right <= left or bottom <= top:
        return None
    crop = image[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = int(np.count_nonzero(gray < 200))
    if ink < 3:
        return None
    value = match[1].replace("O", "0") + match[2]
    if not _normalize_value(value):
        return None
    return value, {"glyph": glyph, "ink_pixels": ink}


def apply_row_column_rules(records, candidate, grids, context):
    output, trace = candidate.copy(), []
    survey = str(context.get("survey_family") or context.get("survey") or "").upper().replace("SBS_", "")
    if survey != "FROND_DENSITY":
        return output, trace
    layouts = {}
    for key, payload in grids.items():
        grid = payload["grid"]
        headers, names = _column_names(grid)
        fields = {names[col]: col for col, header in headers.items() if _combined_header(header)}
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        layouts[key] = fields, cells, payload["table_image"]
    for index, row in records.iterrows():
        key = str(row["_page"]), str(row["_table"])
        if key not in layouts:
            continue
        fields, cells, image = layouts[key]
        for field, col in fields.items():
            if field not in output.columns:
                continue
            cell = cells.get((int(row["_row"]), col), {})
            if cell.get("filled_by") or not cell.get("bbox"):
                continue
            raw = string_value(row.get(field))
            found = _mixed_value(raw, cell, image)
            if not found:
                continue
            value, evidence = found
            before = string_value(output.at[index, field])
            if before not in (raw, "", value):
                continue
            if before != value:
                output.at[index, field] = value
                trace.append({"page": key[0], "table": key[1], "row": int(row["_row"]), "column": field,
                              "physical_col": col, "raw": raw, "before": before, "after": value,
                              "rule": "combined_transect_side_numeric_zero", "evidence": evidence})
    return output, trace

