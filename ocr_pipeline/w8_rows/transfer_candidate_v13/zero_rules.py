import re

import cv2

import numpy as np

from ...w8_hard.engine import string_value

from ..columns import _column_names

from .marks import adaptive_slash, cell_ink

from .rules import _alternative, _carry_links, _characters, _links, _measurement_kind

_NUMERIC_SUFFIX = re.compile(r"(?:^|_)(?:COUNT|SIZE|DIAM)(?:_CM|_\d+)?$")


_DIAMETER = re.compile(r"(?:^|_)DIAM(?:_[A-Z0-9]+)*$")


def _eligible(field, context):
    return bool(_measurement_kind(field, context) or _NUMERIC_SUFFIX.search(field) or _DIAMETER.search(field))


def _zero_evidence(field, cell, before, image, context, paired):
    if not _eligible(field, context) or not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow"):
        return None
    if cell.get("split") or before not in ("", "8", "6", "O", "o", "D", "U"):
        return None
    raw = string_value(cell.get("text")).strip()
    if raw != "0":
        return None
    chars = _characters(cell, raw)
    if chars:
        confidence = float(chars[0].get("confidence") or 0)
        if len(chars) != 1 or confidence < (.70 if before in {"8", "6"} else .65):
            return None
    else:
        confidence = float(cell.get("conf") or 0)
        if paired or confidence < .90 or before:
            return None
    core = adaptive_slash(image, cell["bbox"])
    if before in {"8", "6"} and not core:
        return None
    shape = core or adaptive_slash(image, cell["bbox"], True)
    if not shape:
        return None
    return {"raw": raw, "character_confidence": confidence, "shape": shape,
            "characters": chars, "paired": paired}


def _eight_holes(image, bbox, char):
    ink = cell_ink(image, bbox)
    if ink is None:
        return None
    height, width = ink.shape
    center = float(char.get("x", 0)) - float(bbox[0])
    radius = max(8, round(.32 * height))
    a, b = max(0, round(center - radius)), min(width, round(center + radius))
    if b - a < 10:
        return None
    crop = ink[:, a:b]
    padded = np.pad(crop, 2)
    count, _, stats, centers = cv2.connectedComponentsWithStats(1 - padded, 8)
    holes = []
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if (x == 0 or y == 0 or x + w >= padded.shape[1] or y + h >= padded.shape[0] or
                area < max(5, .008 * crop.size)):
            continue
        holes.append([round(float(centers[i][0] - 2), 2), round(float(centers[i][1] - 2), 2), area])
    holes.sort(key=lambda h: -h[2])
    if len(holes) != 2:
        return None
    one, two = sorted(holes, key=lambda h: h[1])
    if abs(one[0] - two[0]) > .28 * (b - a) or two[1] - one[1] < .20 * height:
        return None
    return {"crop": [a, b], "holes": holes}


def _direct_eight_over_inferred_zero(field, cell, stock, before, image, context):
    if before != "0" or not _eligible(field, context) or string_value(stock.get("text")).strip():
        return None
    if string_value(cell.get("text")).strip() != "8" or cell.get("filled_by") or cell.get("unresolved_arrow"):
        return None
    chars = _characters(cell, "8")
    if (len(chars) != 1 or float(chars[0].get("confidence") or 0) < .60 or
            _alternative(chars[0], "0", .10) or adaptive_slash(image, cell["bbox"])):
        return None
    ink = cell_ink(image, cell["bbox"])
    if ink is None:
        return None
    height, width = ink.shape
    center = float(chars[0].get("x", 0)) - float(cell["bbox"][0])
    radius = max(6, round(.30 * height))
    a, b = max(0, round(center - radius)), min(width, round(center + radius))
    if b <= a:
        return None
    ys, xs = ink[:, a:b].nonzero()
    if len(ys) >= 12 and int(ys.max() - ys.min()) >= .30 * height:
        return {"character": chars[0], "shape": _eight_holes(image, cell["bbox"], chars[0]),
                "registered_ink": [a, b, int(ys.min()), int(ys.max())], "stock_reading": ""}
    return None


def apply_zero_rules(records, candidate, grids, context, row_grids=None):
    output, trace = candidate.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        row_grid = (row_grids or {}).get(key, {}).get("grid", {})
        row_cells = {(c["row"], c["col"]): c for c in row_grid.get("cells", [])}
        if len(cells) != len(grid["cells"]) or len(row_cells) != len(row_grid.get("cells", [])):
            continue
        rows = records[(records["_page"] == key[0]) & (records["_table"] == key[1])]
        if rows["_row"].duplicated().any():
            continue
        for index, row in rows.iterrows():
            links = _links(output.loc[index])
            for col, field in enumerate(names):
                if field not in output or field in links or not _eligible(field, context):
                    continue
                before = string_value(output.at[index, field])
                coord = int(row["_row"]), col
                cell = cells.get(coord, {})
                if row_grids is not None:
                    row_cell = row_cells.get(coord, {})
                    if cell.get("bbox") != row_cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow"):
                        continue
                    direct_eight = _direct_eight_over_inferred_zero(field, row_cell, cell, before, image, context)
                    if direct_eight:
                        output.at[index, field] = "8"
                        trace.append({"page": key[0], "table": key[1], "row": coord[0], "column": field,
                                      "physical_col": col, "before": before, "after": "8",
                                      "rule": "direct_eight_over_unread_stock", "evidence": direct_eight})
                        continue
                    if before in {"8", "6"} and float(cell.get("conf") or 0) >= .95:
                        continue
                    evidence = _zero_evidence(field, row_cell, before, image, context, True)
                else:
                    evidence = _zero_evidence(field, cell, before, image, context, False)
                if evidence:
                    output.at[index, field] = "0"
                    trace.append({"page": key[0], "table": key[1], "row": coord[0], "column": field,
                                  "physical_col": col, "before": before, "after": "0",
                                  "rule": "slashed_zero_with_direct_reading", "evidence": evidence})
    _carry_links(candidate, output, trace)
    return output, trace

