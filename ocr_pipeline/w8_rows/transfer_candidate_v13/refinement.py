import re

import cv2

import numpy as np

from ...w8_hard.engine import string_value

from ...w8_hard.field_codes import _direction_shape, _glyph_features

from ..columns import _column_names

from .hybrid import _valid, _value_type

from .marks import adaptive_slash, cell_ink, horizontal_mark

from .rules import _carry_links, _characters, _links

from .structure import _profile_values

from .visual_arrows import _base_field, apply_visual_repeats

def _direct(cell):
    return bool(cell.get("bbox") and not cell.get("filled_by") and not cell.get("unresolved_arrow")
                and cell.get("filled_from_row") is None and not cell.get("split"))


def _reading(cell, value, minimum):
    if not value or not _direct(cell):
        return []
    return [{"reader": name, "confidence": float(cell.get("conf_" + name) or 0)}
            for name in ("page", "cell")
            if string_value(cell.get("text_" + name)).strip() == value
            and float(cell.get("conf_" + name) or 0) >= minimum]


def _dot_evidence(image, bbox, thresholds=(180, 210, 230)):
    if image is None or not bbox:
        return None
    x0, y0, x1, y1 = (int(round(float(v))) for v in bbox)
    if min(x0, y0) < 0 or x1 > image.shape[1] or y1 > image.shape[0] or x1 <= x0 or y1 <= y0:
        return None
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    height, width = gray.shape
    for threshold in thresholds:
        ink = (gray < threshold).astype(np.uint8)
        margin = max(2, round(min(height, width) * .04))
        ink[:margin] = ink[-margin:] = 0
        ink[:, :margin] = ink[:, -margin:] = 0
        horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(width * .75))), np.uint8))
        vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(12, round(height * .85)), 1), np.uint8))
        ink = cv2.subtract(ink, cv2.max(horizontal, vertical))
        count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        parts = [tuple(map(int, stats[i])) for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 2]
        tall = [p for p in parts if p[3] >= .38 * height and p[4] >= 12]
        for dot in parts:
            x, y, w, h, area = dot
            if h > .28 * height or w > .28 * height or area < 3 or w > 2.5 * h or h > 2.5 * w:
                continue
            left = [p for p in tall if p[0] + p[2] <= x + 2]
            right = [p for p in tall if p[0] >= x + w - 2]
            if not left or not right:
                continue
            a = max(left, key=lambda p: p[0] + p[2])
            b = min(right, key=lambda p: p[0])
            end = y + h / 2
            if (abs(a[1] + a[3] - end) > .22 * height and abs(a[1] - end) > .22 * height or
                    abs(b[1] + b[3] - end) > .22 * height and abs(b[1] - end) > .22 * height):
                continue
            return {"threshold": threshold, "dot": list(dot), "left": list(a), "right": list(b)}
    return None


def _row_decimal(field, before, cell, image, context):
    if ("SIZE_OR_COUNT" in field or _value_type(field, context) != "decimal" or not _direct(cell)
            or not re.fullmatch(r"\d{2,}", before)):
        return None
    if string_value(cell.get("text")).strip() != before:
        return None
    chars = _characters(cell, before)
    if len(chars) != len(before) or any(float(c.get("confidence") or 0) < .55 or "x" not in c for c in chars):
        return None
    dots, positions = [], []
    for threshold in (180, 210, 230):
        evidence = _dot_evidence(image, cell["bbox"], (threshold,))
        if not evidence:
            continue
        x, _, w, _, _ = evidence["dot"]
        absolute_x = float(cell["bbox"][0]) + x + w / 2
        gaps = [i for i in range(1, len(chars)) if float(chars[i-1]["x"]) < absolute_x < float(chars[i]["x"])]
        if len(gaps) == 1:
            positions.append(gaps[0])
            dots.append(evidence)
    if len(positions) < 2 or len(set(positions)) != 1:
        return None
    index = positions[0]
    return before[:index] + "." + before[index:], {"index": index, "dots": dots, "characters": chars}


def _decimal(field, before, stock, cell, image, context):
    if _value_type(field, context) != "decimal" or not _direct(cell):
        return None
    if not re.fullmatch(r"\d+\.\d+", stock) or before != stock.replace(".", ""):
        return None
    readers = _reading(cell, stock, .85)
    if not readers:
        return None
    dot = _dot_evidence(image, cell["bbox"])
    if not dot and len(readers) < 2:
        return None
    return stock, {"readers": readers, "dot": dot, "stock_reading": stock}


def _side(field, before, cell, image, context):
    if _base_field(field) != "SIDE" or before not in {"", "0", "O", "8", "1", "I"} or not _direct(cell):
        return None
    vocabulary = _profile_values(field, context)
    if not ({"IN", "OFF"} <= vocabulary or {"I", "O"} <= vocabulary or {"INSHORE", "OFFSHORE"} <= vocabulary):
        return None
    reading = string_value(cell.get("text")).strip()
    if reading not in {"0", "O"} or float(cell.get("conf") or 0) < .75 or before == "O":
        return None
    features, error = _glyph_features(image, cell)
    if (error or not _direction_shape(features, "O") or features.get("hole_count", 0) > 1
            or features.get("touches_cell_interior_edge") or adaptive_slash(image, cell["bbox"])):
        return None
    if features.get("hole_count") == 0 and (features.get("aspect_ratio", 0) < .90 or features.get("fill_ratio", 1) > .42):
        return None
    return "O", {"reading": reading, "confidence": float(cell["conf"]),
                 "glyph": features, "categories": sorted(vocabulary)}


def _stock_value(field, before, stock, cell, image, context):
    kind = _value_type(field, context)
    if before or _base_field(field) in {"SITE", "SIDE", "TRANSECT", "QUAD", "PLOT", "STATION"}:
        return None
    if kind not in {"int", "decimal", "code"} or not stock or not _valid(stock, kind, field, context):
        return None
    if kind in {"int", "decimal"} and not re.fullmatch(r"\d+(?:\.\d+)?", stock):
        return None
    if _valid(before, kind, field, context) or not _direct(cell):
        return None
    readers = _reading(cell, stock, .90)
    ink = cell_ink(image, cell["bbox"])
    if not readers or ink is None:
        return None
    if horizontal_mark(ink):
        return None
    ys, xs = np.nonzero(ink)
    if not len(xs):
        return None
    width, height = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    if (height < .22 * ink.shape[0] or width > 3.5 * height or
            height > .85 * ink.shape[0] and width < .22 * height):
        return None
    return stock, {"stock_readers": readers, "value_type": kind, "stock_reading": stock,
                   "ink_bounds": [int(xs.min()), int(ys.min()), width, height]}


def _identity(row):
    return str(row["_page"]), str(row["_table"]), str(row["_row"])


def _reader_grids(grids):
    result = {}
    for key, payload in grids.items():
        grid = dict(payload["grid"])
        grid["cells"] = [dict(cell, text_page=cell.get("text", ""), conf_page=cell.get("conf", 0))
                         for cell in grid["cells"]]
        result[key] = dict(payload, grid=grid)
    return result


def apply_refined(records, candidate, grids, context, stock_records=None, stock_candidate=None, stock_grids=None):
    output, trace = candidate.copy(), []
    stock_indices = {_identity(row): i for i, row in stock_records.iterrows()} if stock_records is not None else {}
    if stock_records is not None and len(stock_indices) != len(stock_records):
        raise ValueError("Duplicate stock row identity")
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        other_grid = (stock_grids or {}).get(key, {}).get("grid", {})
        _, other_names = _column_names(other_grid) if other_grid else (None, [])
        other_cells = {(c["row"], c["col"]): c for c in other_grid.get("cells", [])}
        if len(cells) != len(grid["cells"]) or len(other_cells) != len(other_grid.get("cells", [])):
            continue
        rows = records[(records["_page"] == key[0]) & (records["_table"] == key[1])]
        if rows["_row"].duplicated().any():
            continue
        for index, row in rows.iterrows():
            for col, field in enumerate(names):
                if field not in output or field in _links(output.loc[index]):
                    continue
                coord = int(row["_row"]), col
                cell = cells.get(coord, {})
                if not _direct(cell) or cell_ink(image, cell.get("bbox")) is None:
                    continue
                before = string_value(output.at[index, field])
                found = _row_decimal(field, before, cell, image, context)
                rule = "decimal_point_from_registered_glyph"
                if not found:
                    found = _side(field, before, cell, image, context)
                    rule = "side_category_from_registered_glyph"
                if not found and stock_candidate is not None and names == other_names:
                    stock_index = stock_indices.get(_identity(row))
                    other = other_cells.get(coord, {})
                    if (stock_index is not None and field in stock_candidate and _direct(other)
                            and cell.get("bbox") == other.get("bbox") and field not in _links(stock_candidate.loc[stock_index])):
                        stock = string_value(stock_candidate.at[stock_index, field])
                        found = _decimal(field, before, stock, other, image, context)
                        rule = "preserve_registered_stock_decimal"
                        if not found:
                            found = _stock_value(field, before, stock, other, image, context)
                            rule = "stock_direct_over_unread_row"
                if found and found[0] != before:
                    value, evidence = found
                    output.at[index, field] = value
                    trace.append({"page": key[0], "table": key[1], "row": coord[0], "column": field,
                                  "physical_col": col, "before": before, "after": value, "rule": rule, "evidence": evidence})
    _carry_links(candidate, output, trace)
    repeated, events = apply_visual_repeats(records, output, _reader_grids(grids), context)
    return repeated, trace + events

