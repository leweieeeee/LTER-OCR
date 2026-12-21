import re

from collections import Counter

from statistics import median

import cv2

import numpy as np

from ..columns import _column_names

from ...w8_hard.engine import string_value

from .rules import _carry_links, _characters, _links

_INDEX = re.compile(r"(\d{1,3})\s*([A-Za-z]{2,8})?\s*")


def _margin_ink(image, bbox):
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = map(lambda v: int(round(float(v))), bbox)
    if x1 < 0 or y1 < 0 or x2 > image.shape[1] or y2 > image.shape[0] or x2 - x1 < 100 or y2 - y1 < 18:
        return None
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray < 220).astype(np.uint8)
    ink[:4] = 0
    ink[-4:] = 0
    ink[:, :3] = 0
    ink[:, -3:] = 0
    count, labels, stats, centers = cv2.connectedComponentsWithStats(ink, 8)
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 7
            and stats[i, cv2.CC_STAT_HEIGHT] >= 3]
    if not keep:
        return None
    ink = np.isin(labels, keep)
    width = x2 - x1
    left = ink[:, :max(8, round(.11 * width))]
    middle = ink[:, round(.11 * width):round(.21 * width)]
    body = ink[:, round(.21 * width):]
    ys, xs = left.nonzero()
    if len(xs) < 7 or len(middle.nonzero()[0]) > max(5, len(xs) * .15):
        return None
    return {"margin_center": float(np.mean(xs)) / width, "margin_ink": len(xs),
            "body_ink": int(body.sum()), "width": width}


def _reading(cell, image):
    if not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow") or cell.get("split"):
        return None
    raw = string_value(cell.get("text")).strip()
    match = _INDEX.fullmatch(raw)
    if not match or float(cell.get("conf") or 0) < .60:
        return None
    shape = _margin_ink(image, cell["bbox"])
    if not shape or (match[2] is None) != (shape["body_ink"] < 7):
        return None
    chars = _characters(cell, re.sub(r"\s+", "", raw))
    if chars:
        n = len(match[1])
        left, _, _, _ = map(float, cell["bbox"])
        if (any(float(c["x"]) > left + .13 * shape["width"] for c in chars[:n]) or
                any(float(c["x"]) < left + .19 * shape["width"] for c in chars[n:])):
            return None
        if match[2] and min(float(c.get("confidence") or 0) for c in chars[n:]) < .72:
            return None
    return {"index": int(match[1]), "body": (match[2] or "").upper(), "raw": raw,
            "shape": shape, "characters": chars}


def _profile(readings):
    if len(readings) < 4:
        return None
    offsets = Counter(r["index"] - row for row, r in readings.items())
    offset, support = offsets.most_common(1)[0]
    if support < 4 or support < .75 * len(readings):
        return None
    centers = [r["shape"]["margin_center"] for row, r in readings.items() if r["index"] - row == offset]
    center = median(centers)
    if sum(abs(v - center) <= .035 for v in centers) < .8 * support:
        return None
    bodies = [r["body"] for row, r in readings.items() if r["index"] - row == offset and r["body"]]
    if len(bodies) < 3:
        return None
    return {"offset": offset, "support": support, "margin_center": center, "body_support": len(bodies)}


def apply_printed_index_rules(records, candidate, grids, context, row_grids=None):
    output, trace = candidate.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        other = (row_grids or {}).get(key, {}).get("grid", {})
        row_cells = {(c["row"], c["col"]): c for c in other.get("cells", [])}
        if len(cells) != len(grid["cells"]) or len(row_cells) != len(other.get("cells", [])):
            continue
        rows = records[(records["_page"] == key[0]) & (records["_table"] == key[1])]
        if rows["_row"].duplicated().any():
            continue
        for col, field in enumerate(names):
            if field not in output:
                continue
            readings = {}
            for _, row in rows.iterrows():
                n = int(row["_row"])
                cell = cells.get((n, col), {})
                reading = row_cells.get((n, col), {}) if row_grids is not None else cell
                if reading.get("bbox") != cell.get("bbox"):
                    continue
                found = _reading(reading, image)
                if found:
                    readings[n] = found
            profile = _profile(readings)
            if not profile:
                continue
            for index, row in rows.iterrows():
                n = int(row["_row"])
                found = readings.get(n)
                if (not found or found["index"] != n + profile["offset"] or
                        abs(found["shape"]["margin_center"] - profile["margin_center"]) > .035 or
                        field in _links(output.loc[index])):
                    continue
                cell = cells.get((n, col), {})
                before = string_value(output.at[index, field])
                stock_raw = re.sub(r"\s+", "", string_value(cell.get("text")))
                raw = re.sub(r"\s+", "", found["raw"])
                if before not in (stock_raw, raw, before.upper() if before.upper() == raw.upper() else raw):
                    continue
                value = found["body"]
                if value == before:
                    continue
                output.at[index, field] = value
                trace.append({"page": key[0], "table": key[1], "row": n, "column": field,
                              "physical_col": col, "before": before, "after": value,
                              "rule": "separate_printed_row_index", "evidence": {"profile": profile, **found}})
    _carry_links(candidate, output, trace)
    return output, trace

