import json

import re

import cv2

import numpy as np

from ...w8_hard.engine import string_value

from ..columns import _column_names

from .marks import cell_ink, horizontal_mark

from .refinement import _direct, _reader_grids, _side

from .rules import _carry_links, _code_vocabulary, _links, _measurement_kind, _number

from .visual_arrows import _base_field, _segment, _source_value

_MARKS = {"", "1", "I", "l", "L", "|", "/", "\\", "-", "*", "V", "v", "↓"}


def _arrow_ink(image, bbox):
    if not bbox or image is None:
        return None
    x0, y0, x1, y1 = (int(round(float(v))) for v in bbox)
    if min(x0, y0) < 0 or x1 > image.shape[1] or y1 > image.shape[0] or x1-x0 < 16 or y1-y0 < 16:
        return None
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray < 200).astype(np.uint8)
    margin = max(3, round(min(gray.shape) * .055))
    ink[:margin] = ink[-margin:] = 0
    ink[:, :margin] = ink[:, -margin:] = 0
    return ink if np.any(ink) else None


def _tilted_segment(image, bbox):
    existing = _segment(image, bbox)
    if existing and existing["kind"] == "head":
        return existing
    ink = _arrow_ink(image, bbox)
    if ink is None:
        return None
    height, width = ink.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    components = sorted(range(1, count), key=lambda i: -int(stats[i, cv2.CC_STAT_AREA]))
    if not components:
        return None
    main = components[0]
    x, y, w, h, area = map(int, stats[main])
    if h < .60 * height or not .15 <= (x + w / 2) / width <= .85:
        return None
    others = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in components[1:]
                 if stats[i, cv2.CC_STAT_AREA] >= 5 and stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] > .10 * width
                 and stats[i, cv2.CC_STAT_LEFT] < .90 * width)
    if others > max(8, .12 * area):
        return None
    ys, xs = np.nonzero(labels == main)
    if not len(xs):
        return None
    top, bottom = int(ys.min()), int(ys.max())
    first = xs[ys <= top + max(2, round(.18 * h))]
    last = xs[ys >= bottom - max(2, round(.10 * h))]
    if not len(first) or not len(last):
        return None
    top_x, bottom_x = float(np.median(first)), float(np.median(last))
    if abs(bottom_x - top_x) > .68 * h:
        return None
    arms = []
    for sign in (-1, 1):
        selected = ((sign * (xs - bottom_x) >= max(4, .15 * h)) &
                    (ys >= top + .50 * h) & (ys <= bottom - max(3, .12 * h)))
        arms.append(int(np.count_nonzero(selected)))
    top_spread = float(np.ptp(first))
    head = min(arms) >= max(3, .08 * h) and top_spread <= max(6, .28 * h)
    if not head:
        if top > .65 * height or bottom < .80 * height or w > .75 * h or area / h > max(8, .23 * h):
            return None
        rows = np.unique(ys)
        if len(rows) < .80 * h:
            return None
        centers = np.array([np.median(xs[ys == row]) for row in rows])
        slope, intercept = np.polyfit(rows, centers, 1)
        residual = float(np.median(np.abs(centers - (slope * rows + intercept))))
        if abs(slope) > .68 or residual > max(2.5, .10 * h):
            return None
    else:
        residual = None
    x0, y0, _, _ = (int(round(float(v))) for v in bbox)
    return {"kind": "head" if head else "shaft", "top_x": round(x0 + top_x, 2),
            "bottom_x": round(x0 + bottom_x, 2), "top_y": y0 + top, "bottom_y": y0 + bottom,
            "top": round(top / height, 3), "bottom": round((bottom + 1) / height, 3),
            "height": h, "area": area, "residual": residual, "arms": arms, "threshold": 200}


def _bridge(image, previous, current, previous_bbox, current_bbox):
    left, right = max(previous_bbox[0], current_bbox[0]), min(previous_bbox[2], current_bbox[2])
    if right <= left:
        return None
    boundary = (float(previous_bbox[3]) + float(current_bbox[1])) / 2
    height = min(previous_bbox[3] - previous_bbox[1], current_bbox[3] - current_bbox[1])
    if height <= 0 or abs(float(previous_bbox[3]) - float(current_bbox[1])) > .10 * height:
        return None
    y0, y1 = max(0, round(boundary - .22 * height)), min(image.shape[0], round(boundary + .22 * height))
    x0, x1 = max(0, int(left)), min(image.shape[1], int(right))
    if y1 <= y0 or x1 <= x0:
        return None
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray < 200).astype(np.uint8)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round((x1 - x0) * .65))), np.uint8))
    ink = cv2.subtract(ink, lines)
    a, b = previous["bottom_x"], current["top_x"]
    ya, yb = previous["bottom_y"], current["top_y"]
    if yb <= ya or abs(a - b) > max(6, .30 * height):
        return None
    covered = []
    radius = max(2, round(.055 * height))
    for y in range(y0, y1):
        x = round(a + (b - a) * (y - ya) / (yb - ya)) - x0
        lo, hi = max(0, x - radius), min(ink.shape[1], x + radius + 1)
        covered.append(bool(lo < hi and np.any(ink[y - y0, lo:hi])))
    missing = np.flatnonzero(np.logical_not(covered))
    gaps = np.split(missing, np.where(np.diff(missing) != 1)[0] + 1) if len(missing) else []
    longest = max((len(g) for g in gaps), default=0)
    ratio = sum(covered) / max(1, len(covered))
    if ratio < .68 or longest > max(4, .12 * height):
        return None
    return {"coverage": round(ratio, 3), "longest_gap": longest}


def _typed_source(field, value, cell, image, context):
    if not _direct(cell) or float(cell.get("conf") or 0) < .75:
        return False
    raw = string_value(cell.get("text")).strip()
    base = _base_field(field)
    if base == "SIDE" and value == "O" and _side(field, "0", cell, image, context):
        return True
    if base in {"SPECIES", "SP_CODE", "CODE"}:
        key = "SP_CODE" if base == "SPECIES" else field
        return raw.upper() == value.upper() and value.upper() in _code_vocabulary(key, context)
    kind = _measurement_kind(field, context)
    if not kind and re.fullmatch(r"(?:SIZE|COUNT)(?:_CM)?(?:_\d+)?", base):
        kind = "int" if base.startswith("COUNT") else "decimal"
    if kind:
        if raw == value and _number(value, kind):
            return True
        if not value and raw in {"-", "–", "—"}:
            ink = cell_ink(image, cell["bbox"])
            if horizontal_mark(ink):
                return True
            if ink is not None:
                count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
                parts = sorted((tuple(map(int, p)) for p in stats[1:]), key=lambda p: -p[4])
                if count > 1 and parts:
                    x, y, w, h, area = parts[0]
                    return (w >= 5 and w >= 2.5 * h and h <= .20 * ink.shape[0] and
                            .10 <= (x + w / 2) / ink.shape[1] <= .90 and
                            sum(p[4] for p in parts[1:]) <= max(4, .08 * area))
        return False
    return raw.upper() == value.upper() and _source_value(field, value, context)


def _tilted_path(source, col, rows, cells, image):
    path, bridges = [], []
    for row in range(source + 1, max(rows, default=source) + 1):
        cell = cells.get((row, col), {})
        if row not in rows or not cell.get("bbox") or cell.get("split"):
            break
        raw = string_value(cell.get("text")).strip()
        if raw not in _MARKS:
            break
        segment = _tilted_segment(image, cell["bbox"])
        if not segment:
            break
        if not path and segment["top"] > .65:
            break
        if path:
            if segment["top"] > .25 or path[-1]["bottom"] < .75:
                break
            bridge = _bridge(image, path[-1], segment, cells[row - 1, col]["bbox"], cell["bbox"])
            if not bridge:
                break
            bridges.append(bridge)
        path.append({"row": row, **segment})
        if segment["kind"] == "head":
            return (path, bridges) if len(path) >= 2 else ([], [])
    if len(path) >= 3 and all(s["kind"] == "shaft" for s in path):
        return path, bridges
    return [], []


def apply_tilted_repeats(records, candidate, grids, context):
    output, trace = candidate.copy(), []
    for key, payload in _reader_grids(grids).items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(r["_row"]): i for i, r in table.iterrows()}
        for col, field in enumerate(names):
            if field not in output:
                continue
            for source, index in sorted(rows.items()):
                cell = cells.get((source, col), {})
                value = string_value(output.at[index, field])
                if field in _links(output.loc[index]) or not _typed_source(field, value, cell, image, context):
                    continue
                path, bridges = _tilted_path(source, col, rows, cells, image)
                for segment in path:
                    target = segment["row"]
                    target_index = rows[target]
                    links = _links(output.loc[target_index])
                    before = string_value(output.at[target_index, field])
                    if str(links.get(field)) == str(source) and before == value:
                        continue
                    links[field] = source
                    output.at[target_index, field] = value
                    output.at[target_index, "_filled_from"] = json.dumps(links, ensure_ascii=False, sort_keys=True)
                    if "_filled" in output:
                        output.at[target_index, "_filled"] = ",".join(k for k in output if k in links)
                    trace.append({"page": key[0], "table": key[1], "row": target, "column": field,
                                  "physical_col": col, "before": before, "after": value, "source_row": source,
                                  "rule": "continuous_tilted_repeat", "evidence": {"path": path, "bridges": bridges}})
    _carry_links(candidate, output, trace)
    return output, trace

