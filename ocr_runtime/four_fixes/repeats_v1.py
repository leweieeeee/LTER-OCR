import re

from collections import Counter

import cv2

import numpy as np

from ocr_pipeline.common import norm_label

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import cell_ink

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links, _measurement_kind, _number

from ocr_pipeline.w8_rows.transfer_candidate_v13.tilted_arrows import _arrow_ink, _bridge, _tilted_segment

from ocr_pipeline.w8_rows.transfer_candidate_v13.visual_arrows import _base_field, _source_value

from ..w8.improved_v2 import _corridor_shaft, _first_shaft

from ..w8.improved_v5 import write_link

_STRUCTURAL = {"TRANSECT", "SECTION", "PLOT", "QUAD", "STATION", "SITE", "SIDE", "DATE"}


_CATEGORIES = {"SUBSTRATE", "SORTED_BY", "SPECIES", "SP_CODE", "CODE"}


_MARK = re.compile(r"(?:[1IilL|/\\*Vv↓WwJjTtYyCcp()47]|[.\-–—]*[1IilL|Vv]?[.\-–—]*)?")


_DASH = {"-", "–", "—", "−"}


def _text(value):
    return string_value(value).strip()


def _original(cell):
    return _text(cell.get("text_before_arrow") if cell.get("filled_by") or cell.get("unresolved_arrow") else cell.get("text"))


def _bounds(cell):
    box = cell.get("bbox")
    if not box or len(box) != 4:
        return None
    x0, y0, x1, y1 = map(lambda x: int(round(float(x))), box)
    return [x0, y0, x1, y1] if x1 - x0 >= 16 and y1 - y0 >= 16 else None


def aligned_bounds(cells, col, rows):
    boxes = {row: _bounds(cells.get((row, col), {})) for row in rows}
    for row in sorted(boxes):
        a, b = boxes.get(row), boxes.get(row + 1)
        if not a or not b:
            continue
        height = min(a[3] - a[1], b[3] - b[1])
        if abs(a[3] - b[1]) > .35 * height or min(a[2], b[2]) - max(a[0], b[0]) < 16:
            continue
        boundary = round((a[3] + b[1]) / 2)
        a[3], b[1] = boundary, boundary
    return boxes


def _field_kind(field, col, cells, boxes, source, payload, context):
    base = _base_field(field)
    if base in _STRUCTURAL or base in _CATEGORIES or _measurement_kind(field, context):
        return base
    if re.fullmatch(r"COL_\d+", field):
        box = boxes.get(source)
        if not box:
            return None
        headers = []
        for (row, column), cell in cells.items():
            b = _bounds(cell)
            if column == col and row < source and b and b[3] <= box[1] + 3:
                header = norm_label(_text(cell.get("text")))
                if header in _CATEGORIES:
                    headers.append((b[3], header))
        for item in (payload.get("ocr") or {}).get("boxes", []):
            b = _bounds(item)
            header = norm_label(_text(item.get("text")))
            if not b or header not in _CATEGORIES or b[3] > box[1] or box[1] - b[3] > 4 * (box[3] - box[1]):
                continue
            overlap = max(0, min(box[2], b[2]) - max(box[0], b[0]))
            if overlap / (b[2] - b[0]) >= .75:
                headers.append((b[3], header))
        if headers:
            return max(headers)[1]
    return None


def _source_evidence(field, kind, value, cell, image, context):
    if not value or value in _DASH or not _bounds(cell) or cell.get("filled_by") or cell.get("unresolved_arrow"):
        return None
    if cell_ink(image, cell["bbox"]) is None:
        return None
    readings = []
    for reader in ("page", "cell", "row"):
        raw = _text(cell.get("text_" + reader))
        confidence = float(cell.get("conf_" + reader) or 0)
        if raw.casefold() == value.casefold() and confidence >= .70:
            readings.append({"reader": reader, "confidence": confidence})
    raw = _text(cell.get("text"))
    if not readings and raw.casefold() == value.casefold() and float(cell.get("conf") or 0) >= .85:
        readings.append({"reader": "selected", "confidence": float(cell["conf"])})
    if kind == "SIDE" and re.fullmatch(r"SIDE_1_0(?:_\d+)?", field) and {"0": "O", "1": "I"}.get(raw) == value:
        if float(cell.get("conf") or cell.get("conf_page") or 0) >= .45:
            readings.append({"reader": "typed_side", "confidence": float(cell.get("conf") or cell.get("conf_page") or 0)})
    if not readings:
        return None
    if kind == "SECTION":
        match = re.fullmatch(r"(\d{1,3})[-–](\d{1,3})", value)
        valid = bool(match and int(match[1]) < int(match[2]))
    elif kind in _STRUCTURAL:
        valid = _source_value(field, value, context)
    elif _measurement_kind(field, context):
        valid = _number(value, _measurement_kind(field, context))
    elif kind in _CATEGORIES:
        valid = bool(re.fullmatch(r"[A-Za-z]{1,8}(?:[-~.]\d{1,4})?", value))
        if kind in {"SPECIES", "SP_CODE", "CODE"}:
            vocab = (context.get("codebook") or {}).get(field) or (context.get("codebook") or {}).get("SP_CODE") or []
            valid = valid and value.casefold() in {str(v).casefold() for v in vocab}
    else:
        valid = False
    return readings if valid else None


def _bridge_with_rule(image, previous, current, previous_box, box):
    bridge = _bridge(image, previous, current, previous_box, box)
    if bridge:
        return bridge
    left, right = max(previous_box[0], box[0]), min(previous_box[2], box[2])
    height = min(previous_box[3] - previous_box[1], box[3] - box[1])
    boundary = round((previous_box[3] + box[1]) / 2)
    if (right - left < 16 or height < 16 or abs(previous_box[3] - box[1]) > .10 * height or
            current["top_y"] <= previous["bottom_y"] or
            abs(current["top_x"] - previous["bottom_x"]) > max(6, .30 * height) or
            boundary - previous["bottom_y"] > .20 * height or current["top_y"] - boundary > .20 * height):
        return None
    margin = round(.22 * height)
    y0, y1 = max(0, boundary - margin), min(image.shape[0], boundary + margin)
    crop = image[y0:y1, left:right]
    if not crop.size:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray < 200).astype(np.uint8)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.65 * (right - left)))), np.uint8))
    rule_rows = np.any(horizontal, axis=1)
    center = boundary - y0
    ignored = {i for i in range(len(rule_rows)) if rule_rows[i] and abs(i - center) <= .13 * height}
    if not ignored:
        return None
    ignored |= {i + d for i in tuple(ignored) for d in (-1, 1) if 0 <= i + d < len(rule_rows)}
    ink = cv2.subtract(ink, horizontal)
    a, b = previous["bottom_x"], current["top_x"]
    ya, yb = previous["bottom_y"], current["top_y"]
    radius = max(2, round(.055 * height))
    covered, missing, run = [], [], 0
    for i in range(len(ink)):
        if i in ignored:
            run = 0
            continue
        x = round(a + (b - a) * (y0 + i - ya) / (yb - ya)) - left
        lo, hi = max(0, x - radius), min(ink.shape[1], x + radius + 1)
        present = lo < hi and bool(np.any(ink[i, lo:hi]))
        covered.append(present)
        run = 0 if present else run + 1
        missing.append(run)
    coverage = sum(covered) / max(1, len(covered))
    if coverage < .78 or max(missing, default=0) > max(3, .08 * height):
        return None
    return {"coverage": round(coverage, 3), "longest_gap": max(missing, default=0), "rule_rows": len(ignored)}


def _start_shaft(image, box):
    segment = _tilted_segment(image, box) or _first_shaft(image, box)
    if segment:
        return segment
    ink = _arrow_ink(image, box)
    if ink is None:
        return None
    h, w = ink.shape
    margin = max(4, round(.08 * w))
    ink[:, :margin] = ink[:, -margin:] = 0
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.65 * w))), np.uint8))
    ink = cv2.subtract(ink, horizontal)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    components = sorted(range(1, count), key=lambda i: -int(stats[i, cv2.CC_STAT_AREA]))
    if not components:
        return None
    i = components[0]
    x, y, cw, ch, area = map(int, stats[i])
    other = sum(int(stats[j, cv2.CC_STAT_AREA]) for j in components[1:])
    if (ch < .34 * h or y > .62 * h or y + ch < .82 * h or cw > .70 * h or
            other > max(8, .14 * area) or not .15 <= (x + cw / 2) / w <= .85):
        return None
    ys, xs = np.nonzero(labels == i)
    levels = np.unique(ys)
    centers = np.array([np.median(xs[ys == y0]) for y0 in levels])
    if len(levels) < .82 * ch:
        return None
    slope, intercept = np.polyfit(levels, centers, 1)
    if abs(slope) > .85 or np.median(np.abs(centers - (slope * levels + intercept))) > max(3, .12 * h):
        return None
    first = xs[ys <= y + max(2, round(.18 * ch))]
    last = xs[ys >= y + ch - max(2, round(.10 * ch))]
    x0, y0, _, _ = box
    return {"kind": "shaft", "top_x": x0 + float(np.median(first)), "bottom_x": x0 + float(np.median(last)),
            "top_y": y0 + y, "bottom_y": y0 + y + ch - 1, "top": y / h, "bottom": (y + ch) / h,
            "height": ch, "area": area, "partial": True}


def _terminal(image, box, previous, previous_box):
    ink = _arrow_ink(image, box)
    if ink is None:
        return None
    h, w = ink.shape
    margin = max(4, round(.08 * w))
    ink[:, :margin] = ink[:, -margin:] = 0
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.65 * w))), np.uint8))
    ink = cv2.subtract(ink, horizontal)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    x0, y0, _, _ = box
    choices = []
    for i in range(1, count):
        x, y, cw, ch, area = map(int, stats[i])
        if y > .23 * h or ch < .38 * h or cw > .85 * h or area < .65 * h:
            continue
        ys, xs = np.nonzero(labels == i)
        first = xs[ys <= y + max(2, round(.16 * ch))]
        last = xs[ys >= y + ch - max(2, round(.12 * ch))]
        if not len(first) or not len(last):
            continue
        near = first[abs(x0 + first - previous["bottom_x"]) <= max(4, .15 * h)]
        if not len(near):
            continue
        top_x, bottom_x = float(np.median(near)), float(np.median(last))
        if abs(x0 + top_x - previous["bottom_x"]) > max(6, .25 * h):
            continue
        lower = xs[ys >= y + .48 * ch]
        left = np.count_nonzero(lower < bottom_x - max(3, .12 * h))
        right = np.count_nonzero(lower > bottom_x + max(3, .12 * h))
        if max(left, right) < max(3, .08 * h):
            continue
        segment = {"kind": "head", "top_x": x0 + top_x, "bottom_x": x0 + bottom_x,
                   "top_y": y0 + y, "bottom_y": y0 + y + ch - 1, "top": y / h,
                   "bottom": (y + ch) / h, "height": ch, "area": area, "arms": [int(left), int(right)]}
        bridge = _bridge_with_rule(image, previous, segment, previous_box, box)
        if bridge:
            choices.append((bridge["coverage"], segment))
    return max(choices, key=lambda item: item[0])[1] if choices else None


def repeat_path(source, col, rows, cells, boxes, image):
    path, bridges = [], []
    for row in range(source + 1, max(rows, default=source) + 1):
        cell, box = cells.get((row, col), {}), boxes.get(row)
        raw = _original(cell)
        if row not in rows or not box or cell.get("split") or raw in _DASH or not _MARK.fullmatch(raw):
            break
        segment = _tilted_segment(image, box)
        if not path:
            segment = segment or _start_shaft(image, box)
            if not segment or segment["top"] > .62:
                break
        else:
            previous_box = boxes[row - 1]
            if not previous_box or path[-1]["bottom"] < .75:
                break
            bridge = _bridge_with_rule(image, path[-1], segment, previous_box, box) if segment else None
            if not bridge:
                segment = _corridor_shaft(image, box, path[-1], previous_box)
                bridge = _bridge_with_rule(image, path[-1], segment, previous_box, box) if segment else None
            if not bridge:
                segment = _terminal(image, box, path[-1], previous_box)
                bridge = _bridge_with_rule(image, path[-1], segment, previous_box, box) if segment else None
            if not bridge or bridge["coverage"] < .72 or bridge["longest_gap"] > max(5, .13 * (box[3] - box[1])):
                break
            bridges.append(bridge)
        path.append({"row": row, **segment})
        if segment["kind"] == "head":
            if len(path) == 1 and (segment["top"] > .24 or segment["bottom"] < .55):
                return [], []
            return path, bridges
    if len(path) >= 3 and all(s["kind"] == "shaft" for s in path) and all(b["coverage"] >= .75 for b in bridges):
        return path, bridges
    return [], []


def _incoming_stroke(row, boxes, image):
    previous, current = boxes.get(row - 1), boxes.get(row)
    if not previous or not current:
        return False
    start = _start_shaft(image, previous)
    end = _start_shaft(image, current)
    return bool(start and end and start["kind"] == "shaft" and end["top"] <= .25 and
                _bridge_with_rule(image, start, end, previous, current))


def apply(frame, physical, grids, context):
    output, trace = frame.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        counts = Counter(names)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        for col, field in enumerate(names):
            if field not in output or counts[field] != 1:
                continue
            boxes = aligned_bounds(cells, col, rows)
            for source, index in sorted(rows.items()):
                if field in _links(output.loc[index]) or _incoming_stroke(source, boxes, image):
                    continue
                value = _text(output.at[index, field])
                kind = _field_kind(field, col, cells, boxes, source, payload, context)
                if not kind:
                    continue
                evidence = _source_evidence(field, kind, value, cells.get((source, col), {}), image, context)
                if not evidence:
                    continue
                path, bridges = repeat_path(source, col, rows, cells, boxes, image)
                allowed = {str(source)}
                for segment in path:
                    row, target = segment["row"], rows[segment["row"]]
                    cell = cells[row, col]
                    old_source = _links(output.loc[target]).get(field)
                    before = _text(output.at[target, field])
                    if old_source is not None and str(old_source) not in allowed:
                        break
                    raw = _original(cell)
                    if raw in _DASH or (old_source is None and before and not _MARK.fullmatch(before)):
                        break
                    if before != value or str(old_source) != str(source):
                        write_link(output, target, field, source, value)
                        trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                      "physical_col": col, "before": before, "after": value, "source_row": source,
                                      "rule": "connected_same_column_repeat", "evidence": {"source": evidence,
                                      "path": path, "bridges": bridges}})
                    allowed.add(str(row))
    _carry_links(frame, output, trace)
    return output, trace

