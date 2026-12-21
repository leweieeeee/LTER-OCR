import json

import re

import cv2

import numpy as np

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.mark_candidate_v14.marks import mark_ink

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links, _measurement_kind

from ocr_pipeline.w8_rows.transfer_candidate_v13.tilted_arrows import _arrow_ink, _bridge, _tilted_segment

from ocr_pipeline.w8_rows.transfer_candidate_v13.visual_arrows import _base_field, _source_value

from .improved_v1 import apply_improved

_MARKS = {"", "1", "1.", "I", "l", "L", "|", "/", "\\", "-", "*", "V", "v", "↓", "C", "c", "J", "j", "T", "t", "y", "Y"}


_STRUCTURAL = {"PLOT", "TRANSECT", "SITE", "SIDE", "SECTION", "DATE", "QUAD", "STATION"}


_AMBIGUOUS = {"1", "I", "l", "|", "T", "0", "O", "o"}


_DIGIT_CONFUSIONS = {"S": "5", "s": "5", "O": "0", "o": "0", "I": "1", "l": "1", "B": "8", "Z": "2", "G": "6"}


def _first_shaft(image, bbox):
    ink = _arrow_ink(image, bbox)
    if ink is None:
        return None
    height, width = ink.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    order = sorted(range(1, count), key=lambda i: -int(stats[i, cv2.CC_STAT_AREA]))
    for component in order[:2]:
        x, y, w, h, area = map(int, stats[component])
        if (h < .42 * height or y > .50 * height or y + h < .82 * height or w > .80 * h or
                not .15 <= (x + w / 2) / width <= .85 or area / h > max(8, .23 * h)):
            continue
        ys, xs = np.nonzero(labels == component)
        rows = np.unique(ys)
        if len(rows) < .80 * h:
            continue
        centers = np.array([np.median(xs[ys == row]) for row in rows])
        slope, intercept = np.polyfit(rows, centers, 1)
        residual = float(np.median(np.abs(centers - (slope * rows + intercept))))
        if abs(slope) > .68 or residual > max(2.5, .10 * h):
            continue
        first = xs[ys <= y + max(2, round(.18 * h))]
        last = xs[ys >= y + h - 1 - max(2, round(.10 * h))]
        x0, y0, _, _ = (int(round(float(v))) for v in bbox)
        return {"kind": "shaft", "top_x": round(x0 + float(np.median(first)), 2),
                "bottom_x": round(x0 + float(np.median(last)), 2), "top_y": y0 + y, "bottom_y": y0 + y + h - 1,
                "top": round(y / height, 3), "bottom": round((y + h) / height, 3),
                "height": h, "area": area, "residual": round(residual, 2), "partial": True}
    return None


def _corridor_shaft(image, bbox, previous, previous_bbox):
    ink = _arrow_ink(image, bbox)
    if ink is None:
        return None
    height, width = ink.shape
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.70 * width))), np.uint8))
    ink = cv2.subtract(ink, horizontal)
    lines = cv2.HoughLinesP(ink * 255, 1, np.pi / 180, max(5, round(.19 * height)),
                            minLineLength=max(7, round(.44 * height)), maxLineGap=max(2, round(.09 * height)))
    if lines is None:
        return None
    x0, y0, _, _ = (int(round(float(v))) for v in bbox)
    choices = []
    for ax, ay, bx, by in lines.reshape(-1, 4):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        dy, dx = int(by - ay), int(bx - ax)
        if (dy < .44 * height or abs(dx) > .68 * dy or ay > .28 * height or by < .76 * height or
                not .15 <= (ax + bx) / (2 * width) <= .85):
            continue
        segment = {"kind": "shaft", "top_x": x0 + int(ax), "bottom_x": x0 + int(bx),
                   "top_y": y0 + int(ay), "bottom_y": y0 + int(by), "top": round(ay / height, 3),
                   "bottom": round((by + 1) / height, 3), "height": dy + 1, "partial": True}
        bridge = _bridge(image, previous, segment, previous_bbox, bbox)
        if bridge:
            choices.append((dy * bridge["coverage"], segment))
    return max(choices, key=lambda item: item[0])[1] if choices else None


def stroke_path(source, col, rows, cells, image):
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
            segment = (_first_shaft(image, cell["bbox"]) if not path else
                       _corridor_shaft(image, cell["bbox"], path[-1], cells[(row - 1, col)]["bbox"]))
        if not segment or not path and segment["top"] > .60:
            break
        if path:
            if segment["top"] > .28 or path[-1]["bottom"] < .75:
                break
            bridge = _bridge(image, path[-1], segment, cells[(row - 1, col)]["bbox"], cell["bbox"])
            if not bridge:
                break
            bridges.append(bridge)
        path.append({"row": row, **segment})
        if segment["kind"] == "head":
            return (path, bridges) if len(path) >= 2 else ([], [])
    return (path, bridges) if len(path) >= 3 and all(p["kind"] == "shaft" for p in path) else ([], [])


def horizontal_stroke(image, bbox):
    ink = mark_ink(image, bbox)
    if ink is None:
        return {"accepted": False, "reason": "no_ink"}
    height, width = ink.shape
    lines = cv2.HoughLinesP(ink * 255, 1, np.pi / 180, max(5, round(.14 * height)),
                            minLineLength=max(6, round(.23 * height)), maxLineGap=max(2, round(.05 * height)))
    horizontal, vertical = [], []
    for ax, ay, bx, by in (() if lines is None else lines.reshape(-1, 4)):
        dx, dy = abs(int(bx - ax)), abs(int(by - ay))
        cx, cy = (ax + bx) / 2, (ay + by) / 2
        if not .12 <= cx / width <= .88 or not .20 <= cy / height <= .80:
            continue
        if dx and dy <= .28 * dx:
            horizontal.append(dx)
        if dy and dx <= .40 * dy:
            vertical.append(dy)
    h, v = max(horizontal, default=0), max(vertical, default=0)
    accepted = h >= max(8, .30 * height) and h >= 1.45 * max(v, 1)
    return {"accepted": accepted, "horizontal_span": h, "vertical_span": v, "cell_height": height,
            "reason": "horizontal_dominant" if accepted else "horizontal_not_dominant"}


def numeric_alternative(cell, before, image):
    raw = string_value(cell.get("text")).strip()
    reread = (cell.get("reading_evidence") or {}).get("reread") or {}
    alternative = string_value(reread.get("candidate")).strip()
    confidence = float(reread.get("candidate_conf") or 0)
    raw_confidence = float(cell.get("conf") or 0)
    if (raw not in _DIGIT_CONFUSIONS or before not in ("", raw) or not reread.get("requested") or
            reread.get("accepted") or alternative != _DIGIT_CONFUSIONS[raw] or confidence < .80 or
            confidence - raw_confidence < .15 or mark_ink(image, cell.get("bbox")) is None):
        return None
    return {"value": alternative, "raw": raw, "raw_confidence": raw_confidence, "alternative_confidence": confidence,
            "uses_rejected_reread": True}


def _direct_source(field, base, cell, value, image, context):
    if not value or cell.get("filled_by") or cell.get("unresolved_arrow") or float(cell.get("conf") or 0) < .70:
        return False
    if not _source_value(base, value, context) or not cell.get("bbox") or mark_ink(image, cell["bbox"]) is None:
        return False
    raw = string_value(cell.get("text")).strip()
    if raw.casefold() == value.casefold():
        return True
    if base == "SIDE" and re.fullmatch(r"SIDE_1_0(?:_\d+)?", field):
        return {"1": "I", "0": "O"}.get(raw) == value
    return base == "SECTION" and bool(re.fullmatch(r"[68Oo]0?-\d{1,3}", raw) and "0" + raw[1:] == value)


def apply_improved_v2(records, current, grids, context):
    output, trace = apply_improved(records, current, grids, context)
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        for col, field in enumerate(names):
            if field not in output:
                continue
            base = _base_field(field)
            numeric = bool(_measurement_kind(field, context) or re.search(r"(?:^|_)(?:DIAM|DIAMETER)(?:_\d+)?$", field))
            if numeric:
                for row, index in rows.items():
                    cell = cells.get((row, col), {})
                    raw = string_value(cell.get("text")).strip()
                    before = string_value(output.at[index, field]).strip()
                    if (cell.get("bbox") and not cell.get("filled_by") and not cell.get("unresolved_arrow") and
                            field not in _links(output.loc[index])):
                        alternative = numeric_alternative(cell, before, image)
                        if alternative:
                            output.at[index, field] = alternative["value"]
                            trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                          "physical_col": col, "before": before, "after": alternative["value"],
                                          "rule": "numeric_field_supported_reread", "evidence": alternative})
                            continue
                    if (not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow") or
                            field in _links(output.loc[index]) or raw not in _AMBIGUOUS or before not in _AMBIGUOUS):
                        continue
                    evidence = horizontal_stroke(image, cell["bbox"])
                    value = "" if evidence["accepted"] else before
                    if value != before:
                        output.at[index, field] = value
                    trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                                  "before": before, "after": value, "rule": "horizontal_stroke_to_blank" if value != before else
                                  "mark_orientation_retained", "evidence": {"raw": raw, **evidence}})
            if base not in _STRUCTURAL:
                continue
            for source, index in sorted(rows.items()):
                cell = cells.get((source, col), {})
                value = string_value(output.at[index, field]).strip()
                if field in _links(output.loc[index]) or not _direct_source(field, base, cell, value, image, context):
                    continue
                path, bridges = stroke_path(source, col, rows, cells, image)
                allowed_sources = {source}
                for segment in path:
                    row, target = segment["row"], rows[segment["row"]]
                    links = _links(output.loc[target])
                    old_source = links.get(field)
                    if old_source is not None and str(old_source) not in {str(s) for s in allowed_sources}:
                        break
                    before = string_value(output.at[target, field]).strip()
                    if before != value or str(old_source) != str(source):
                        links[field] = source
                        output.at[target, field] = value
                        output.at[target, "_filled_from"] = json.dumps(links, ensure_ascii=False, sort_keys=True)
                        if "_filled" in output:
                            output.at[target, "_filled"] = ",".join(k for k in output if k in links)
                        trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                      "physical_col": col, "before": before, "after": value, "source_row": source,
                                      "rule": "connected_stroke_source", "evidence": {"path": path, "bridges": bridges}})
                    allowed_sources.add(row)
    _carry_links(current, output, trace)
    return output, trace

