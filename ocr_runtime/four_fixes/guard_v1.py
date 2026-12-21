import copy

import json

import re

from collections import Counter, defaultdict

from datetime import date

import cv2

import numpy as np

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _links, _measurement_kind

from ocr_pipeline.w8_rows.transfer_candidate_v13.tilted_arrows import _tilted_segment

_CIRCLED = str.maketrans({"⓪": "0", **{chr(0x2460 + n): str(n + 1) for n in range(9)}})


_MEASURE = re.compile(r"(?:^|_)(?:COUNT|SIZE|DEPTH|DISTANCE|DIST|LENGTH|WEIGHT|DENSITY)(?:_|$)")


_IDENTIFIER = re.compile(r"(?:TR|TRANSECT|PLOT|QUAD|SECTION|STATION)(?:_\d+)*")


_NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)?")


def _text(value):
    return string_value(value).strip()


def _numeric(field, context):
    field = field.upper()
    return bool(_measurement_kind(field, context) or _MEASURE.search(field) or _IDENTIFIER.fullmatch(field))


def _value(raw, field, context, numeric=False):
    raw = _text(raw)
    if not raw:
        return None
    if numeric or _numeric(field, context):
        normalized = raw.translate(_CIRCLED)
        return normalized if _NUMBER.fullmatch(normalized) else None
    if re.search(r"(?:^|_)DATE(?:_|$)", field.upper()):
        match = re.fullmatch(r"(\d{1,2})([/-])(\d{1,2})\2(\d{2}|\d{4})", raw)
        if not match:
            return None
        year = int(match[4]) + (2000 if len(match[4]) == 2 else 0)
        try:
            date(year, int(match[1]), int(match[3]))
        except ValueError:
            return None
        return raw
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*(?:[ -][A-Za-z][A-Za-z0-9]*)*", raw) and 2 <= len(raw) <= 32:
        return raw
    return None


def _gray(image):
    if image is None or not isinstance(image, np.ndarray):
        return None
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] in (3, 4):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    return None


def _bounds(cell, gray):
    box = cell.get("bbox") or []
    if gray is None or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    except (ValueError, TypeError, OverflowError):
        return None
    if min(x1, y1) < 0 or x2 > gray.shape[1] or y2 > gray.shape[0] or x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return x1, y1, x2, y2


def _ink(cell, gray):
    box = _bounds(cell, gray)
    if not box:
        return None
    x1, y1, x2, y2 = box
    h, w = y2 - y1, x2 - x1
    mx, my = max(3, round(.04 * w)), max(3, round(.10 * h))
    mask = gray[y1 + my:y2 - my, x1 + mx:x2 - mx] < 210
    ys, xs = np.nonzero(mask)
    if len(xs) < max(7, round(.20 * h)):
        return None
    iw, ih = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    if iw >= 2.5 * ih and ih <= .30 * h:
        return None
    return {"pixels": int(len(xs)), "width": iw, "height": ih, "cell_height": h}


def _boundary(gray, above, target):
    a, b = _bounds(above, gray), _bounds(target, gray)
    if not a or not b:
        return None
    left, right = max(a[0], b[0]), min(a[2], b[2])
    height = min(a[3] - a[1], b[3] - b[1])
    boundary = round((a[3] + b[1]) / 2)
    if right - left < 16 or abs(a[3] - b[1]) > .10 * height:
        return None
    margin = max(3, round(.05 * (right - left)))
    left, right = left + margin, right - margin
    top, bottom = max(0, boundary - round(.42 * height)), min(gray.shape[0], boundary + round(.42 * height))
    if right <= left or bottom <= top:
        return None
    ink = (gray[top:bottom, left:right] < 205).astype(np.uint8)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.55 * ink.shape[1]))), np.uint8))
    ink = cv2.subtract(ink, cv2.dilate(horizontal, np.ones((3, 1), np.uint8)))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((max(2, round(.09 * height)), 1), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    offset = boundary - top
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if (y <= offset - .15 * height and y + h >= offset + .15 * height and
                w <= max(.80 * height, .20 * (right - left)) and area >= .35 * height):
            return {"crosses": True, "width": w, "height": h, "pixels": area}
    return {"crosses": False}


def _observations(cell, field, context, numeric=False):
    evidence = cell.get("reading_evidence") or {}
    observations = []
    for reader in ("page", "cell", "row"):
        raw = _text(cell.get("text_" + reader))
        try:
            conf = float(cell.get("conf_" + reader) or 0)
        except (TypeError, ValueError):
            continue
        if reader == "row":
            detail = evidence.get("row_reread") or {}
            if detail.get("status") == "failed" or any(word in _text(detail.get("decision")) for word in ("cross", "insufficient", "missing_character")):
                continue
        if reader == "cell":
            detail = evidence.get("reread") or {}
            if any(word in _text(detail.get("decision")) for word in ("cross", "insufficient", "without_matching_ink")):
                continue
        value = _value(raw, field, context, numeric)
        if value is not None and .10 <= conf <= 1:
            observations.append({"reader": reader, "raw": raw, "value": value, "confidence": conf})
    return observations


def _agreed(observations):
    groups = defaultdict(list)
    for observation in observations:
        groups[observation["value"].casefold()].append(observation)
    candidates = []
    for group in groups.values():
        if len(group) < 2 or max(o["confidence"] for o in group) < .80:
            continue
        if any(o["reader"] == "page" and o["confidence"] >= .80 for o in observations if o not in group):
            continue
        candidates.append(group)
    if len(candidates) != 1:
        return None
    group = candidates[0]
    strongest = max(group, key=lambda o: o["confidence"])
    page = next((o for o in group if o["reader"] == "page"), None)
    return {"value": (page or strongest)["value"], "confidence": strongest["confidence"],
            "reader": strongest["reader"], "observations": group}


def _enclosure(cell, gray):
    box = _bounds(cell, gray)
    if not box:
        return None
    x1, y1, x2, y2 = box
    h, w = y2 - y1, x2 - x1
    mx, my = max(2, round(.02 * w)), max(2, round(.04 * h))
    crop = gray[y1 + my:y2 - my, x1 + mx:x2 - mx]
    for threshold in (180, 200, 220, 235):
        ink = (crop < threshold).astype(np.uint8)
        horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.65 * w))), np.uint8))
        ink = cv2.subtract(ink, cv2.dilate(horizontal, np.ones((3, 1), np.uint8)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        for i in range(1, count):
            x, y, cw, ch, area = map(int, stats[i])
            if (ch >= .65 * h and cw <= .16 * h and (x < .07 * w or x + cw > .93 * w)) or area < 3:
                ink[labels == i] = 0
        ys, xs = np.nonzero(ink)
        if not len(xs):
            continue
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if (ch < .45 * h or ch > 1.05 * h or not .45 <= cw / ch <= 1.75 or
                    area < .25 * cw * ch or xs.max() - x - cw > .25 * h):
                continue
            filled = np.zeros_like(ink)
            cv2.drawContours(filled, [contour], -1, 1, cv2.FILLED)
            interior = cv2.erode(filled, np.ones((max(3, round(.16 * ch)),) * 2, np.uint8))
            inside = int(np.count_nonzero(ink & interior))
            if inside < max(5, round(.025 * ch * ch)):
                continue
            return {"box": [x + x1 + mx, y + y1 + my, cw, ch], "area": round(area, 2),
                    "interior_ink": inside, "threshold": threshold}
        for contour in contours:
            if len(contour) < 5:
                continue
            (cx, cy), (a, b), angle = cv2.fitEllipse(contour)
            if (min(a, b) < .40 * h or max(a, b) > 1.10 * h or not .48 <= a / b <= 2.05 or
                    not 0 <= cx < ink.shape[1] or not 0 <= cy < ink.shape[0]):
                continue
            theta = np.deg2rad(angle)
            t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            dx, dy = .5 * a * np.cos(t), .5 * b * np.sin(t)
            px = np.rint(cx + dx * np.cos(theta) - dy * np.sin(theta)).astype(int)
            py = np.rint(cy + dx * np.sin(theta) + dy * np.cos(theta)).astype(int)
            visible = (px >= 1) & (px < ink.shape[1] - 1) & (py >= 1) & (py < ink.shape[0] - 1)
            if visible.sum() < 42:
                continue
            dilated = cv2.dilate(ink, np.ones((3, 3), np.uint8))
            hits = np.zeros(64, dtype=bool)
            hits[visible] = dilated[py[visible], px[visible]] > 0
            if hits.sum() < .72 * visible.sum() or sum(
                    hits[i:i+16].sum() >= .50 * max(1, visible[i:i+16].sum()) and visible[i:i+16].sum() >= 5
                    for i in range(0, 64, 16)) < 3:
                continue
            inner = np.zeros_like(ink)
            cv2.ellipse(inner, ((cx, cy), (a * .52, b * .52), angle), 1, cv2.FILLED)
            inside = int(np.count_nonzero(ink & inner))
            if inside < max(5, round(.025 * min(a, b) ** 2)):
                continue
            return {"ellipse": [round(cx + x1 + mx, 1), round(cy + y1 + my, 1), round(a, 1), round(b, 1), round(angle, 1)],
                    "arc_coverage": round(float(hits.sum() / visible.sum()), 3), "interior_ink": inside, "threshold": threshold}
    return None


def _circled_agreement(cell, gray, field):
    if not re.search(r"(?:^|_)COUNT(?:_|$)", field.upper()):
        return None
    readings = []
    for reader in ("page", "cell", "row"):
        literal = _text(cell.get("text_" + reader))
        raw = re.sub(r"\s+", "", literal)
        try:
            confidence = float(cell.get("conf_" + reader) or 0)
        except (TypeError, ValueError):
            continue
        if not .10 <= confidence <= 1:
            continue
        match = re.fullmatch(r"[1IilHhTt|+]*\((\d{1,3})\)?", raw)
        tally = re.fullmatch(r"[1IilHhTt|+]+\s+(\d{1,3})\)?", literal)
        if match:
            readings.append({"reader": reader, "raw": raw, "value": match[1], "confidence": confidence, "ring_text": True})
        elif tally:
            readings.append({"reader": reader, "raw": literal, "value": tally[1], "confidence": confidence, "ring_text": False})
        elif re.fullmatch(r"\d{1,3}", raw):
            readings.append({"reader": reader, "raw": raw, "value": raw, "confidence": confidence, "ring_text": False})
    options = []
    for reading in readings:
        if not reading["ring_text"] or reading["confidence"] < .50:
            continue
        matches = [r for r in readings if r["value"] == reading["value"]]
        if len(matches) < 2:
            continue
        if any(r["confidence"] >= .80 and r["value"] != reading["value"] and not r["ring_text"] for r in readings):
            continue
        options.append((reading, matches))
    if len({r["value"] for r, _ in options}) != 1:
        return None
    enclosure = _enclosure(cell, gray)
    if not enclosure:
        return None
    reading, matches = options[0]
    return {"value": reading["value"], "confidence": reading["confidence"], "reader": reading["reader"],
            "observations": matches, "enclosure": enclosure}


def _numeric_read(observations):
    agreed = _agreed(observations)
    if agreed:
        return agreed
    if len(observations) == 1:
        obs = observations[0]
        value, confidence = obs["value"], obs["confidence"]
        if confidence >= .95 or value == "1" and confidence >= .90 or any(c in "0689" for c in value) and confidence >= .85:
            return {"value": value, "confidence": confidence, "reader": obs["reader"], "observations": [obs]}
    return None


def _numeric_column(field, context, cells, col):
    if _numeric(field, context):
        return True
    if not re.fullmatch(r"COL_\d+", field.upper()):
        return False
    first = min((r for r, _ in cells), default=0)
    header = cells.get((first, col), {})
    if float(header.get("conf_page") or 0) >= .85 and _numeric(_text(header.get("text_page")).upper(), context):
        return True
    readings = [_text(c.get("text_page")) for (r, k), c in cells.items()
                if k == col and r > first and not c.get("filled_by") and _text(c.get("text_page"))]
    return len(readings) >= 4 and sum(bool(_NUMBER.fullmatch(v.translate(_CIRCLED))) for v in readings) >= .90 * len(readings)


def _digit_shape(gray, cell):
    box = _bounds(cell, gray)
    if not box:
        return None
    x1, y1, x2, y2 = box
    h, w = y2 - y1, x2 - x1
    mx, my = max(3, round(.04 * w)), max(3, round(.10 * h))
    crop = gray[y1 + my:y2 - my, x1 + mx:x2 - mx]
    ink = (crop < 205).astype(np.uint8)
    ys, xs = np.nonzero(ink)
    if not len(xs):
        return None
    top, bottom = int(ys.min() + my), int(ys.max() + my)
    width, height = int(xs.max() - xs.min() + 1), bottom - top + 1
    separate = (.14 * h <= top and bottom <= .86 * h and .35 * h <= height <= .72 * h and width <= .40 * h)
    loops = 0
    for level in (185, 205, 220):
        mask = (crop < level).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        padded = np.pad(mask, 2)
        count, _, stats, _ = cv2.connectedComponentsWithStats(1 - padded)
        holes = 0
        for i in range(1, count):
            x, y, cw, ch, area = map(int, stats[i])
            if (x > 0 and y > 0 and x + cw < padded.shape[1] and y + ch < padded.shape[0]
                    and area >= max(5, .010 * h * h) and .30 <= cw / ch <= 3):
                holes += 1
        loops = max(loops, holes)
    return {"separate_narrow_glyph": bool(separate), "closed_loops": loops, "width": width, "height": height}


def _can_protect(gray, cells, row, col, read):
    target = cells.get((row, col), {})
    ink = _ink(target, gray)
    if not ink or target.get("split") or target.get("frame_only_blank"):
        return None
    if ink["height"] >= .78 * ink["cell_height"] and ink["width"] <= .30 * ink["cell_height"]:
        return None
    bridge = _boundary(gray, cells.get((row - 1, col), {}), target)
    if bridge is None or bridge["crosses"]:
        return None
    shape = _digit_shape(gray, target)
    single = len(read["observations"]) == 1
    loops = bool(shape and shape["closed_loops"] and any(c in "0689" for c in read["value"]))
    if single and (read["value"] == "1" and not (shape and shape["separate_narrow_glyph"]) or
                   read["confidence"] < .95 and read["value"] != "1" and not loops):
        return None
    segment = _tilted_segment(gray, target["bbox"])
    if segment and segment["kind"] == "head" and not loops:
        return None
    return {"ink": ink, "boundary": bridge, "digit_shape": shape, "target_head": bool(segment and segment["kind"] == "head"),
            "read": read}


def _mapping(raw):
    try:
        value = json.loads(_text(raw) or "{}")
    except (ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _set_mapping(frame, index, column, value):
    if column in frame:
        frame.at[index, column] = json.dumps(value, ensure_ascii=False, sort_keys=True)


def _direct(frame, index, field, value, confidence):
    links = _links(frame.loc[index])
    links.pop(field, None)
    _set_mapping(frame, index, "_filled_from", links)
    if "_filled" in frame:
        frame.at[index, "_filled"] = ",".join(str(c) for c in frame.columns if c in links)
    frame.at[index, field] = value
    for column, new in (("_raw", value), ("_states", "accepted"), ("_confs", confidence)):
        if column in frame:
            mapping = _mapping(frame.at[index, column])
            if mapping is not None:
                mapping[field] = new
                _set_mapping(frame, index, column, mapping)


def _indices(frame):
    groups = defaultdict(list)
    for index, record in frame.iterrows():
        try:
            key = _text(record.get("_page")), _text(record.get("_table")), int(record.get("_row"))
        except (TypeError, ValueError, OverflowError):
            continue
        groups[key].append(index)
    return {key: indices[0] for key, indices in groups.items() if len(indices) == 1}


def _tables(grids):
    return {key: (_gray(payload.get("table_image")),
                  {(c["row"], c["col"]): c for c in payload["grid"].get("cells", [])})
            for key, payload in grids.items()}


def _unique_cells(physical):
    counts = Counter((c["page"], c["table"], c["row"], c.get("field")) for c in physical)
    for i, c in enumerate(physical):
        key = c["page"], c["table"], c["row"], c.get("field")
        if c.get("field") and counts[key] == 1:
            yield i, c


def prepare(frame, physical, grids, arrows, context, enabled):
    if not ({"agreement", "numeric"} & set(enabled)):
        return frame, physical, grids, arrows, []
    output, physical_out = frame.copy(), copy.deepcopy(physical)
    grids_out = {key: {**payload, "grid": {**payload["grid"], "cells": [dict(c) for c in payload["grid"]["cells"]]}}
                 for key, payload in grids.items()}
    arrows_out = copy.deepcopy(arrows)
    tables, indices, trace = _tables(grids_out), _indices(output), []
    for pi, entry in _unique_cells(physical_out):
        key, row, col, field = (entry["page"], entry["table"]), entry["row"], entry["col"], entry["field"]
        index = indices.get((*key, row))
        if key not in tables or index is None or field not in output:
            continue
        gray, cells = tables[key]
        cell = cells.get((row, col), {})
        if not cell or cell.get("frame_only_blank") or cell.get("split"):
            continue
        numeric = _numeric_column(field, context, cells, col)
        observations = _observations(cell, field, context, numeric)
        agreed = (_agreed(observations) or _circled_agreement(cell, gray, field)) if "agreement" in enabled else None
        linked = field in _links(output.loc[index])
        if linked or cell.get("filled_by") or cell.get("unresolved_arrow"):
            if "numeric" not in enabled or not numeric:
                continue
            read = _numeric_read(observations) or _circled_agreement(cell, gray, field)
            proof = _can_protect(gray, cells, row, col, read) if read else None
            if not proof:
                continue
            decision = "retain_written_number"
        else:
            if not agreed or not _ink(cell, gray):
                continue
            read, proof, decision = agreed, None, "use_agreeing_readings"
        value, confidence = read["value"], read["confidence"]
        before, old_conf = _text(output.at[index, field]), float(cell.get("conf") or 0)
        old_text = _text(cell.get("text"))
        if not linked and not cell.get("filled_by") and not cell.get("unresolved_arrow") and before == value and old_text == value and old_conf >= confidence:
            continue
        event = {"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                 "rule": decision, "before": before, "after": value, "old_grid_text": old_text,
                 "old_grid_confidence": old_conf, "reading": read, "proof": proof}
        trace.append(event)
        _direct(output, index, field, value, confidence)
        cell["text"], cell["conf"], cell["source"] = value, confidence, read["reader"] + "_guard"
        cell["four_fixes_guard"] = event
        if linked or cell.get("filled_by") or cell.get("unresolved_arrow"):
            for name in ("filled_by", "filled_from_row", "source_recognition_confidence", "propagation_confidence",
                         "propagation_review_required", "unresolved_arrow", "text_before_arrow"):
                cell.pop(name, None)
            entry.update(value=value, value_present=True, state="read", source_row=None, source_col=None,
                         source_panel=None, source_value=None)
            for arrow in arrows_out.get(key, {}).get("decisions", []):
                if (arrow.get("row"), arrow.get("col")) == (row, col):
                    arrow.pop("filled_value", None)
                    arrow.pop("source_row", None)
                    arrow.update(text=value, state="value", protection_reason=decision)
            if key in arrows_out:
                arrows_out[key]["n_filled"] = sum("filled_value" in a for a in arrows_out[key].get("decisions", []))
        else:
            entry.update(value=value, value_present=True, state="read")
    return output, physical_out, grids_out, arrows_out, trace


def finish(frame, physical, grids, context, enabled):
    if not ({"agreement", "numeric"} & set(enabled)):
        return frame, []
    output, trace = frame.copy(), []
    tables, indices = _tables(grids), _indices(output)
    for _, entry in _unique_cells(physical):
        key, row, col, field = (entry["page"], entry["table"]), entry["row"], entry["col"], entry["field"]
        index = indices.get((*key, row))
        if key not in tables or index is None or field not in output:
            continue
        gray, cells = tables[key]
        cell = cells.get((row, col), {})
        if not cell or cell.get("frame_only_blank") or cell.get("split"):
            continue
        before = _text(output.at[index, field])
        linked = field in _links(output.loc[index])
        numeric = _numeric_column(field, context, cells, col)
        observations = _observations(cell, field, context, numeric)
        if linked and "numeric" in enabled and numeric:
            read = _numeric_read(observations) or _circled_agreement(cell, gray, field)
            proof = _can_protect(gray, cells, row, col, read) if read else None
            if not proof:
                continue
            rule = "retain_written_number"
        elif not linked and not before and "agreement" in enabled:
            read = _agreed(observations) or _circled_agreement(cell, gray, field)
            if not read or not _ink(cell, gray):
                continue
            proof, rule = None, "restore_agreeing_readings"
        else:
            continue
        _direct(output, index, field, read["value"], read["confidence"])
        trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                      "rule": rule, "before": before, "after": read["value"], "reading": read, "proof": proof})
    return output, trace

