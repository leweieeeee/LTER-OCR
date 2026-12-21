import re

import cv2

import numpy as np

from .current_ink import ink_evidence

from .current_survey_policies import confirmed_dash, strokes

_DASH_FIELDS = {"DIR1", "DIR2", "NEW"}


_ARROWLIKE = {"1", "I", "i", "l", "|", "!", "j", "J", "v", "V", "∨", "√", "✓", "-", "_", "'"}


_DASH_TOKENS = {"-", "–", "—", "−"}


_ZERO_TOKENS = {"8", "O", "o", "D", "d"}


_STRUCTURAL_ZERO_FIELDS = {"TRANSECT", "TABLE_TRANSECT", "TRANSECT_CARP", "TRANSECT_MOHK"}


_SLASHED_ZERO_FIELDS = {"F_1M", "FRONDS_1M", "FRONDS_SFC", "WET_WT"}


def _clean_text(value):
    return str(value or "").strip()


def _gray(image):
    if image is None:
        return None
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return None


def _cell_crop(table_image, cell):
    gray = _gray(table_image)
    bbox = cell.get("bbox") or []
    if gray is None or len(bbox) != 4:
        return None, None
    try:
        x1, y1, x2, y2 = (int(round(float(value))) for value in bbox)
    except (TypeError, ValueError):
        return None, None
    x1, x2 = max(0, x1), min(gray.shape[1], x2)
    y1, y2 = max(0, y1), min(gray.shape[0], y2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None, None
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return None, None
    return crop, (x1, y1, x2, y2)


def _record_id(cell, field, context):
    page = cell.get("page", context.get("page", "?"))
    table = cell.get("table", context.get("table", "?"))
    row = cell.get("row", context.get("row", "?"))
    col = cell.get("col", context.get("col", "?"))
    return f"cell:{page}/{table}/r{row}c{col}/{field}"


def _overlapping_runs(cell, arrow_traces):
    bbox = cell.get("bbox") or []
    if len(bbox) != 4:
        return []
    try:
        _, top, _, bottom = (float(value) for value in bbox)
        col = int(cell.get("col"))
    except (TypeError, ValueError):
        return []
    matches = []
    for index, run in enumerate(arrow_traces or []):
        try:
            run_col = int(run.get("col"))
            start, end = float(run.get("y1")), float(run.get("y2"))
        except (TypeError, ValueError):
            continue
        if run_col == col and min(bottom, end) > max(top, start):
            matches.append((index, run))
    return matches


def _evidence_id(cell, field, context, runs=()):
    ids = [_record_id(cell, field, context)]
    for index, run in runs:
        ids.append(f"w6-run:col{run.get('col')}:y{run.get('y1')}-{run.get('y2')}:n{index}")
    return ids


def _continues_across_cell(table_image, bbox, shape):
    if table_image is None or bbox is None or not shape:
        return False
    x1, y1, x2, y2 = bbox
    width, height = x2 - x1, y2 - y1
    local_mark_x = float(shape.get("x", shape.get("x_center_fraction", .5) * width - shape.get("width", 0) / 2))
    local_mark_width = float(shape.get("width", 0))
    edge_gap = min(local_mark_x, width - local_mark_x - local_mark_width)
    if edge_gap > width * .16:
        return False
    center_x = x1 + shape["x_center_fraction"] * width
    center_y = y1 + shape["y_center_fraction"] * height
    gray = _gray(table_image)
    left = max(0, int(x1 - width * .8))
    right = min(gray.shape[1], int(x2 + width * .8))
    top = max(0, int(center_y - height * .18))
    bottom = min(gray.shape[0], int(center_y + height * .18) + 1)
    strip = gray[top:bottom, left:right]
    if strip.size == 0:
        return False
    small = min(strip.shape[:2])
    block = min(31, small - 1)
    if block % 2 == 0:
        block -= 1
    if block < 3:
        return False
    mask = cv2.adaptiveThreshold(strip, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, 5)
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, max(6, int(width * .12)),
                            minLineLength=max(8, int(width * .35)), maxLineGap=max(5, int(width * .12)))
    if lines is not None:
        for ax, ay, bx, by in lines.reshape(-1, 4):
            dx, dy = abs(bx - ax), abs(by - ay)
            if dx < width * .35 or dy > dx * .22 or ax == bx:
                continue
            local_x = center_x - left
            if min(ax, bx) <= local_x <= max(ax, bx):
                local_y = ay + (by - ay) * (local_x - ax) / (bx - ax)
                extends_past_cell = (min(ax, bx) + left < x1 - max(3, width * .035) or
                                     max(ax, bx) + left > x2 + max(3, width * .035))
                if (extends_past_cell and
                        abs(local_y - (center_y - top)) <= max(4, height * .1)):
                    return True
    slope = float(shape.get("principal_slope", 0))
    radius = max(2, int(shape.get("height", height) * .2))
    for side in (-1, 1):
        if side < 0:
            outside_start = max(0, int(x1 - width * .32))
            outside_end = max(0, int(x1 - 3))
        else:
            outside_start = min(gray.shape[1], int(x2 + 3))
            outside_end = min(gray.shape[1], int(x2 + width * .32))
        if outside_end - outside_start < max(6, int(width * .08)):
            continue
        columns = []
        for global_x in range(outside_start, outside_end):
            predicted_y = center_y + slope * (global_x - center_x)
            y_low = max(0, int(predicted_y - radius))
            y_high = min(gray.shape[0], int(predicted_y + radius + 1))
            if y_high <= y_low:
                columns.append(False)
                continue
            pixel_strip = gray[y_low:y_high, global_x:global_x + 1]
            dark_pixel = bool(np.any(pixel_strip < 185))
            columns.append(dark_pixel)
        run = current = 0
        for present in columns:
            current = current + 1 if present else 0
            run = max(run, current)
        if run >= max(6, int(width * .18)):
            return True
    return False


def _dash_evidence(table_image, cell, crop, bbox):
    evidence = strokes(crop)
    shape = evidence.get("shape") or {}
    width, height = int(evidence.get("image_width", 0)), int(evidence.get("image_height", 0))
    curved_shape = _horizontal_dash_shape(crop)
    if curved_shape:
        shape = curved_shape
        evidence["shape"] = shape
        evidence["isolated_horizontal_mark"] = True
        evidence["curved_skew_horizontal_shape"] = True
    if not evidence.get("isolated_horizontal_mark") or not shape:
        return False, evidence
    evidence["continuation_checked"] = True
    evidence["continues_across_cell"] = _continues_across_cell(table_image, bbox, shape)
    accepted = confirmed_dash(evidence)
    if curved_shape and not accepted:
        accepted = bool(not evidence["continues_across_cell"] and
                        shape["width"] <= width * .88 and
                        .12 <= shape["x_center_fraction"] <= .88 and
                        .1 <= shape["y_center_fraction"] <= .9)
    return accepted, evidence


def _horizontal_dash_shape(crop):
    clean = _ink_mask(crop)
    if clean is None:
        return None
    height, width = clean.shape
    count, labels, stats, centers = cv2.connectedComponentsWithStats(clean)
    components = [(index, stats[index]) for index in range(1, count)
                  if stats[index, cv2.CC_STAT_AREA] >= 5]
    if not components:
        return None
    index, (x, y, mark_width, mark_height, area) = max(components, key=lambda item: item[1][cv2.CC_STAT_AREA])
    minor = sum(int(component[1][cv2.CC_STAT_AREA]) for component in components if component[0] != index)
    if minor > max(18, area * .14):
        return None
    if (mark_width < width * .18 or mark_height > height * .34 or
            mark_width / max(mark_height, 1) < 2.05 or mark_width > width * .88):
        return None
    center_x = (x + mark_width / 2) / max(width, 1)
    center_y = (y + mark_height / 2) / max(height, 1)
    if not .12 <= center_x <= .88 or not .1 <= center_y <= .9:
        return None
    points = np.column_stack(np.where(labels[y:y + mark_height, x:x + mark_width] == index))
    if len(points) < 6:
        return None
    coordinates = points[:, ::-1].astype(np.float32)
    covariance = np.cov(coordinates, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])) % 180)
    horizontal_angle = min(angle, 180 - angle)
    if horizontal_angle > 35:
        return None
    density = float(area) / max(mark_width * mark_height, 1)
    if not .08 <= density <= .82:
        return None
    return {"x": int(x), "y": int(y), "width": int(mark_width), "height": int(mark_height), "area": int(area),
            "x_center_fraction": round(float(center_x), 3),
            "y_center_fraction": round(float(center_y), 3),
            "principal_angle_degrees": round(horizontal_angle, 2),
            "principal_slope": round(float(np.tan(np.radians(angle))), 4),
            "secondary_component_area": int(minor)}


def _field_allows_dash(field, role, context, cell=None):
    name = str(field or "").upper()
    if name == "C_P_T":
        return False
    if context.get("dash_eligible") is True:
        return True
    if context.get("dash_eligible") is False:
        return False
    if (name in {"ENF", "MEAN_F"} and
            context.get("combined_transect_side_layout_verified") is True):
        return (cell or {}).get("col") == 6
    return str(role or "").lower() in {"int", "integer", "decimal", "numeric", "measurement"} or name in _DASH_FIELDS


def _field_allows_zero(field, role, context):
    declared = (context or {}).get("zero_eligible_fields")
    if isinstance(declared, (list, tuple, set)):
        return str(field or "").upper() in {str(value).upper() for value in declared}
    explicit = (context or {}).get("zero_eligible")
    if isinstance(explicit, bool):
        return explicit
    if str(field or "").upper() in _STRUCTURAL_ZERO_FIELDS:
        return False
    return str(role or "").lower() in {"int", "integer", "decimal", "numeric", "measurement"}


def _ink_mask(crop, threshold_constant=5):
    h, w = crop.shape
    block = max(15, min(31, (min(h, w) // 2) * 2 + 1))
    if block >= min(h, w):
        block = min(h, w) - 1
        if block % 2 == 0:
            block -= 1
    if block < 3:
        return None
    mask = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, threshold_constant)
    h_kernel = np.ones((1, max(5, int(w * .76))), np.uint8)
    v_kernel = np.ones((max(5, int(h * .76)), 1), np.uint8)
    h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, v_kernel)
    frame = cv2.bitwise_or(h_lines, v_lines)
    clean = cv2.bitwise_and(mask, cv2.bitwise_not(frame))
    margin_x, margin_y = max(1, int(w * .06)), max(1, int(h * .06))
    clean[:margin_y] = 0
    clean[-margin_y:] = 0
    clean[:, :margin_x] = 0
    clean[:, -margin_x:] = 0
    return clean


def _shaft_ink_mask(crop, threshold_constant=5):
    h, w = crop.shape
    block = max(15, min(31, (min(h, w) // 2) * 2 + 1))
    if block >= min(h, w):
        block = min(h, w) - 1
        if block % 2 == 0:
            block -= 1
    if block < 3:
        return None
    mask = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, threshold_constant)
    h_kernel = np.ones((1, max(5, int(w * .76))), np.uint8)
    h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_kernel)
    clean = cv2.bitwise_and(mask, cv2.bitwise_not(h_lines))
    margin_x, margin_y = max(1, int(w * .06)), max(1, int(h * .06))
    clean[:margin_y] = 0
    clean[-margin_y:] = 0
    clean[:, :margin_x] = 0
    clean[:, -margin_x:] = 0
    return clean


def _down_arrow_geometry(crop, threshold_constant=5):
    for clean in (_ink_mask(crop, threshold_constant), _shaft_ink_mask(crop, threshold_constant)):
        geometry = _down_arrow_from_mask(clean)
        if geometry:
            return geometry
    return None


def _down_arrow_from_mask(clean):
    if clean is None:
        return None
    h, w = clean.shape
    minimum = min(h, w)
    lines = cv2.HoughLinesP(clean, 1, np.pi / 180, max(3, int(minimum * .05)),
                            minLineLength=max(4, int(minimum * .08)), maxLineGap=max(2, int(minimum * .06)))
    if lines is None:
        return None
    segments = [tuple(int(value) for value in line) for line in lines.reshape(-1, 4)]
    verticals = []
    for x1, y1, x2, y2 in segments:
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if dy < max(8, h * .2) or dx > max(3, w * .04):
            continue
        verticals.append({"x": (x1 + x2) / 2, "top": min(y1, y2), "bottom": max(y1, y2)})
    merged = []
    for shaft in sorted(verticals, key=lambda item: (item["x"], item["top"])):
        match = next((item for item in merged if abs(item["x"] - shaft["x"]) <= max(3, w * .04)
                      and max(item["top"], shaft["top"]) <= min(item["bottom"], shaft["bottom"]) + h * .08), None)
        if match is None:
            merged.append(dict(shaft))
        else:
            match["x"] = (match["x"] + shaft["x"]) / 2
            match["top"] = min(match["top"], shaft["top"])
            match["bottom"] = max(match["bottom"], shaft["bottom"])
    arms = []
    for x1, y1, x2, y2 in segments:
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        length = float(np.hypot(dx, dy))
        if (dx < max(3, w * .025) or dy < max(3, h * .05) or
                length < max(4, h * .07) or length > h * .4 or
                not .35 <= dy / max(dx, 1) <= 2.5):
            continue
        arms.append(((x1, y1), (x2, y2), length))
    matches = []
    x_tolerance, y_tolerance = max(3, w * .08), max(4, h * .1)
    for shaft in merged:
        if shaft["bottom"] - shaft["top"] < h * .2:
            continue
        near = []
        for arm_index, (point_a, point_b, length) in enumerate(arms):
            for tip, free in ((point_a, point_b), (point_b, point_a)):
                if (abs(tip[0] - shaft["x"]) <= x_tolerance and
                        abs(tip[1] - shaft["bottom"]) <= y_tolerance and
                        free[1] <= tip[1] - max(2, h * .04) and
                        max(2, w * .025) <= abs(free[0] - shaft["x"]) <= w * .25):
                    side = -1 if free[0] < shaft["x"] else 1
                    near.append({"index": arm_index, "side": side, "tip": tip, "free": free, "length": length})
        for left in (item for item in near if item["side"] < 0):
            for right in (item for item in near if item["side"] > 0 and item["index"] != left["index"]):
                tip_y = (left["tip"][1] + right["tip"][1]) / 2
                if (abs(left["tip"][0] - right["tip"][0]) > x_tolerance or
                        abs(left["tip"][1] - right["tip"][1]) > y_tolerance or
                        abs(shaft["bottom"] - tip_y) > y_tolerance or
                        shaft["top"] > tip_y - h * .2 or not .35 * h <= tip_y <= .95 * h):
                    continue
                score = (abs(left["tip"][0] - right["tip"][0]) + abs(left["tip"][1] - right["tip"][1]) +
                         abs(shaft["bottom"] - tip_y))
                matches.append((score, shaft, left, right, tip_y))
    if not matches:
        return None
    _, shaft, left, right, tip_y = min(matches, key=lambda item: item[0])
    return {"shaft": [int(round(shaft["x"])), int(round(shaft["top"])), int(round(shaft["bottom"]))],
            "arms": [[list(left["tip"]), list(left["free"])], [list(right["tip"]), list(right["free"])]],
            "tip_y": int(round(tip_y))}


def _slashed_zero_core(crop):
    clean = _ink_mask(crop)
    if clean is None or cv2.countNonZero(clean) < 16:
        return False, {}
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    h, w = clean.shape
    components = [(index, stats[index]) for index in range(1, count)
                  if stats[index, cv2.CC_STAT_AREA] >= 8]
    if not components:
        return False, {}
    index, (x, y, width, height, area) = max(components, key=lambda item: item[1][cv2.CC_STAT_AREA])
    if width < w * .12 or height < h * .28 or height > h * .96 or width > w * .78:
        return False, {"component_area": int(area)}
    component_mask = np.where(labels == index, 255, 0).astype(np.uint8)
    component_crop = component_mask[y:y + height, x:x + width]
    background = cv2.bitwise_not(component_crop)
    hole_count, hole_labels, hole_stats, hole_centers = cv2.connectedComponentsWithStats(background)
    holes = []
    for hole in range(1, hole_count):
        hx, hy, hw, hh, area = hole_stats[hole]
        if area >= max(6, int(width * height * .025)) and hx > 0 and hy > 0 and hx + hw < width and hy + hh < height:
            holes.append((int(area), float(hole_centers[hole][0]), float(hole_centers[hole][1])))
    structure_supported = False
    if len(holes) >= 2:
        first, second = sorted(holes, reverse=True)[:2]
        dx, dy = abs(first[1] - second[1]), abs(first[2] - second[2])
        structure_supported = (dx >= min(width, height) * .12 and dy >= min(width, height) * .1 and
                               dx >= dy * .35)
    elif len(holes) == 1:
        center_y = holes[0][2] / max(height, 1)
        structure_supported = .36 <= center_y <= .66
    if not structure_supported:
        return False, {"component_area": int(area), "component_width": int(width),
                       "component_height": int(height), "enclosed_holes": len(holes)}
    lines = cv2.HoughLinesP(component_crop, 1, np.pi / 180,
                            threshold=max(5, int(min(width, height) * .22)),
                            minLineLength=max(6, int(min(width, height) * .38)),
                            maxLineGap=max(2, int(min(width, height) * .12))
                            )
    if lines is None:
        return False, {"component_area": int(area), "component_width": int(width), "component_height": int(height)}
    center_x, center_y = width / 2, height / 2
    minimum = min(width, height)
    hole_axis = None
    if len(holes) >= 2:
        first, second = sorted(holes, reverse=True)[:2]
        hole_axis = float(np.degrees(np.arctan2(second[2] - first[2], second[1] - first[1])) % 180)
    for ax, ay, bx, by in lines.reshape(-1, 4):
        dx, dy = abs(bx - ax), abs(by - ay)
        length = float(np.hypot(dx, dy))
        if length < minimum * .72 or dx < minimum * .2 or dy < minimum * .18:
            continue
        if len(holes) >= 2 and min(dx, dy) < max(5, minimum * .28):
            continue
        if abs(bx - ax) < 1:
            continue
        distance = abs((by - ay) * center_x - (bx - ax) * center_y + bx * ay - by * ax) / max(length, 1)
        angle = float(np.degrees(np.arctan2(by - ay, bx - ax)) % 180)
        if hole_axis is not None:
            angle_gap = abs(angle - hole_axis)
            angle_gap = min(angle_gap, 180 - angle_gap)
            if angle_gap < 35:
                continue
        if minimum * .05 <= distance <= minimum * (.16 if len(holes) >= 2 else .18):
            return True, {"component_area": int(area), "component_width": int(width),
                          "component_height": int(height), "slash_length": round(length, 2),
                          "center_distance": round(distance, 2), "enclosed_holes": len(holes),
                          "hole_axis_angle": round(hole_axis, 2) if hole_axis is not None else None,
                          "slash_angle": round(angle, 2)}
    return False, {"component_area": int(area), "component_width": int(width),
                   "component_height": int(height), "enclosed_holes": len(holes)}


def _slashed_zero_loop(crop):
    clean = _ink_mask(crop)
    if clean is None:
        return False, {}
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    if count <= 1:
        return False, {}
    index = max(range(1, count), key=lambda value: stats[value, cv2.CC_STAT_AREA])
    x, y, width, height, area = [int(value) for value in stats[index]]
    minimum = min(width, height)
    aspect = width / max(height, 1)
    if area < 16 or not .5 <= aspect <= 1.5:
        return False, {"component_area": area, "component_width": width,
                       "component_height": height, "zero_method": "slash_loop_shape_rejected"}
    component = np.where(labels[y:y + height, x:x + width] == index, 255, 0).astype(np.uint8)
    lines = cv2.HoughLinesP(component, 1, np.pi / 180,
                            threshold=max(4, int(minimum * .14)),
                            minLineLength=max(7, int(minimum * .45)),
                            maxLineGap=max(2, int(minimum * .18)))
    if lines is None:
        return False, {"component_area": area, "component_width": width,
                       "component_height": height, "zero_method": "slash_loop_no_crossing_line"}
    candidates = []
    for ax, ay, bx, by in lines.reshape(-1, 4):
        dx, dy = abs(int(bx) - int(ax)), abs(int(by) - int(ay))
        length = float(np.hypot(dx, dy))
        angle = float(np.degrees(np.arctan2(int(by) - int(ay), int(bx) - int(ax))) % 180)
        if (min(dx, dy) < minimum * .16 or length < minimum * .55 or
                not 25 <= angle <= 155):
            continue
        distance = abs((by - ay) * (width / 2) - (bx - ax) * (height / 2) + bx * ay - by * ax) / max(length, 1)
        if distance > minimum * .2:
            continue
        for thickness in (1, 2, 3, 4, 5):
            residual = component.copy()
            cv2.line(residual, (int(ax), int(ay)), (int(bx), int(by)), 0, thickness)
            for size in (3, 5, 7, 9, 11):
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
                closed = cv2.morphologyEx(residual, cv2.MORPH_CLOSE, kernel)
                hole_count, _, hole_stats, hole_centers = cv2.connectedComponentsWithStats(cv2.bitwise_not(closed))
                for hole in range(1, hole_count):
                    hx, hy, hw, hh, hole_area = hole_stats[hole]
                    if (hx <= 0 or hy <= 0 or hx + hw >= width or hy + hh >= height or
                            hole_area < max(6, int(width * height * .02))):
                        continue
                    center_gap = float(np.hypot(hole_centers[hole][0] - width / 2,
                                                hole_centers[hole][1] - height / 2)) / max(minimum, 1)
                    area_ratio = float(hole_area) / max(width * height, 1)
                    hole_aspect = hw / max(hh, 1)
                    if center_gap > .24 or not .035 <= area_ratio <= .42 or not .4 <= hole_aspect <= 2.2:
                        continue
                    score = distance / max(minimum, 1) + center_gap + abs(1 - aspect) * .2 + size * .002
                    candidates.append((score, {"component_area": area, "component_width": width,
                                               "component_height": height, "enclosed_holes": 0,
                                               "slash_length": round(length, 2),
                                               "center_distance": round(distance, 2),
                                               "slash_angle": round(angle, 2),
                                               "loop_center_gap": round(center_gap, 3),
                                               "loop_area_ratio": round(area_ratio, 3),
                                               "loop_aspect": round(hole_aspect, 3),
                                               "slash_removal_width": thickness,
                                               "loop_close_kernel": size,
                                               "zero_method": "slash_removed_oval_loop"}))
    return (True, min(candidates, key=lambda item: item[0])[1]) if candidates else (False, {})


def _slashed_zero(crop):
    detected, features = _slashed_zero_core(crop)
    if detected:
        return True, features
    loop, loop_features = _slashed_zero_loop(crop)
    return (True, loop_features) if loop else (False, features or loop_features)


def _hooked_oval_zero(crop):
    clean = _ink_mask(crop)
    if clean is None or cv2.countNonZero(clean) < 32:
        return False, {}
    h, w = clean.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    if count <= 1:
        return False, {}
    index = max(range(1, count), key=lambda value: stats[value, cv2.CC_STAT_AREA])
    x, y, width, height, area = [int(value) for value in stats[index]]
    other_area = sum(int(stats[value, cv2.CC_STAT_AREA]) for value in range(1, count)
                     if value != index and stats[value, cv2.CC_STAT_AREA] >= 3)
    if (area < max(40, int(h * w * .04)) or other_area > max(12, area * .04) or
            not .18 <= width / max(w, 1) <= .5 or
            not .55 <= height / max(h, 1) <= .9 or
            x < w * .1 or x + width > w * .9):
        return False, {"component_area": area, "component_width": width,
                       "component_height": height, "other_component_area": other_area}
    component = np.where(labels[y:y + height, x:x + width] == index, 255, 0).astype(np.uint8)
    hole_count, _, hole_stats, hole_centers = cv2.connectedComponentsWithStats(cv2.bitwise_not(component))
    holes = []
    minimum_hole_area = max(20, int(width * height * .08))
    for hole in range(1, hole_count):
        hx, hy, hw, hh, hole_area = [int(value) for value in hole_stats[hole]]
        if (hole_area >= minimum_hole_area and hx > 0 and hy > 0 and
                hx + hw < width and hy + hh < height):
            holes.append((hole, hx, hy, hw, hh, hole_area))
    if len(holes) != 1:
        return False, {"component_area": area, "component_width": width,
                       "component_height": height, "enclosed_holes": len(holes),
                       "other_component_area": other_area}
    hole, hx, hy, hw, hh, hole_area = holes[0]
    hole_width_ratio = hw / max(width, 1)
    hole_height_ratio = hh / max(height, 1)
    hole_top_ratio = hy / max(height, 1)
    hole_center_x = float(hole_centers[hole][0]) / max(width, 1)
    hole_center_y = float(hole_centers[hole][1]) / max(height, 1)
    top_rows = max(2, int(round(height * .08)))
    upper_y, upper_x = np.nonzero(component[:top_rows])
    upper_center_x = float(np.mean(upper_x)) / max(width - 1, 1) if len(upper_x) else 0.0
    row_widths = np.bincount(upper_y, minlength=top_rows)
    row_widths = row_widths[row_widths > 0]
    upper_width_ratio = float(np.mean(row_widths)) / max(width, 1) if len(row_widths) else 1.0
    supported = (
        .48 <= hole_width_ratio <= .78 and
        .38 <= hole_height_ratio <= .68 and
        .28 <= hole_top_ratio <= .56 and
        .40 <= hole_center_x <= .70 and
        .46 <= hole_center_y <= .75 and
        upper_center_x >= .55 and
        upper_width_ratio <= .32
    )
    features = {"zero_method": "upper_right_hooked_single_loop",
                "component_area": area, "component_width": width,
                "component_height": height, "enclosed_holes": len(holes),
                "hole_area": hole_area, "hole_width_ratio": round(hole_width_ratio, 3),
                "hole_height_ratio": round(hole_height_ratio, 3),
                "hole_top_ratio": round(hole_top_ratio, 3),
                "hole_center_x": round(hole_center_x, 3),
                "hole_center_y": round(hole_center_y, 3),
                "upper_hook_center_x": round(upper_center_x, 3),
                "upper_hook_width_ratio": round(upper_width_ratio, 3),
                "other_component_area": other_area}
    return supported, features


def _cryptic_count_nf_evidence(item, context):
    observations = list((item or {}).get("row_observation_evidence") or [])
    cell = (item or {}).get("cell") or {}
    item_row = str((item or {}).get("_row", cell.get("row", "")))
    context_row = str((context or {}).get("row", ""))
    if not observations and item_row and item_row == context_row:
        observations = list((context or {}).get("row_observation_evidence") or [])
    for evidence in observations:
        field = str(evidence.get("field", "")).upper().replace("_", "").replace(" ", "")
        value = _clean_text(evidence.get("value")).upper()
        if field in {"SPECIES", "SPCODE"} and value == "NF":
            return evidence
    if item_row and item_row == context_row:
        for evidence in (context or {}).get("row_cells") or []:
            field = str(evidence.get("field", evidence.get("column", ""))).upper().replace("_", "").replace(" ", "")
            if field not in {"SPECIES", "SPCODE"} or evidence.get("has_arrow_link"):
                continue
            values = [_clean_text(value).upper() for value in evidence.get("direct_reads", []) if _clean_text(value)]
            if not values:
                values = [_cryptic_direct(evidence.get("cell") or evidence).upper()]
            if values and all(value == "NF" for value in values):
                return {"field": field, "value": "NF", "physical_col": evidence.get("physical_col")}
    return None


def _cryptic_count_zero_evidence(value, item, field, table_image, context):
    if (str((context or {}).get("survey_family", "")).upper() != "CRYPTIC_FISH" or
            str(field or "").upper() != "COUNT" or _clean_text(value) != "8"):
        return None
    cell = (item or {}).get("cell") or {}
    if cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow"):
        return None
    if _cryptic_direct(cell) != "8" or _cryptic_count_nf_evidence(item, context) is None:
        return None
    crop, bbox = _cell_crop(table_image, cell)
    gray = _gray(table_image)
    if crop is None or bbox is None or gray is None:
        return None
    x1, y1, x2, y2 = bbox
    height = y2 - y1
    if height < 16:
        return None
    bleed = max(1, int(np.ceil(height * .17)))
    bleed_bottom = min(gray.shape[0], y2 + bleed)
    extended = gray[y1:bleed_bottom, x1:x2]
    detected, features = _slashed_zero(extended)
    if not detected:
        return None
    if features.get("zero_method") == "slash_removed_oval_loop":
        try:
            loop_center_gap = float(features.get("loop_center_gap"))
            loop_area_ratio = float(features.get("loop_area_ratio"))
        except (TypeError, ValueError):
            return None
        if not (.12 <= loop_center_gap <= .24 and loop_area_ratio <= .16):
            return None
    component_width = float(features.get("component_width", 0))
    component_height = float(features.get("component_height", 0))
    if not (.12 <= component_width / max(x2 - x1, 1) <= .55 and
            .36 <= component_height / max(bleed_bottom - y1, 1) <= .95):
        return None
    page = cell.get("page", (context or {}).get("page", "?"))
    table = cell.get("table", (context or {}).get("table", "?"))
    row = cell.get("row", (item or {}).get("_row", (context or {}).get("row", "?")))
    col = cell.get("col", "?")
    return {"evidence_id": f"cryptic-count-zero:{page}/{table}/r{row}c{col}:slash_shape_with_direct_nf"}


def _zero_candidate_allowed(token, field):
    value = _clean_text(token)
    name = str(field or "").upper()
    if value == "8":
        return name in _SLASHED_ZERO_FIELDS
    if value in {"4", "x", "X"}:
        return (name == "WET_WT" if value == "4" else name in _SLASHED_ZERO_FIELDS - {"WET_WT"})
    return value in _ZERO_TOKENS | {"0", ""}


def _independent_writing(crop, arrow_geometry=None):
    clean = _ink_mask(crop)
    if clean is None:
        return False
    if arrow_geometry:
        x, top, bottom = arrow_geometry["shaft"]
        cv2.line(clean, (x, top), (x, bottom), 0, 7)
        for near, free in arrow_geometry.get("arms", []):
            cv2.line(clean, tuple(near), tuple(free), 0, 7)
    count, _, stats, _ = cv2.connectedComponentsWithStats(clean)
    h, w = clean.shape
    for x, y, width, height, area in stats[1:count]:
        tall_narrow = height >= h * .52 and width <= max(4, w * .16)
        plausible = area >= max(8, int(h * w * .012)) and width >= max(4, w * .07) and height >= h * .2
        if plausible and not tall_narrow:
            return True
    return False


def _vertical_shaft_geometry(crop, threshold_constant=5):
    clean = _shaft_ink_mask(crop, threshold_constant)
    if clean is None:
        return None
    h, w = clean.shape
    lines = cv2.HoughLinesP(clean, 1, np.pi / 180, max(3, int(min(h, w) * .06)),
                            minLineLength=max(6, int(h * .22)), maxLineGap=max(2, int(h * .08)))
    if lines is None:
        return None
    candidates = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        x = (x1 + x2) / 2
        if dy < max(8, h * .24) or dx > max(3, w * .045) or not .16 <= x / w <= .84:
            continue
        candidates.append((dy, {"shaft": [int(round(x)), int(min(y1, y2)), int(max(y1, y2))],
                                "x_center_fraction": float(x / w), "vertical_length": int(dy)}))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _detritus_quad_written_eight(crop, raw, direct, field, role, context):
    survey = str((context or {}).get("survey_family") or (context or {}).get("survey") or "")
    survey = survey.upper().replace("SBS_", "")
    if (survey != "DETRITUS" or str(field or "").upper() != "QUAD" or
            str(role or "").lower() not in {"int", "integer", "int_expression"} or
            _clean_text(raw) != "8" or _clean_text(direct) != "8"):
        return None
    clean = _ink_mask(crop)
    if clean is None:
        return None
    contours, hierarchy = cv2.findContours(clean, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    minimum_area = max(12, int(clean.size * .005))
    loops = [int(round(cv2.contourArea(contour)))
             for index, contour in enumerate(contours)
             if hierarchy[0][index][3] >= 0 and cv2.contourArea(contour) >= minimum_area]
    if len(loops) < 2:
        return None
    return {"evidence_id": "detritus_quad:direct_8_with_two_enclosed_loops",
            "loop_areas": sorted(loops)}


def _detritus_quad_qualifier_pair(value):
    match = re.fullmatch(r"(0|8|16|24|32|40)\s*(ON|OFF)", _clean_text(value))
    return None if match is None else (match.group(1), match.group(2))


def _detritus_quad_direct_qualifier_evidence(crop, raw, direct, field, role, cell, context, head, arrow_state):
    survey = str((context or {}).get("survey_family") or (context or {}).get("survey") or "")
    survey = survey.upper().replace("SBS_", "")
    if (survey != "DETRITUS" or str(field or "").upper() != "QUAD" or
            str(role or "").lower() != "int_expression" or arrow_state or
            (cell or {}).get("filled_by") == "arrow" or (cell or {}).get("unresolved_arrow") or
            (cell or {}).get("split") or (cell or {}).get("split_fields") or
            (cell or {}).get("frame_only_blank")):
        return None
    bbox = (cell or {}).get("bbox") or []
    if len(bbox) != 4 or (cell or {}).get("col") is None:
        return None
    try:
        if float(bbox[2]) <= float(bbox[0]) or float(bbox[3]) <= float(bbox[1]):
            return None
    except (TypeError, ValueError):
        return None
    pair = _detritus_quad_qualifier_pair(raw)
    if pair is None or pair != _detritus_quad_qualifier_pair(direct):
        return None
    literal = _clean_text(raw)
    column_cells = list((context or {}).get("column_cells") or [])
    row, col = str((cell or {}).get("row", "")), (cell or {}).get("col")
    current = [item for item in column_cells
               if str(item.get("_row", "")) == row and (item.get("cell") or {}).get("col") == col]
    if len(current) != 1:
        return None
    current = current[0]
    if (_detritus_quad_qualifier_pair(current.get("value")) != pair or
            _detritus_quad_qualifier_pair(current.get("selected_value")) != pair):
        return None
    current_cell = current.get("cell") or {}
    current_bbox = current_cell.get("bbox") or []
    if len(current_bbox) != 4:
        return None
    try:
        if any(float(left) != float(right) for left, right in zip(bbox, current_bbox)):
            return None
    except (TypeError, ValueError):
        return None
    read_values = [_clean_text(source.get(name))
                   for source in (cell or {}, current_cell)
                   for name in ("text_before_arrow", "text_page", "text_cell", "text")
                   if _clean_text(source.get(name))]
    if (not any(_clean_text((cell or {}).get(name)) for name in ("text_page", "text_cell")) or
            not read_values or any(_detritus_quad_qualifier_pair(value) != pair for value in read_values)):
        return None

    canonical = f"{pair[0]} {pair[1]}"
    for alternative in current.get("raw_alternatives") or []:
        if isinstance(alternative, dict):
            alternative_text = _clean_text(alternative.get("text", alternative.get("value", "")))
            confidence = alternative.get("confidence", alternative.get("conf", 1.0))
        elif isinstance(alternative, (list, tuple)) and alternative:
            alternative_text = _clean_text(alternative[0])
            confidence = alternative[1] if len(alternative) > 1 else 1.0
        else:
            alternative_text, confidence = _clean_text(alternative), 1.0
        try:
            confidence = float(confidence)
        except (TypeError, ValueError, OverflowError):
            confidence = 0.0
        if not alternative_text or confidence < .25:
            continue
        if _detritus_quad_qualifier_pair(alternative_text) != pair:
            return None

    clean = _ink_mask(crop)
    if clean is None:
        return None
    x, top, bottom = head["shaft"]
    cv2.line(clean, (x, top), (x, bottom), 0, 7)
    for near, free in head.get("arms", []):
        cv2.line(clean, tuple(near), tuple(free), 0, 7)
    count, _, stats, centers = cv2.connectedComponentsWithStats(clean)
    height, width = clean.shape
    minimum_area = max(12, int(height * width * .004))
    minimum_height = max(10, int(height * .24))
    minimum_width = max(3, int(width * .02))
    components = [(int(x), int(w), float(center_x))
                  for x, y, w, h, area, (center_x, center_y) in
                  ((stats[index][0], stats[index][1], stats[index][2], stats[index][3], stats[index][4], centers[index])
                   for index in range(1, count))
                  if area >= minimum_area and h >= minimum_height and w >= minimum_width]
    expected_characters = len(pair[0]) + len(pair[1])
    minimum_components = max(3, expected_characters - 1)
    if len(components) < minimum_components:
        return None
    components.sort(key=lambda item: item[2])
    span = (max(x + component_width for x, component_width, _ in components) -
            min(x for x, _, _ in components)) / max(width, 1)
    largest_gap = max((right[2] - left[2] for left, right in zip(components, components[1:])), default=1.0)
    if span < .30 or largest_gap > width * .35:
        return None
    return {"evidence_id": f"detritus_quad:direct_{pair[1]}_suffix_with_{len(components)}_separate_ink_components",
            "ink_component_count": len(components), "minimum_component_count": minimum_components,
            "glyph_span_fraction": round(float(span), 3)}


def _arrow_segment(crop, threshold_constant=5):
    head = _down_arrow_geometry(crop, threshold_constant)
    if head and not _independent_writing(crop, head):
        head = dict(head)
        head["x_center_fraction"] = head["shaft"][0] / max(crop.shape[1], 1)
        head["kind"] = "head"
        return head
    shaft = _vertical_shaft_geometry(crop, threshold_constant)
    if shaft and not _independent_writing(crop, shaft):
        return {**shaft, "arms": [], "kind": "shaft"}
    return None


def _row_number(item):
    value = str(item.get("_row", ""))
    return int(value) if value.isdigit() else None


def _column_segment_chain(context, cell, table_image, field, role):
    column_cells = list((context or {}).get("column_cells") or [])
    if not column_cells or table_image is None:
        return None
    row = str((cell or {}).get("row", ""))
    col = (cell or {}).get("col")
    ordered = sorted(column_cells, key=lambda item: (_row_number(item) is None,
                                                     _row_number(item) if _row_number(item) is not None else str(item.get("_row", ""))))
    current_index = next((index for index, item in enumerate(ordered)
                          if str(item.get("_row", "")) == row and
                          (col is None or (item.get("cell") or {}).get("col") == col)), None)
    if current_index is None:
        return None
    numbered = [_row_number(item) for item in ordered]
    if numbered[current_index] is None:
        return None

    segments = {}
    crops = {}
    for index, item in enumerate(ordered):
        if numbered[index] is None or (col is not None and (item.get("cell") or {}).get("col") != col):
            continue
        crop, bbox = _cell_crop(table_image, item.get("cell") or {})
        if crop is None:
            continue
        crops[index] = (crop, bbox)
        segments[index] = _arrow_segment(crop)

    current_segment = segments.get(current_index)
    if not current_segment:
        return None

    end_index = current_index
    if current_segment.get("kind") != "head":
        for index in range(current_index + 1, min(len(ordered), current_index + 13)):
            if numbered[index] is None or numbered[index] != numbered[index - 1] + 1:
                break
            segment = segments.get(index)
            if not segment or abs(segment["x_center_fraction"] - current_segment["x_center_fraction"]) > .22:
                break
            if segment.get("kind") == "head":
                end_index = index
                break
            if index - current_index >= 12:
                break
        if end_index == current_index:
            return None

    chain_x = segments[end_index]["x_center_fraction"]
    for index in range(current_index, end_index + 1):
        if (numbered[index] is None or (index > 0 and numbered[index] != numbered[index - 1] + 1) or
                not segments.get(index) or
                abs(segments[index]["x_center_fraction"] - chain_x) > .22):
            return None

    source_index = None
    source_value = None
    for index in range(current_index - 1, -1, -1):
        if numbered[index] is None or numbered[index + 1] != numbered[index] + 1:
            return None
        prior = ordered[index]
        prior_cell = prior.get("cell") or {}
        if prior_cell.get("filled_by") == "arrow" or prior_cell.get("unresolved_arrow"):
            return None
        if segments.get(index):
            if segments[index].get("kind") == "head":
                return None
            prior_value = str(prior.get("value", prior.get("selected_value", "")) or "").strip()
            prior_text = _clean_text(prior_cell.get("text_page")) or _clean_text(prior_cell.get("text_cell"))
            if prior_value and prior_text and prior_text in _ARROWLIKE:
                return None
            continue
        candidate = _supported_source_value(prior, table_image, field, role, context or {})
        if candidate is not None:
            source_index, source_value = index, candidate
            break
        return None
    if source_index is None:
        return None

    for index in range(source_index + 1, end_index + 1):
        if (numbered[index] != numbered[index - 1] + 1 or not segments.get(index) or
                abs(segments[index]["x_center_fraction"] - chain_x) > .22):
            return None
        item = ordered[index]
        value = str(item.get("value", item.get("selected_value", "")) or "").strip()
        crop = crops[index][0]
        direct_text = (_clean_text((item.get("cell") or {}).get("text_before_arrow")) or
                       _clean_text((item.get("cell") or {}).get("text_cell")) or
                       _clean_text((item.get("cell") or {}).get("text_page")))
        if direct_text and _independent_writing(crop, segments[index]):
            return None
        if value and value not in _ARROWLIKE and not _independent_writing(crop, segments[index]):
            if value not in {"0", "8", "O", "o", "D", "d", "-", "–", "—", "−"}:
                return None

    source = ordered[source_index]
    source_cell = source.get("cell") or {}
    source_id = {"page": source.get("_page", (cell or {}).get("page", "?")),
                 "table": source.get("_table", (cell or {}).get("table", "?")),
                 "row": str(source.get("_row", "?")), "column": field,
                 "physical_col": source_cell.get("col")}
    path = [{"row": str(ordered[index].get("_row", "?")), "kind": segments[index]["kind"]}
            for index in range(source_index + 1, end_index + 1)]
    return {"value": source_value, "source_id": source_id,
            "path": path, "stop_row": str(ordered[end_index].get("_row", "?")),
            "evidence_ids": [f"visual-arrow-source:{source_id['page']}/{source_id['table']}/r{source_id['row']}c{source_id['physical_col']}/{field}"] +
                            [f"visual-arrow-cell:{(cell or {}).get('page', '?')}/{(cell or {}).get('table', '?')}/r{item['row']}:{item['kind']}"
                             for item in path]}


def _cryptic_direct(cell):
    return (_clean_text((cell or {}).get("text_before_arrow")) or
            _clean_text((cell or {}).get("text_cell")) or
            _clean_text((cell or {}).get("text_page")))


def _cryptic_row_observed(item, context):
    flag = item.get("row_has_independent_observation")
    if isinstance(flag, bool):
        return flag
    row = str(item.get("_row", ""))
    if row == str((context or {}).get("row", "")):
        return bool((context or {}).get("row_has_independent_observation"))
    return False


def _cryptic_cell_streaks(cell, streak_lines):
    bbox = (cell or {}).get("bbox") or []
    if len(bbox) != 4:
        return []
    try:
        x1, y1, x2, y2 = (float(value) for value in bbox)
        col = int((cell or {}).get("col"))
    except (TypeError, ValueError):
        return []
    y = (y1 + y2) * .5
    matches = []
    for line in streak_lines or []:
        try:
            if int(line.get("physical_col")) != col:
                continue
            x = float(line.get("x0")) + float(line.get("slope", 0)) * y
        except (TypeError, ValueError):
            continue
        if x1 + 4 <= x <= x2 - 4:
            matches.append(line)
    return matches


def _mask_cryptic_streaks(image, bbox, lines, *, radius=3):
    if image is None or bbox is None or not lines:
        return image
    x1, y1, x2, y2 = (int(round(float(value))) for value in bbox)
    result = image.copy()
    for line in lines:
        try:
            start_x = int(round(float(line.get("x0")) + float(line.get("slope", 0)) * y1 - x1))
            end_x = int(round(float(line.get("x0")) + float(line.get("slope", 0)) * y2 - x1))
        except (TypeError, ValueError):
            continue
        cv2.line(result, (start_x, 0), (end_x, result.shape[0] - 1), 255, 2 * radius + 1)
    return result


def _cryptic_segment(table_image, cell, streak_lines=()):
    crop, bbox = _cell_crop(table_image, cell or {})
    if crop is None:
        return None, None, None
    matching_streaks = _cryptic_cell_streaks(cell, streak_lines)
    test_crop = _mask_cryptic_streaks(crop, bbox, matching_streaks) if matching_streaks else crop
    segment = _arrow_segment(test_crop)
    if segment is None:
        segment = _arrow_segment(test_crop, threshold_constant=4)
    if segment:
        return crop, bbox, {**segment, "streak_masked": bool(matching_streaks)}
    if matching_streaks:
        return crop, bbox, None
    shaft = _vertical_shaft_geometry(test_crop)
    if shaft:
        evidence = strokes(crop)
        if evidence.get("shape") and _continues_across_cell(table_image, bbox, evidence["shape"]):
            return crop, bbox, {**shaft, "kind": "shaft", "crossout_overlay": True}
    return crop, bbox, None


def _cryptic_union_crop(ordered, first, last, table_image):
    gray = _gray(table_image)
    if gray is None:
        return None, None
    boxes = []
    for index in range(first, last + 1):
        bbox = (ordered[index].get("cell") or {}).get("bbox") or []
        if len(bbox) != 4:
            return None, None
        try:
            boxes.append(tuple(int(round(float(value))) for value in bbox))
        except (TypeError, ValueError):
            return None, None
    x1 = max(0, min(box[0] for box in boxes))
    y1 = max(0, min(box[1] for box in boxes))
    x2 = min(gray.shape[1], max(box[2] for box in boxes))
    y2 = min(gray.shape[0], max(box[3] for box in boxes))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None, None
    return gray[y1:y2, x1:x2], (x1, y1, x2, y2)


def _cryptic_tip_index(ordered, first, last, tip_y, origin_y):
    absolute_y = origin_y + tip_y
    for index in range(first, last + 1):
        bbox = (ordered[index].get("cell") or {}).get("bbox") or []
        if len(bbox) != 4:
            continue
        try:
            top, bottom = float(bbox[1]), float(bbox[3])
        except (TypeError, ValueError):
            continue
        if top <= absolute_y < bottom:
            return index
    return None


def _cryptic_head_geometry(ordered, segments, table_image, source_index, end_index,
                           *, include_following=False, streak_lines=()):
    last_limit = min(len(ordered) - 1, end_index + (1 if include_following else 0))
    windows = []
    for last in range(end_index, last_limit + 1):
        for length in range(2, min(5, last - source_index) + 1):
            first = last - length + 1
            if first <= source_index:
                continue
            windows.append((first, last))
    if end_index - source_index > 5:
        windows.append((source_index + 1, end_index))
    seen = set()
    for first, last in windows:
        if (first, last) in seen:
            continue
        seen.add((first, last))
        region, bbox = _cryptic_union_crop(ordered, first, last, table_image)
        if region is None:
            continue
        matching_streaks = _cryptic_cell_streaks(
            ordered[first].get("cell") or {}, streak_lines
        )
        if matching_streaks:
            region = _mask_cryptic_streaks(region, bbox, matching_streaks)
        geometry = _down_arrow_geometry(region)
        if not geometry:
            geometry = _down_arrow_geometry(region, threshold_constant=4)
        if not geometry:
            continue
        tip_index = _cryptic_tip_index(ordered, first, last, geometry["tip_y"], bbox[1])
        if tip_index is None or tip_index > last:
            continue
        x1 = bbox[0]
        head_x = x1 + geometry["shaft"][0]
        path_positions = []
        for index in range(source_index + 1, min(end_index, tip_index) + 1):
            segment = segments.get(index)
            cell_bbox = (ordered[index].get("cell") or {}).get("bbox") or []
            if not segment or len(cell_bbox) != 4:
                continue
            try:
                left, right = float(cell_bbox[0]), float(cell_bbox[2])
                path_positions.append(left + float(segment["x_center_fraction"]) * (right - left))
            except (TypeError, ValueError, KeyError):
                continue
        if path_positions:
            cell_width = float((ordered[end_index].get("cell") or {}).get("bbox", [0, 0, 0, 0])[2]) - float(
                (ordered[end_index].get("cell") or {}).get("bbox", [0, 0, 0, 0])[0])
            if abs(head_x - float(np.median(path_positions))) > max(10, cell_width * .24):
                continue
        return {"geometry": geometry, "bbox": bbox, "tip_index": tip_index,
                "window": [first, last]}
    return None


def _cryptic_has_residual_writing(crop, segment, direct):
    token = _clean_text(direct)
    compact = "".join(char for char in token if not char.isspace())
    if len(compact) < 2 or compact in _DASH_TOKENS:
        return False
    clean = _ink_mask(crop)
    if clean is None:
        return False
    if segment:
        x, top, bottom = segment["shaft"]
        cv2.line(clean, (x, top), (x, bottom), 0, 7)
        for near, free in segment.get("arms", []):
            cv2.line(clean, tuple(near), tuple(free), 0, 7)
    count, _, stats, _ = cv2.connectedComponentsWithStats(clean, 8)
    components = [stats[index] for index in range(1, count) if int(stats[index, cv2.CC_STAT_AREA]) >= 4]
    if len(components) < 2:
        return False
    h, w = clean.shape
    area = sum(int(item[cv2.CC_STAT_AREA]) for item in components)
    x1 = min(int(item[cv2.CC_STAT_LEFT]) for item in components)
    y1 = min(int(item[cv2.CC_STAT_TOP]) for item in components)
    x2 = max(int(item[cv2.CC_STAT_LEFT] + item[cv2.CC_STAT_WIDTH]) for item in components)
    y2 = max(int(item[cv2.CC_STAT_TOP] + item[cv2.CC_STAT_HEIGHT]) for item in components)
    return (area >= max(32, int(h * w * .018)) and
            x2 - x1 >= max(8, int(w * .08)) and y2 - y1 >= h * .24)


def _cryptic_head_is_pure(ordered, head, table_image, streak_lines=()):
    if not head:
        return False
    first, last = head.get("window", (None, None))
    if first is None or last is None:
        return False
    region, bbox = _cryptic_union_crop(ordered, first, last, table_image)
    if region is None:
        return False
    matching_streaks = _cryptic_cell_streaks(ordered[first].get("cell") or {}, streak_lines)
    if matching_streaks:
        region = _mask_cryptic_streaks(region, bbox, matching_streaks)
    geometry = head.get("geometry") or {}
    tip_index = head.get("tip_index")
    direct = (_cryptic_direct(ordered[tip_index].get("cell") or {})
              if isinstance(tip_index, int) and 0 <= tip_index < len(ordered) else "")
    return (not _independent_writing(region, geometry) and
            not _cryptic_has_residual_writing(region, geometry, direct))


def _cryptic_path_supported(ordered, segments, crops, table_image, source_index, end_index, field, role, context,
                            tip_index=None, validated_tip=False):
    if end_index < source_index + 1:
        return False, None
    positions = []
    for index in range(source_index + 1, end_index + 1):
        item = ordered[index]
        if _row_number(item) is None or _row_number(item) != _row_number(ordered[index - 1]) + 1:
            return False, None
        cell = item.get("cell") or {}
        crop, bbox = crops.get(index, (None, None))
        segment = segments.get(index)
        if crop is None or bbox is None:
            return False, None
        direct = _cryptic_direct(cell)
        if direct in _DASH_TOKENS:
            return False, None
        validated_tip_cell = validated_tip and index == end_index == tip_index
        if (str(field or "").upper().startswith("COUNT") and direct and
                direct.upper() not in {"V", "J", "∨", "√", "✓", "^"}):
            shaft_only_read = (segment is not None and segment.get("kind") == "shaft" and
                               not _independent_writing(crop, segment))
            if not validated_tip_cell and not shaft_only_read:
                return False, None
        dash, _ = _dash_evidence(table_image, cell, crop, bbox)
        if dash:
            return False, None
        if segment is None:
            tip_marker = direct.upper() in {"V", "J", "∨", "√", "✓", "^"}
            if validated_tip_cell:
                continue
            if index == end_index == tip_index and tip_marker and _cryptic_row_observed(item, context):
                continue
            return False, None
        if (_cryptic_has_residual_writing(crop, segment, direct) or
                _independent_writing(crop, segment) and
                not (segment.get("crossout_overlay") or segment.get("continuity_supported"))):
            return False, None
        try:
            x1, _, x2, _ = (float(value) for value in cell.get("bbox"))
            positions.append(x1 + float(segment["x_center_fraction"]) * (x2 - x1))
        except (TypeError, ValueError, KeyError):
            return False, None
    if not positions:
        return False, None
    center = float(np.median(positions))
    tolerance = max(10, float(np.median([
        float((ordered[index].get("cell") or {}).get("bbox", [0, 0, 0, 0])[2]) -
        float((ordered[index].get("cell") or {}).get("bbox", [0, 0, 0, 0])[0])
        for index in range(source_index + 1, end_index + 1)
    ])) * .24)
    return all(abs(value - center) <= tolerance for value in positions), center


def _cryptic_column_chain(context, cell, table_image, field, role, arrow_traces=()):
    if str((context or {}).get("survey_family", "")).upper() != "CRYPTIC_FISH":
        return None
    column_cells = list((context or {}).get("column_cells") or [])
    if not column_cells or table_image is None:
        return None
    row = str((cell or {}).get("row", ""))
    col = (cell or {}).get("col")
    ordered = sorted((item for item in column_cells
                      if col is None or (item.get("cell") or {}).get("col") == col),
                     key=lambda item: (_row_number(item) is None,
                                       _row_number(item) if _row_number(item) is not None else str(item.get("_row", ""))))
    current_index = next((index for index, item in enumerate(ordered)
                          if str(item.get("_row", "")) == row), None)
    if current_index is None:
        return None
    streak_lines = (context or {}).get("cryptic_streak_lines") or []
    crops, segments = {}, {}
    for index, item in enumerate(ordered):
        crop, bbox, segment = _cryptic_segment(
            table_image, item.get("cell") or {}, streak_lines
        )
        if crop is not None:
            crops[index] = (crop, bbox)
        if segment is not None:
            segments[index] = segment
    if current_index not in segments:
        current_direct = _cryptic_direct(ordered[current_index].get("cell") or "")
        marker = current_direct.upper() in {"V", "J", "∨", "√", "✓", "^"}
        shaft_token = current_direct in {"1", "I", "i", "l", "|"}
        crop, _ = crops.get(current_index, (None, None))
        local_shaft = crop is not None and _vertical_shaft_geometry(crop, threshold_constant=4) is not None
        saved_run = bool(_overlapping_runs(ordered[current_index].get("cell") or {}, arrow_traces))
        if not marker and not (shaft_token and local_shaft) and not saved_run:
            return None

    sources = []
    for index in range(current_index - 1, -1, -1):
        item = ordered[index]
        item_cell = item.get("cell") or {}
        direct = _cryptic_direct(item_cell)
        observed = _cryptic_row_observed(item, context)
        if not direct or not observed or direct in _DASH_TOKENS:
            continue
        segment = segments.get(index)
        if index > 0 and segment and not _independent_writing(crops[index][0], segment):
            numeric_transect = (str(field or "").upper() == "TRANSECT" and direct.isdigit())
            verified_count_zero = bool(_cryptic_count_zero_evidence(
                item.get("value", item.get("selected_value", "")), item, field,
                table_image, context or {}
            ))
            if not numeric_transect and not verified_count_zero:
                continue
        supported = _supported_source_value(item, table_image, field, role, context or {})
        if supported is None:
            shaft_only_read = (segment is not None and segment.get("kind") == "shaft" and
                               not _independent_writing(crops[index][0], segment))
            if direct not in _ARROWLIKE and not shaft_only_read:
                break
            continue
        if direct in _ARROWLIKE:
            first_data_row = index == 0 and direct.upper() in {"1", "I", "O", "0"}
            if not first_data_row:
                continue
        sources.append((index, supported))
        break
    if not sources:
        return None

    source_index, source_value = sources[0]
    endpoints = []
    geometry_heads = {}
    for index in range(current_index, len(ordered)):
        item = ordered[index]
        item_cell = item.get("cell") or {}
        direct = _cryptic_direct(item_cell)
        observed = _cryptic_row_observed(item, context)
        marker = direct.upper() in {"V", "J", "∨", "√", "✓", "^"}
        segment = segments.get(index)
        if marker or (segment and segment.get("kind") == "head"):
            endpoints.append((index, "tip"))
        else:
            candidate_head = None
            if index >= current_index and _overlapping_runs(item_cell, arrow_traces):
                candidate_head = _cryptic_head_geometry(
                    ordered, segments, table_image, source_index, index,
                    include_following=False, streak_lines=streak_lines
                )
            if (candidate_head and candidate_head.get("tip_index") == index and
                    _cryptic_head_is_pure(ordered, candidate_head, table_image, streak_lines)):
                endpoints.append((index, "tip"))
                geometry_heads[index] = candidate_head
            elif index > current_index and observed and direct and direct not in _ARROWLIKE:
                supported = _supported_source_value(item, table_image, field, role, context or {})
                if supported is not None and segment is None:
                    endpoints.append((index, "anchor"))

    for end_index, endpoint_kind in endpoints:
        if end_index < current_index:
            continue
        head = geometry_heads.get(end_index) or _cryptic_head_geometry(
            ordered, segments, table_image, source_index, end_index,
            include_following=endpoint_kind == "tip", streak_lines=streak_lines
        )
        if not head:
            continue
        tip_index = head["tip_index"]
        if endpoint_kind == "anchor" and tip_index > end_index:
            continue
        if endpoint_kind == "tip" and tip_index > end_index + 1:
            continue
        linked_end = tip_index if _cryptic_row_observed(ordered[tip_index], context) else tip_index - 1
        if endpoint_kind == "anchor":
            linked_end = min(linked_end, end_index - 1)
        if not source_index < current_index <= linked_end:
            continue
        path_segments = dict(segments)
        for index in range(source_index + 2, linked_end):
            if (path_segments.get(index) is not None or not path_segments.get(index - 1) or
                    not path_segments.get(index + 1)):
                continue
            item = ordered[index]
            direct = _cryptic_direct(item.get("cell") or {})
            if direct not in _ARROWLIKE:
                continue
            crop, _ = crops.get(index, (None, None))
            bbox = (item.get("cell") or {}).get("bbox") or []
            if crop is None or len(bbox) != 4:
                continue
            shaft = _vertical_shaft_geometry(crop, threshold_constant=4)
            if shaft is None or shaft["vertical_length"] < crop.shape[0] * .32:
                continue
            left_segment, right_segment = path_segments[index - 1], path_segments[index + 1]
            left_box = (ordered[index - 1].get("cell") or {}).get("bbox") or []
            right_box = (ordered[index + 1].get("cell") or {}).get("bbox") or []
            if len(left_box) != 4 or len(right_box) != 4:
                continue
            try:
                width = float(bbox[2]) - float(bbox[0])
                center = float(bbox[0]) + shaft["x_center_fraction"] * width
                left_x = float(left_box[0]) + left_segment["x_center_fraction"] * (float(left_box[2]) - float(left_box[0]))
                right_x = float(right_box[0]) + right_segment["x_center_fraction"] * (float(right_box[2]) - float(right_box[0]))
            except (TypeError, ValueError, KeyError):
                continue
            if abs(center - left_x) > max(10, width * .16) or abs(center - right_x) > max(10, width * .16):
                continue
            path_segments[index] = {**shaft, "kind": "shaft", "continuity_supported": True}
        validated_tip = (end_index in geometry_heads and end_index == tip_index)
        valid, _ = _cryptic_path_supported(ordered, path_segments, crops, table_image,
                                           source_index, linked_end, field, role, context or {},
                                           tip_index=tip_index, validated_tip=validated_tip)
        if not valid:
            continue
        source = ordered[source_index]
        source_cell = source.get("cell") or {}
        source_id = {"page": source.get("_page", (cell or {}).get("page", "?")),
                     "table": source.get("_table", (cell or {}).get("table", "?")),
                     "row": str(source.get("_row", "?")), "column": field,
                     "physical_col": source_cell.get("col")}
        path = [{"row": str(ordered[index].get("_row", "?")),
                 "kind": path_segments.get(index, {}).get("kind", "tip"),
                 "crossout_overlay": bool(path_segments.get(index, {}).get("crossout_overlay")),
                 "continuity_supported": bool(path_segments.get(index, {}).get("continuity_supported"))}
                for index in range(source_index + 1, linked_end + 1)]
        head_row = str(ordered[tip_index].get("_row", "?"))
        evidence_ids = [f"cryptic-arrow-source:{source_id['page']}/{source_id['table']}/r{source_id['row']}c{source_id['physical_col']}/{field}",
                        f"cryptic-arrow-tip:{source_id['page']}/{source_id['table']}/r{head_row}/col{col}"]
        source_zero = _cryptic_count_zero_evidence(source.get("value", source.get("selected_value", "")),
                                                   source, field, table_image, context or {})
        if source_zero:
            evidence_ids.append(source_zero["evidence_id"])
        evidence_ids.extend(f"cryptic-arrow-shaft:{source_id['page']}/{source_id['table']}/r{item['row']}/col{col}"
                            for item in path)
        return {"value": source_value, "source_id": source_id, "path": path,
                "stop_row": str(ordered[linked_end].get("_row", "?")),
                "evidence_ids": evidence_ids}
    return None


def _arrow_run_chain(context, cell, table_image, field, role, arrow_traces):
    column_cells = list((context or {}).get("column_cells") or [])
    if not column_cells or table_image is None:
        return None
    row = str((cell or {}).get("row", ""))
    col = (cell or {}).get("col")
    ordered = sorted(column_cells, key=lambda item: (_row_number(item) is None,
                                                     _row_number(item) if _row_number(item) is not None else str(item.get("_row", ""))))
    ordered = [item for item in ordered if col is None or (item.get("cell") or {}).get("col") == col]
    current_index = next((index for index, item in enumerate(ordered)
                          if str(item.get("_row", "")) == row), None)
    if current_index is None or _row_number(ordered[current_index]) is None:
        return None
    numbered = [_row_number(item) for item in ordered]
    for run_index, run in enumerate(arrow_traces or []):
        try:
            if int(run.get("col")) != int(col):
                continue
            run_top, run_bottom = float(run.get("y1")), float(run.get("y2"))
        except (TypeError, ValueError):
            continue
        if run_bottom <= run_top:
            continue
        spanned = []
        for index, item in enumerate(ordered):
            bbox = (item.get("cell") or {}).get("bbox") or []
            if len(bbox) != 4:
                continue
            try:
                top, bottom = float(bbox[1]), float(bbox[3])
            except (TypeError, ValueError):
                continue
            if min(bottom, run_bottom) > max(top, run_top):
                spanned.append(index)
        if current_index not in spanned or not spanned:
            continue
        first, last = spanned[0], spanned[-1]
        if first == 0 or last <= first or numbered[first - 1] is None:
            continue
        if numbered[first] != numbered[first - 1] + 1:
            continue
        if any(numbered[index] is None or numbered[index] != numbered[index - 1] + 1
               for index in range(first + 1, last + 1)):
            continue
        first_bbox = (ordered[first].get("cell") or {}).get("bbox") or []
        last_bbox = (ordered[last].get("cell") or {}).get("bbox") or []
        if len(first_bbox) != 4 or len(last_bbox) != 4:
            continue
        row_heights = [float((ordered[index].get("cell") or {}).get("bbox", [0, 0, 0, 0])[3]) -
                       float((ordered[index].get("cell") or {}).get("bbox", [0, 0, 0, 0])[1])
                       for index in range(first, last + 1)]
        median_height = float(np.median(row_heights)) if row_heights else 0
        if median_height <= 0 or run_bottom - run_top < median_height * 1.4:
            continue
        try:
            if not (float(first_bbox[1]) <= run_top < float(first_bbox[3]) and
                    float(last_bbox[1]) < run_bottom <= float(last_bbox[3]) and
                    run_bottom - float(last_bbox[1]) >= median_height * .3):
                continue
        except (TypeError, ValueError):
            continue

        anchor = ordered[first - 1]
        anchor_cell = anchor.get("cell") or {}
        if anchor_cell.get("filled_by") == "arrow" or anchor_cell.get("unresolved_arrow"):
            continue
        source_value = _supported_source_value(anchor, table_image, field, role, context or {})
        if source_value is None:
            continue

        end_cell = ordered[last].get("cell") or {}
        end_direct = (_clean_text(end_cell.get("text_before_arrow")) or
                      _clean_text(end_cell.get("text_cell")) or
                      _clean_text(end_cell.get("text_page")))
        end_crop, _ = _cell_crop(table_image, end_cell)
        end_segment = _arrow_segment(end_crop) if end_crop is not None else None
        if end_direct not in _ARROWLIKE and not (end_segment and end_segment.get("kind") == "head"):
            continue

        path = []
        blocked = False
        for index in range(first, last + 1):
            item = ordered[index]
            item_cell = item.get("cell") or {}
            crop, _ = _cell_crop(table_image, item_cell)
            value = str(item.get("value", item.get("selected_value", "")) or "").strip()
            direct = (_clean_text(item_cell.get("text_before_arrow")) or
                      _clean_text(item_cell.get("text_cell")) or
                      _clean_text(item_cell.get("text_page")))
            if value and value not in _ARROWLIKE:
                blocked = True
                break
            if direct in _DASH_TOKENS:
                blocked = True
                break
            segment = _arrow_segment(crop) if crop is not None else None
            geometry = segment or (_down_arrow_geometry(crop) if crop is not None else None)
            if geometry and _independent_writing(crop, geometry):
                blocked = True
                break
            if direct and direct not in _ARROWLIKE and segment is None:
                blocked = True
                break
            path.append({"row": str(item.get("_row", "?")), "kind": "w6_run"})
        if blocked:
            continue

        source_cell = anchor.get("cell") or {}
        source_id = {"page": anchor.get("_page", (cell or {}).get("page", "?")),
                     "table": anchor.get("_table", (cell or {}).get("table", "?")),
                     "row": str(anchor.get("_row", "?")), "column": field,
                     "physical_col": source_cell.get("col")}
        run_id = f"w6-run:col{run.get('col')}:y{run.get('y1')}-{run.get('y2')}:n{run_index}"
        return {"value": source_value, "source_id": source_id, "path": path,
                "stop_row": str(ordered[last].get("_row", "?")),
                "evidence_ids": [f"visual-arrow-source:{source_id['page']}/{source_id['table']}/r{source_id['row']}c{source_id['physical_col']}/{field}",
                                 run_id] +
                                [f"visual-arrow-cell:{(cell or {}).get('page', '?')}/{(cell or {}).get('table', '?')}/r{item['row']}:{item['kind']}"
                                 for item in path]}
    return None


def _column_chain(context, cell, table_image, field, role, arrow_traces=()):
    cryptic = _cryptic_column_chain(context, cell, table_image, field, role, arrow_traces)
    if cryptic is not None:
        return cryptic
    if (str((context or {}).get("survey_family", "")).upper() == "CRYPTIC_FISH" and
            _cryptic_cell_streaks(cell or {}, (context or {}).get("cryptic_streak_lines"))):
        return None
    chain = _column_segment_chain(context, cell, table_image, field, role)
    if chain is not None:
        return chain
    return _arrow_run_chain(context, cell, table_image, field, role, arrow_traces)


def _supported_source_value(item, table_image, field, role, context):
    cell = item.get("cell") or {}
    if cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow"):
        return None
    value = str(item.get("value", item.get("selected_value", "")) or "").strip()
    direct = _clean_text(cell.get("text_page")) or _clean_text(cell.get("text_cell"))
    crop, bbox = _cell_crop(table_image, cell)
    if crop is None:
        return None
    count_zero = _cryptic_count_zero_evidence(value, item, field, table_image, context or {})
    if count_zero:
        return "0"
    if _field_allows_dash(field, role, context, cell):
        dash, _ = _dash_evidence(table_image, cell, crop, bbox)
        if dash and (not value or value in _DASH_TOKENS or value in _ARROWLIKE):
            return "-"
    if not value or not direct:
        return None
    if str(field or "").upper().startswith("COUNT") and not value.isdigit():
        return None
    if _field_allows_zero(field, role, context):
        slashed, _ = _slashed_zero(crop)
        if slashed and _zero_candidate_allowed(value, field):
            return "0"
    arrow = _down_arrow_geometry(crop)
    if arrow and not _independent_writing(crop, arrow):
        return None
    return value


def _decision(raw, corrected, mark_class, action, reason, evidence_ids, source_id=None,
              arrow_path=None, stop_row=None):
    decision = {"raw": raw, "corrected": corrected, "mark_class": mark_class,
                "evidence_ids": list(dict.fromkeys(evidence_ids)), "action": action, "reason": reason}
    if source_id is not None:
        decision["source_id"] = source_id
    if arrow_path is not None:
        decision["arrow_path"] = arrow_path
    if stop_row is not None:
        decision["stop_row"] = stop_row
    return decision


def evaluate_mark(*, raw: str, field: str, role: str, cell: dict,
                  table_image: np.ndarray | None, arrow_traces: list[dict], context: dict) -> dict:
    raw_value = "" if raw is None else str(raw)
    literal = raw_value.strip()
    crop, bbox = _cell_crop(table_image, cell or {})
    overlapping = _overlapping_runs(cell or {}, arrow_traces or [])
    evidence_ids = _evidence_id(cell or {}, field, context or {}, overlapping)
    filled_by_arrow = (cell or {}).get("filled_by") == "arrow"
    unresolved_arrow = bool((cell or {}).get("unresolved_arrow"))
    arrow_state = filled_by_arrow or unresolved_arrow or bool(overlapping)

    if crop is None:
        if literal in _DASH_TOKENS:
            return _decision(raw_value, raw_value, "dash", "keep", "literal_dash_preserved_without_image", evidence_ids)
        if not literal and (cell or {}).get("frame_only_blank") is True:
            return _decision(raw_value, raw_value, "blank", "keep", "saved_frame_only_blank", evidence_ids)
        return _decision(raw_value, raw_value, "uncertain", "abstain", "cell_image_or_geometry_unavailable", evidence_ids)

    direct = _clean_text((cell or {}).get("text_before_arrow"))
    if not direct:
        direct = _clean_text((cell or {}).get("text_cell")) or _clean_text((cell or {}).get("text_page"))

    count_zero = _cryptic_count_zero_evidence(
        raw_value,
        {"_row": (cell or {}).get("row"), "value": raw_value, "cell": cell or {},
         "row_observation_evidence": (context or {}).get("row_observation_evidence", [])},
        field, table_image, context or {}
    )
    if count_zero:
        return _decision(raw_value, "0", "written", "correct", "cryptic_count_slash_zero_with_direct_nf",
                         evidence_ids + [count_zero["evidence_id"]])

    if not arrow_state:
        quad_eight = _detritus_quad_written_eight(crop, raw_value, direct, field, role, context or {})
        head = _down_arrow_geometry(crop) if quad_eight else None
        if quad_eight and head and not _independent_writing(crop, head):
            return _decision(raw_value, raw_value, "written", "keep",
                             "detritus_quad_direct_eight_has_two_enclosed_loops",
                             evidence_ids + [quad_eight["evidence_id"]])
        head = _down_arrow_geometry(crop)
        qualifier = _detritus_quad_direct_qualifier_evidence(
            crop, raw_value, direct, field, role, cell or {}, context or {}, head, arrow_state
        ) if head and not _independent_writing(crop, head) else None
        if qualifier:
            return _decision(raw_value, raw_value, "written", "keep",
                             "detritus_quad_direct_qualifier_has_multiple_separated_ink_components",
                             evidence_ids + [qualifier["evidence_id"]])

    if arrow_state and not filled_by_arrow:
        visual_chain = _column_chain(context or {}, cell or {}, table_image, field, role, arrow_traces or [])
        if visual_chain:
            path_kind = visual_chain["path"][-1]["kind"] if visual_chain.get("path") else "visual"
            reason = (f"saved_w6_run_repeats_supported_source_through_row_{visual_chain['stop_row']}"
                      if path_kind == "w6_run" else
                      f"visual_down_arrow_repeats_supported_source_through_row_{visual_chain['stop_row']}")
            return _decision(raw_value, visual_chain["value"], "arrow", "correct",
                             reason, evidence_ids + visual_chain["evidence_ids"],
                             source_id=visual_chain["source_id"], arrow_path=visual_chain["path"],
                             stop_row=visual_chain["stop_row"])

    if arrow_state:
        down_arrow = _down_arrow_geometry(crop)
        if direct in _DASH_TOKENS and _field_allows_dash(field, role, context or {}, cell):
            dash, features = _dash_evidence(table_image, cell, crop, bbox)
            if dash:
                return _decision(raw_value, "-", "arrow_overwrite", "correct" if raw_value != "-" else "keep",
                                 "pre_arrow_dash_has_isolated_horizontal_ink",
                                 evidence_ids + [f"dash_shape:{features['shape']}"])
        if _field_allows_zero(field, role, context or {}) and _zero_candidate_allowed(direct, field):
            slashed, features = _slashed_zero(crop)
            if slashed:
                return _decision(raw_value, "0", "arrow_overwrite", "correct" if raw_value != "0" else "keep",
                                 "pre_arrow_zero_has_crossing_slash_shape",
                                 evidence_ids + [f"zero_shape:{features}"])
        if direct and direct not in _ARROWLIKE and _independent_writing(crop, down_arrow):
            page_text = _clean_text((cell or {}).get("text_page"))
            cell_text = _clean_text((cell or {}).get("text_cell"))
            if page_text and cell_text and page_text != cell_text:
                return _decision(raw_value, raw_value, "arrow", "abstain",
                                 "pre_arrow_readings_conflict_despite_independent_ink", evidence_ids)
            return _decision(raw_value, direct, "arrow_overwrite", "correct" if raw_value != direct else "keep",
                             "pre_arrow_reading_has_ink_separate_from_arrow_shaft", evidence_ids)
        return _decision(raw_value, raw_value, "arrow", "keep" if filled_by_arrow else "abstain",
                         "arrow_or_shaft_evidence_without_separate_supported_writing", evidence_ids)

    if literal in _DASH_TOKENS:
        if _field_allows_dash(field, role, context or {}, cell):
            dash, features = _dash_evidence(table_image, cell, crop, bbox)
            if dash:
                return _decision(raw_value, "-", "dash", "correct" if raw_value != "-" else "keep",
                                 "literal_dash_supported_by_isolated_horizontal_ink",
                                 evidence_ids + [f"dash_shape:{features['shape']}"])
        return _decision(raw_value, raw_value, "dash", "keep", "literal_dash_preserved", evidence_ids)

    if _field_allows_zero(field, role, context or {}):
        slashed, features = _slashed_zero(crop)
        zero_token = literal or direct
        if slashed and _zero_candidate_allowed(zero_token, field):
            if literal == "0":
                return _decision(raw_value, raw_value, "written", "keep", "visible_zero_loop_with_center_slash",
                                 evidence_ids + [f"zero_shape:{features}"])
            return _decision(raw_value, "0", "written", "correct", "visible_zero_loop_with_center_slash",
                             evidence_ids + [f"zero_shape:{features}"])

    if _field_allows_dash(field, role, context or {}, cell):
        dash, features = _dash_evidence(table_image, cell, crop, bbox)
        if dash and (not literal or literal == "1"):
            return _decision(raw_value, "-", "dash", "correct", "isolated_horizontal_mark_without_continuation",
                             evidence_ids + [f"dash_shape:{features['shape']}"])

    visual_chain = _column_chain(context or {}, cell or {}, table_image, field, role, arrow_traces or [])
    if visual_chain:
        corrected = visual_chain["value"]
        path_kind = visual_chain["path"][-1]["kind"] if visual_chain.get("path") else "visual"
        reason = (f"saved_w6_run_repeats_supported_source_through_row_{visual_chain['stop_row']}"
                  if path_kind == "w6_run" else
                  f"visual_down_arrow_repeats_supported_source_through_row_{visual_chain['stop_row']}")
        return _decision(raw_value, corrected, "arrow", "correct",
                         reason,
                         evidence_ids + visual_chain["evidence_ids"],
                         source_id=visual_chain["source_id"], arrow_path=visual_chain["path"],
                         stop_row=visual_chain["stop_row"])

    numeric_role = str(role or "").lower() in {"int", "integer", "decimal", "numeric", "measurement"}
    source_reads = [_clean_text((cell or {}).get(name))
                    for name in ("text_before_arrow", "text_page", "text_cell", "text")]
    source_reads = [value for value in source_reads if value]
    direct_ocr_o = "O" in source_reads and set(source_reads) <= {"O", "0"}
    if (not literal and str(field or "").upper() == "FRONDS_SFC" and numeric_role and
            str((context or {}).get("survey_family", "")).upper() == "FROND_DENSITY" and
            _field_allows_zero(field, role, context or {}) and direct_ocr_o and
            not arrow_state and _arrow_segment(crop) is None):
        hooked_zero, features = _hooked_oval_zero(crop)
        if hooked_zero:
            return _decision(raw_value, "0", "written", "correct",
                             "same_cell_ocr_O_with_upper_hooked_single_loop_in_frond_count",
                             evidence_ids + ["same_cell_ocr:O", f"zero_shape:{features}"])

    down_arrow = _down_arrow_geometry(crop)
    if down_arrow and not _independent_writing(crop, down_arrow):
        return _decision(raw_value, raw_value, "arrow", "abstain",
                         "visual_down_arrow_detected_without_a_w6_source_link", evidence_ids)

    if not literal:
        if (cell or {}).get("frame_only_blank") is True:
            return _decision(raw_value, raw_value, "blank", "keep", "saved_frame_only_blank", evidence_ids)
        try:
            ink = ink_evidence(crop)
        except (ValueError, cv2.error):
            ink = {"empty_candidate": False}
        if ink.get("empty_candidate"):
            return _decision(raw_value, raw_value, "blank", "keep", "no_meaningful_ink_inside_cell", evidence_ids)
        return _decision(raw_value, raw_value, "uncertain", "abstain", "blank_reading_has_visible_ink", evidence_ids)

    return _decision(raw_value, raw_value, "written", "keep", "literal_ocr_preserved", evidence_ids)

