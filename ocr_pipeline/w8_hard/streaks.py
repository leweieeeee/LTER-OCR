import math

import cv2

import numpy as np

SUSPECT_VALUES = {"1", "11"}


def _gray(table_image):
    if not isinstance(table_image, np.ndarray):
        raise TypeError("table_image must be an image array")
    if table_image.ndim == 3:
        return cv2.cvtColor(table_image, cv2.COLOR_BGR2GRAY)
    if table_image.ndim != 2:
        raise ValueError("table_image must be grayscale or color")
    return table_image


def _contrast_at(gray, x, y, center_radius=1, side_inner=5, side_outer=10):
    x = int(round(x))
    y = int(round(y))
    if y < center_radius or y >= gray.shape[0] - center_radius:
        return 0.0
    if x < side_outer or x >= gray.shape[1] - side_outer:
        return 0.0
    center = gray[y - center_radius:y + center_radius + 1, x - center_radius:x + center_radius + 1].mean()
    left = gray[y - center_radius:y + center_radius + 1, x - side_outer:x - side_inner].mean()
    right = gray[y - center_radius:y + center_radius + 1, x + side_inner:x + side_outer].mean()
    return float((left + right) * 0.5 - center)


def _contrast_many(gray, x_starts, slope, ys, dx_inner=5, dx_outer=10):
    xs = np.rint(x_starts[:, None] + slope * ys[None, :]).astype(np.int32)
    center = np.zeros(xs.shape, dtype=np.float32)
    sides = np.zeros(xs.shape, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            center += gray[ys[None, :] + dy, xs + dx].astype(np.float32)
        for dx in range(-dx_outer, -dx_inner):
            sides += gray[ys[None, :] + dy, xs + dx].astype(np.float32)
        for dx in range(dx_inner, dx_outer):
            sides += gray[ys[None, :] + dy, xs + dx].astype(np.float32)
    center /= 9.0
    sides /= float(3 * 2 * (dx_outer - dx_inner))
    return sides - center


def _column_at(x, col_bounds):
    for index, (left, right) in enumerate(col_bounds):
        if left <= x < right:
            return index
    return None


def detect_header_spanning_streaks(table_image, grid_layout, *, verified_cryptic_layout):
    if not verified_cryptic_layout:
        return []
    gray = _gray(table_image)
    row_bounds = grid_layout["row_bounds"]
    col_bounds = grid_layout["col_bounds"]
    header_index = int(grid_layout.get("header_row", 0))
    header_top, header_bottom = map(float, row_bounds[header_index])
    table_bottom = float(row_bounds[-1][1])
    first_x = max(12, int(math.floor(col_bounds[0][0])))
    last_x = min(gray.shape[1] - 12, int(math.ceil(col_bounds[-1][1])))
    top_end = min(70, int(header_top) - 5)
    ys = np.arange(5, top_end, 4, dtype=np.int32)
    if len(ys) < 5 or last_x - first_x < 30:
        return []

    x_starts = np.arange(first_x, last_x, 1, dtype=np.float32)
    slopes = np.arange(-0.060, 0.0601, 0.0015)
    seeds = []
    for slope in slopes:
        response = _contrast_many(gray, x_starts, float(slope), ys)
        medians = np.median(response, axis=1)
        supports = np.mean(response > 8.0, axis=1)
        indices = np.flatnonzero((medians >= 8.0) & (supports >= 0.62))
        for index in indices.tolist():
            x0 = float(x_starts[index])
            header_y = (header_top + header_bottom) * 0.5
            header_x = x0 + float(slope) * header_y
            bottom_y = (header_bottom + table_bottom) * 0.5
            bottom_x = x0 + float(slope) * bottom_y
            header_col = _column_at(header_x, col_bounds)
            bottom_col = _column_at(bottom_x, col_bounds)
            if header_col is None or header_col != bottom_col:
                continue
            if min(header_x - col_bounds[header_col][0], col_bounds[header_col][1] - header_x,
                   bottom_x - col_bounds[bottom_col][0], col_bounds[bottom_col][1] - bottom_x) < 7:
                continue
            row_responses = []
            for row_index in range(header_index + 1, len(row_bounds)):
                top, bottom = map(float, row_bounds[row_index])
                row_y = (top + bottom) * 0.5
                row_x = x0 + float(slope) * row_y
                row_responses.append(_contrast_at(gray, row_x, row_y))
            if not row_responses:
                continue
            row_support = float(np.mean(np.asarray(row_responses) > 8.0))
            if row_support < 0.48:
                continue
            header_responses = [
                _contrast_at(gray, x0 + float(slope) * y, y)
                for y in range(int(header_top) + 5, int(header_bottom) - 5, 4)
            ]
            header_support = float(np.mean(np.asarray(header_responses) > 8.0)) if header_responses else 0.0
            seeds.append({
                "x0": round(x0, 3),
                "slope": round(float(slope), 6),
                "y_origin": 0,
                "physical_col": int(header_col),
                "top_contrast": round(float(medians[index]), 3),
                "top_support": round(float(supports[index]), 4),
                "header_support": round(header_support, 4),
                "data_row_support": round(row_support, 4),
                "data_row_count": len(row_responses),
                "mask_radius": 12,
            })

    seeds.sort(key=lambda item: (item["top_contrast"] * item["top_support"] * item["data_row_support"],
                                 item["top_contrast"]), reverse=True)
    selected = []
    for seed in seeds:
        seed_header_x = seed["x0"] + seed["slope"] * ((header_top + header_bottom) * 0.5)
        if any(
            abs(seed_header_x - (chosen["x0"] + chosen["slope"] * ((header_top + header_bottom) * 0.5))) < 16
            and abs(seed["slope"] - chosen["slope"]) < 0.020
            for chosen in selected
        ):
            continue
        selected.append(seed)
    return selected


def _line_x(line, y):
    return float(line["x0"]) + float(line["slope"]) * float(y)


def _lines_in_cell(lines, box):
    y0, y1, x0, x1 = box
    y_mid = (y0 + y1) * 0.5
    return [line for line in lines if x0 + 4 <= _line_x(line, y_mid) <= x1 - 4]


def _independent_ink(gray, box, lines):
    y0, y1, x0, x1 = map(int, box)
    margin_x = min(5, max(1, (x1 - x0) // 8))
    margin_y = min(5, max(1, (y1 - y0) // 8))
    left, right = x0 + margin_x, x1 - margin_x
    top, bottom = y0 + margin_y, y1 - margin_y
    if right <= left or bottom <= top:
        return {"pixels": 0, "components": 0, "largest_component": 0}
    roi = gray[top:bottom, left:right]
    block = min(31, min(roi.shape) // 2 * 2 - 1)
    block = max(3, block)
    binary = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, block, 9)
    for line in lines:
        radius = int(line.get("mask_radius", 12))
        for y in range(top, bottom):
            x = int(round(_line_x(line, y))) - left
            lo, hi = max(0, x - radius), min(binary.shape[1], x + radius + 1)
            if lo < hi:
                binary[y - top, lo:hi] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    areas = [int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count)
             if int(stats[index, cv2.CC_STAT_AREA]) >= 4]
    return {
        "pixels": int(np.count_nonzero(binary)),
        "components": len(areas),
        "largest_component": max(areas, default=0),
    }


def _cell_contrast(gray, line, y0, y1):
    top = int(math.ceil(y0 + 0.24 * (y1 - y0)))
    bottom = int(math.floor(y1 - 0.24 * (y1 - y0)))
    values = [_contrast_at(gray, _line_x(line, y), y) for y in range(top, bottom, 2)]
    return float(np.median(values)) if values else 0.0


def _reference_contrast(gray, line, row_bounds, header_index, skip_row_index):
    values = []
    for row_index in range(header_index + 1, len(row_bounds)):
        if row_index == skip_row_index:
            continue
        y0, y1 = map(float, row_bounds[row_index])
        values.append(_cell_contrast(gray, line, y0, y1))
    if not values:
        return {"median": 0.0, "mad": 0.0, "count": 0}
    median = float(np.median(values))
    mad = float(np.median(np.abs(np.asarray(values) - median)))
    return {"median": median, "mad": mad, "count": len(values)}


def evaluate_streak_cell(table_image, grid_layout, line_evidence, *, row, physical_col, raw,
                         arrow_linked=False, verified_cryptic_layout=False,
                         suspect_values=SUSPECT_VALUES, residual_pixel_limit=3):
    value = "" if raw is None else str(raw).strip()
    if not verified_cryptic_layout:
        return {"action": "keep", "reason": "layout_not_verified", "raw": value}
    if value not in suspect_values:
        return {"action": "keep", "reason": "not_a_streak_confusable_token", "raw": value}
    if arrow_linked:
        return {"action": "keep", "reason": "arrow_link_present", "raw": value}
    gray = _gray(table_image)
    row_bounds = grid_layout["row_bounds"]
    col_bounds = grid_layout["col_bounds"]
    header_index = int(grid_layout.get("header_row", 0))
    row_index = header_index + int(row)
    col_index = int(physical_col)
    if not (0 <= row_index < len(row_bounds) and 0 <= col_index < len(col_bounds)):
        return {"action": "keep", "reason": "cell_geometry_missing", "raw": value}
    y0, y1 = map(float, row_bounds[row_index])
    x0, x1 = map(float, col_bounds[col_index])
    box = (y0, y1, x0, x1)
    matching = _lines_in_cell(line_evidence, box)
    if not matching:
        return {"action": "keep", "reason": "no_header_spanning_streak_in_cell", "raw": value,
                "box": [int(y0), int(y1), int(x0), int(x1)]}
    ink = _independent_ink(gray, box, matching)
    contrasts = []
    for line in matching:
        cell_value = _cell_contrast(gray, line, y0, y1)
        reference = _reference_contrast(gray, line, row_bounds, header_index, row_index)
        threshold = max(12.0, 3.0 * reference["mad"] + 4.0)
        contrasts.append({
            "physical_col": line["physical_col"],
            "cell_contrast": round(cell_value, 3),
            "reference": {key: round(val, 3) if isinstance(val, float) else val for key, val in reference.items()},
            "excess_limit": round(threshold, 3),
            "excess": round(cell_value - reference["median"], 3),
            "exceeds_reference": cell_value - reference["median"] > threshold,
        })
    if ink["pixels"] > residual_pixel_limit or ink["components"] > 0:
        return {"action": "keep", "reason": "independent_ink_remains_after_streak_mask", "raw": value,
                "box": [int(y0), int(y1), int(x0), int(x1)], "independent_ink": ink,
                "streak_contrasts": contrasts}
    if any(item["exceeds_reference"] for item in contrasts):
        return {"action": "keep", "reason": "cell_ink_exceeds_streak_reference", "raw": value,
                "box": [int(y0), int(y1), int(x0), int(x1)], "independent_ink": ink,
                "streak_contrasts": contrasts}
    return {"action": "abstain_blank", "reason": "only_header_spanning_streak_ink_supported",
            "raw": value, "proposed": "", "box": [int(y0), int(y1), int(x0), int(x1)],
            "independent_ink": ink, "streak_contrasts": contrasts}

