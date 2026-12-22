import math

import re

import cv2

import numpy as np

_ELIGIBLE_FIELDS = {
    ("FROND_LOSS", "OLD"): "OLD",
    ("CRYPTIC_FISH", "SIZE_CM"): "SIZECM",
}


_RAW_MARKS = {"", "D", "d"}


def _gray(image):
    if image is None or not isinstance(image, np.ndarray):
        return None
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return None


def _normalized(value):
    return re.sub(r"[^A-Z0-9]+", "", str(value or "").upper())


def _bbox(cell):
    try:
        values = tuple(int(round(float(value))) for value in cell.get("bbox", []))
    except (TypeError, ValueError):
        return None
    return values if len(values) == 4 else None


def _header_cell(grid, col):
    header_row = grid.get("header_row", 0)
    for item in grid.get("cells", []):
        try:
            same_col = int(item.get("col")) == int(col)
        except (TypeError, ValueError):
            continue
        if same_col and str(item.get("row")) == str(header_row):
            return item
    return None


def _header_value(item):
    if item is None:
        return ""
    return item.get("text_page") or item.get("text") or item.get("text_cell") or ""


def _verified_cell_in_grid(grid, cell, col):
    row = cell.get("row")
    if row is None:
        return False
    cell_bbox = _bbox(cell)
    if cell_bbox is None:
        return False
    for item in grid.get("cells", []):
        try:
            match = str(item.get("row")) == str(row) and int(item.get("col")) == col
        except (TypeError, ValueError):
            continue
        if match:
            other_bbox = _bbox(item)
            return other_bbox is not None and all(abs(a - b) <= 1 for a, b in zip(cell_bbox, other_bbox))
    return False


def _adjacent_column_verified(grid, col, right_header):
    left_header = _header_cell(grid, col)
    next_header = _header_cell(grid, col + 1)
    if _normalized(_header_value(next_header)) != right_header:
        return False
    bounds = grid.get("col_bounds") or []
    if col + 1 >= len(bounds):
        return False
    try:
        current_bounds = bounds[col]
        next_bounds = bounds[col + 1]
        current_width = float(current_bounds[1]) - float(current_bounds[0])
        shared_edge = abs(float(current_bounds[1]) - float(next_bounds[0]))
    except (IndexError, TypeError, ValueError):
        return False
    return current_width > 0 and shared_edge <= max(2.0, current_width * 0.015)


def _verified_layout(grid, cell, field, survey_family):
    try:
        col = int(cell.get("col"))
    except (TypeError, ValueError):
        return False, "cell_column_missing", ""
    survey = _normalized(survey_family)
    survey = {"SBSCRYPTICFISH": "CRYPTICFISH", "CRYPTICFISH": "CRYPTICFISH"}.get(survey, survey)
    field_name = str(field or "").strip().upper()
    if not _verified_cell_in_grid(grid, cell, col):
        return False, "cell_geometry_not_in_saved_grid", ""
    if survey == "FRONDLOSS" and field_name == "OLD":
        expected_header = _ELIGIBLE_FIELDS[("FROND_LOSS", "OLD")]
        header = _header_cell(grid, col)
        observed = _normalized(_header_value(header))
        if observed != expected_header:
            return False, "physical_header_mismatch", _header_value(header)
        if not _adjacent_column_verified(grid, col, "NEW"):
            return False, "adjacent_new_header_missing", _header_value(header)
        return True, "verified_frond_loss_old_header", _header_value(header)
    if survey == "CRYPTICFISH" and field_name == "SIZE_CM":
        expected_header = _ELIGIBLE_FIELDS[("CRYPTIC_FISH", "SIZE_CM")]
        header = _header_cell(grid, col)
        observed = _normalized(_header_value(header))
        if observed != expected_header:
            return False, "physical_header_mismatch", _header_value(header)
        if _normalized(_header_value(_header_cell(grid, col - 1))) != "SPECIES":
            return False, "adjacent_species_header_missing", _header_value(header)
        if not _adjacent_column_verified(grid, col, "COUNT"):
            return False, "adjacent_count_header_missing", _header_value(header)
        return True, "verified_cryptic_size_separate_from_count", _header_value(header)
    return False, "unsupported_survey_field", ""


def _arrow_overlap(cell, arrow_traces):
    if cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow"):
        return True
    bbox = _bbox(cell)
    if bbox is None:
        return False
    try:
        col = int(cell.get("col"))
    except (TypeError, ValueError):
        return False
    _, top, _, bottom = bbox
    for run in arrow_traces or []:
        try:
            run_col = int(run.get("col"))
            start, end = float(run.get("y1")), float(run.get("y2"))
        except (TypeError, ValueError):
            continue
        if run_col == col and min(bottom, end) > max(top, start):
            return True
    return False


def _cell_crop(table_image, bbox):
    gray = _gray(table_image)
    if gray is None or bbox is None:
        return None, None
    x1, y1, x2, y2 = bbox
    x1, x2 = max(0, x1), min(gray.shape[1], x2)
    y1, y2 = max(0, y1), min(gray.shape[0], y2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None, None
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return None, None
    return gray, crop


def _ink_mask(crop):
    height, width = crop.shape
    block = max(15, min(31, (min(height, width) // 2) * 2 + 1))
    if block >= min(height, width):
        block = min(height, width) - 1
        if block % 2 == 0:
            block -= 1
    if block < 3:
        return None
    mask = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, 5)
    h_kernel = np.ones((1, max(5, int(width * 0.76))), np.uint8)
    v_kernel = np.ones((max(5, int(height * 0.76)), 1), np.uint8)
    h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, v_kernel)
    frame = cv2.bitwise_or(h_lines, v_lines)
    clean = cv2.bitwise_and(mask, cv2.bitwise_not(frame))
    margin_x, margin_y = max(1, int(width * 0.06)), max(1, int(height * 0.06))
    clean[:margin_y] = 0
    clean[-margin_y:] = 0
    clean[:, :margin_x] = 0
    clean[:, -margin_x:] = 0
    return clean


def _primary_component(crop, clean):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    if count <= 1:
        return None
    primary_index = max(range(1, count), key=lambda index: int(stats[index, cv2.CC_STAT_AREA]))
    x, y, width, height, area = [int(value) for value in stats[primary_index]]
    if area < 1:
        return None
    pixels = np.column_stack(np.where(labels[y:y + height, x:x + width] == primary_index))
    if len(pixels) < 3:
        return None
    coordinates = pixels[:, ::-1].astype(np.float32)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(coordinates, rowvar=False))
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    raw_angle = float(np.degrees(np.arctan2(direction[1], direction[0])) % 180)
    angle = min(raw_angle, 180.0 - raw_angle)
    slope = float(direction[1] / direction[0]) if abs(float(direction[0])) > 1e-8 else math.inf
    ink_pixels = crop[y:y + height, x:x + width][labels[y:y + height, x:x + width] == primary_index]
    pad = 3
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x3, y3 = min(clean.shape[1], x + width + pad), min(clean.shape[0], y + height + pad)
    local_gray = crop[y0:y3, x0:x3]
    local_background = local_gray[clean[y0:y3, x0:x3] == 0]
    total_area = int(np.sum(stats[1:, cv2.CC_STAT_AREA]))
    return {
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "area": area,
        "aspect": width / max(height, 1),
        "density": area / max(width * height, 1),
        "center_x_fraction": (x + width / 2) / max(clean.shape[1], 1),
        "center_y_fraction": (y + height / 2) / max(clean.shape[0], 1),
        "angle_degrees": angle,
        "principal_slope": slope,
        "median_ink_gray": float(np.median(ink_pixels)) if ink_pixels.size else 255.0,
        "local_background_median_gray": float(np.median(local_background)) if local_background.size else 255.0,
        "ink_background_contrast": (float(np.median(local_background)) - float(np.median(ink_pixels)))
        if local_background.size and ink_pixels.size else 0.0,
        "area_fraction_of_all_ink": area / max(total_area, 1),
        "component_count": count - 1,
    }


def _line_coverage(table_image, bbox, component):
    gray = _gray(table_image)
    if gray is None or bbox is None or not component:
        return 0.0
    if component["angle_degrees"] > 35 or not math.isfinite(component["principal_slope"]):
        return 0.0
    x1, y1, x2, y2 = bbox
    width, height = x2 - x1, y2 - y1
    center_x = x1 + float(component["center_x_fraction"]) * width
    center_y = y1 + float(component["center_y_fraction"]) * height
    slope = component["principal_slope"]
    radius = max(2, int(component["height"] * 0.2))
    margin = max(3, int(width * 0.04))
    present = []
    for global_x in range(x1 + margin, x2 - margin):
        predicted_y = center_y + slope * (global_x - center_x)
        y_low = max(0, int(predicted_y - radius))
        y_high = min(gray.shape[0], int(predicted_y + radius + 1))
        if y_high <= y_low:
            present.append(False)
        else:
            present.append(bool(np.any(gray[y_low:y_high, global_x:global_x + 1] < 160)))
    coverage = sum(present) / max(len(present), 1)
    return coverage


def _continues_across_cell(table_image, bbox, component):
    gray = _gray(table_image)
    if gray is None or bbox is None or not component:
        return False
    if component["angle_degrees"] > 35 or not math.isfinite(component["principal_slope"]):
        return False
    x1, y1, x2, y2 = bbox
    width, height = x2 - x1, y2 - y1
    local_x = float(component["x"])
    mark_width = float(component["width"])
    edge_gap = min(local_x, width - local_x - mark_width)
    if edge_gap > width * 0.16:
        return False
    center_x = x1 + float(component["center_x_fraction"]) * width
    center_y = y1 + float(component["center_y_fraction"]) * height
    left = max(0, int(x1 - width * 0.8))
    right = min(gray.shape[1], int(x2 + width * 0.8))
    top = max(0, int(center_y - height * 0.18))
    bottom = min(gray.shape[0], int(center_y + height * 0.18) + 1)
    strip = gray[top:bottom, left:right]
    if strip.size == 0:
        return False
    small = min(strip.shape[:2])
    block = min(31, small - 1)
    if block % 2 == 0:
        block -= 1
    if block >= 3:
        mask = cv2.adaptiveThreshold(strip, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, 5)
        lines = cv2.HoughLinesP(mask, 1, np.pi / 180, max(6, int(width * 0.12)),
                                minLineLength=max(8, int(width * 0.35)), maxLineGap=max(5, int(width * 0.12)))
        if lines is not None:
            for ax, ay, bx, by in lines.reshape(-1, 4):
                dx, dy = abs(bx - ax), abs(by - ay)
                if dx < width * 0.35 or dy > dx * 0.22 or ax == bx:
                    continue
                local_center_x = center_x - left
                if min(ax, bx) <= local_center_x <= max(ax, bx):
                    local_y = ay + (by - ay) * (local_center_x - ax) / (bx - ax)
                    extends = (min(ax, bx) + left < x1 - max(3, width * 0.035) or
                               max(ax, bx) + left > x2 + max(3, width * 0.035))
                    if extends and abs(local_y - (center_y - top)) <= max(4, height * 0.1):
                        return True
    slope = component["principal_slope"]
    radius = max(2, int(component["height"] * 0.2))
    for side in (-1, 1):
        if side < 0:
            outside_start = max(0, int(x1 - width * 0.32))
            outside_end = max(0, int(x1 - 3))
        else:
            outside_start = min(gray.shape[1], int(x2 + 3))
            outside_end = min(gray.shape[1], int(x2 + width * 0.32))
        if outside_end - outside_start < max(6, int(width * 0.08)):
            continue
        columns = []
        for global_x in range(outside_start, outside_end):
            predicted_y = center_y + slope * (global_x - center_x)
            y_low = max(0, int(predicted_y - radius))
            y_high = min(gray.shape[0], int(predicted_y + radius + 1))
            columns.append(bool(y_high > y_low and np.any(gray[y_low:y_high, global_x:global_x + 1] < 185)))
        run = current = 0
        for present in columns:
            current = current + 1 if present else 0
            run = max(run, current)
        if run >= max(6, int(width * 0.18)):
            return True
    return False


def _result(accepted, reason, evidence=None):
    return {"accepted": bool(accepted), "value": "-" if accepted else None,
            "reason": reason, "evidence": evidence or {}}


def detect_short_dash(*, table_image, grid, cell, raw, field, survey_family,
                      mark_decision, arrow_traces=None):
    cell = cell or {}
    grid = grid or {}
    mark_decision = mark_decision or {}
    raw_value = "" if raw is None else str(raw)
    literal = raw_value.strip()
    layout_ok, layout_reason, header = _verified_layout(grid, cell, field, survey_family)
    if not layout_ok:
        return _result(False, layout_reason, {"physical_header": header})
    split = cell.get("split")
    if split or cell.get("combined") or cell.get("combined_field"):
        return _result(False, "split_or_combined_cell", {"physical_header": header})
    if literal not in _RAW_MARKS:
        return _result(False, "raw_value_not_eligible", {"physical_header": header})
    decision_id = mark_decision.get("id") or {}
    if decision_id:
        try:
            identity_matches = (
                (decision_id.get("row") is None or str(decision_id.get("row")) == str(cell.get("row"))) and
                (decision_id.get("physical_col") is None or
                 int(decision_id.get("physical_col")) == int(cell.get("col"))) and
                (decision_id.get("column") is None or
                 str(decision_id.get("column")).upper() == str(field).upper())
            )
        except (TypeError, ValueError):
            identity_matches = False
        if not identity_matches:
            return _result(False, "mark_decision_cell_mismatch", {})
    mark_class = str(mark_decision.get("mark_class") or "").lower()
    action = str(mark_decision.get("action") or "").lower()
    if mark_class not in {"uncertain", "written", "blank"} or action not in {"abstain", "keep"}:
        return _result(False, "mark_decision_not_eligible", {"mark_class": mark_class, "action": action})
    if _arrow_overlap(cell, arrow_traces):
        return _result(False, "arrow_evidence_overlaps_cell", {})
    bbox = _bbox(cell)
    gray, crop = _cell_crop(table_image, bbox)
    if crop is None:
        return _result(False, "cell_image_or_geometry_unavailable", {})
    clean = _ink_mask(crop)
    if clean is None:
        return _result(False, "ink_mask_unavailable", {})
    component = _primary_component(crop, clean)
    if component is None:
        return _result(False, "no_primary_ink_component", {})
    continuation = _continues_across_cell(gray, bbox, component)
    line_coverage = _line_coverage(gray, bbox, component)
    height, width = crop.shape
    tests = {
        "area_ge_20": component["area"] >= 20,
        "width_ge_0_055_cell": component["width"] >= max(4, width * 0.055),
        "width_le_0_55_cell": component["width"] <= width * 0.55,
        "aspect_ge_1_35": component["aspect"] >= 1.35,
        "height_le_0_40_cell": component["height"] <= height * 0.40,
        "angle_le_35_degrees": component["angle_degrees"] <= 35,
        "centered_cell": (0.10 <= component["center_x_fraction"] <= 0.90 and
                          0.08 <= component["center_y_fraction"] <= 0.92),
        "ink_median_le_160": component["median_ink_gray"] <= 160,
        "contrast_ge_35": component["ink_background_contrast"] >= 35,
        "dominant_component_ge_0_25_total": component["area_fraction_of_all_ink"] >= 0.25,
        "no_cross_cell_continuation": not continuation,
        "no_cell_spanning_stroke": line_coverage < 0.55,
    }
    evidence = {
        "survey_family": str(survey_family or ""),
        "field": str(field or ""),
        "w7_raw": raw_value,
        "mark_decision_raw": mark_decision.get("raw"),
        "mark_decision_raw_matches_w7": str(mark_decision.get("raw", "")) == raw_value,
        "mark_class": mark_class,
        "physical_header": header,
        "bbox": list(bbox),
        "cell_size": [int(width), int(height)],
        "component": component,
        "continues_across_cell": continuation,
        "line_coverage_fraction": line_coverage,
        "tests": tests,
    }
    if not all(tests.values()):
        return _result(False, "compact_component_threshold_failed", evidence)
    return _result(True, "compact_dash_component_supported", evidence)

