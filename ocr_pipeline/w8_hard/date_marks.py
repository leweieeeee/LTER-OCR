from dataclasses import dataclass, asdict

from math import isfinite

from statistics import median

import re

import cv2

@dataclass(frozen=True)
class DateCandidate:
    value: str
    candidate_count: int
    complete: bool
    strict: bool


@dataclass(frozen=True)
class PrefixGeometry:
    verified: bool
    survey_family: str
    field_id: str
    row_id: str
    printed_prefix: str
    row_bbox: tuple
    cell_bbox: tuple
    prefix_bbox: tuple
    handwriting_bbox: tuple


@dataclass(frozen=True)
class GlyphComponent:
    x: int
    y: int
    width: int
    height: int
    area: int = 0


def _bbox(values):
    if not isinstance(values, (tuple, list)) or len(values) != 4:
        return None
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError):
        return None
    if not all(isfinite(value) for value in result):
        return None
    if result[0] >= result[2] or result[1] >= result[3]:
        return None
    return result


def _contains(outer, inner):
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


def _verified_prefix_geometry(raw_text, geometry):
    if not isinstance(geometry, PrefixGeometry) or not geometry.verified:
        return None, "prefix_geometry_not_verified"
    prefix = str(geometry.printed_prefix or "").strip()
    row_id = str(geometry.row_id or "").strip()
    if str(geometry.survey_family or "").upper() != "DETRITUS" or str(geometry.field_id or "").upper() != "DATE":
        return None, "wrong_survey_or_field"
    if not prefix or not row_id.isdigit() or prefix != row_id or not raw_text.startswith(prefix):
        return None, "printed_prefix_mismatch"
    row = _bbox(geometry.row_bbox)
    cell = _bbox(geometry.cell_bbox)
    prefix_box = _bbox(geometry.prefix_bbox)
    handwriting = _bbox(geometry.handwriting_bbox)
    if not all((row, cell, prefix_box, handwriting)):
        return None, "invalid_prefix_geometry"
    if not _contains(row, cell) or not _contains(cell, prefix_box) or not _contains(cell, handwriting):
        return None, "prefix_geometry_outside_cell"
    row_center = (row[1] + row[3]) / 2
    prefix_center = (prefix_box[1] + prefix_box[3]) / 2
    if abs(row_center - prefix_center) > (row[3] - row[1]) * 0.35:
        return None, "prefix_not_aligned_to_row"
    if prefix_box[2] >= handwriting[0]:
        return None, "prefix_strip_overlaps_handwriting"
    return {
        "prefix": prefix,
        "row_bbox": row,
        "cell_bbox": cell,
        "prefix_bbox": prefix_box,
        "handwriting_bbox": handwriting,
    }, None


def _normalized_header(value):
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def _page_box_matches(boxes, text, bbox, confidence):
    for item in boxes:
        if str(item.get("text", "")).strip() != text:
            continue
        item_bbox = _bbox(item.get("bbox"))
        try:
            item_confidence = float(item.get("conf", 0) or 0)
        except (TypeError, ValueError):
            continue
        if (item_bbox is not None and item_confidence >= confidence
                and all(abs(first - second) <= 1.0 for first, second in zip(item_bbox, bbox))):
            return True
    return False


def _verified_fused_index_layout(index_layout, row_id, grid, page_boxes, cell_height, target_center):
    if (not isinstance(index_layout, dict) or index_layout.get("verified") is not True
            or index_layout.get("index_column") != "DATE_cell_leading_row_number"):
        return None, "printed_index_layout_not_verified"
    support = index_layout.get("supporting_boxes")
    try:
        reported_count = int(index_layout.get("supporting_index_rows", 0))
    except (TypeError, ValueError):
        return None, "printed_index_support_count_invalid"
    if not isinstance(support, list) or len(support) < 3 or reported_count < 3:
        return None, "insufficient_neighbor_index_rows"
    rows = set()
    points = []
    for item in support:
        if not isinstance(item, dict):
            return None, "printed_index_support_box_invalid"
        text = str(item.get("text", "")).strip()
        bbox = _bbox(item.get("bbox"))
        try:
            row = int(item.get("row"))
            confidence = float(item.get("confidence", 0) or 0)
        except (TypeError, ValueError):
            return None, "printed_index_support_box_invalid"
        if (not text.isdigit() or text != str(row) or row < 2 or bbox is None
                or confidence < .95 or bbox[0] > 25 or bbox[2] > 60
                or bbox[3] - bbox[1] > cell_height * .85
                or not _page_box_matches(page_boxes, text, bbox, .95)):
            return None, "printed_index_support_box_invalid"
        rows.add(row)
        points.append((row, (bbox[1] + bbox[3]) / 2, bbox))
    if len(rows) < 3 or reported_count != len(rows):
        return None, "printed_index_support_rows_not_distinct"
    try:
        neighboring = sum(abs(row - int(row_id)) <= 5 for row in rows)
        mean_x = sum(row for row, _, _ in points) / len(points)
        mean_y = sum(center for _, center, _ in points) / len(points)
        variance = sum((row - mean_x) ** 2 for row, _, _ in points)
        if variance <= 0:
            return None, "printed_index_support_rows_not_distinct"
        slope = sum((row - mean_x) * (center - mean_y) for row, center, _ in points) / variance
        intercept = mean_y - slope * mean_x
        residuals = [abs(center - (intercept + slope * row)) for row, center, _ in points]
        target_error = abs((intercept + slope * int(row_id)) - target_center)
    except (TypeError, ValueError):
        return None, "printed_index_layout_metrics_invalid"
    if neighboring < 3:
        return None, "insufficient_neighbor_index_rows"
    if not cell_height * .7 <= slope <= cell_height * 1.3:
        return None, "printed_index_row_spacing_invalid"
    if max(residuals, default=float("inf")) > max(8.0, cell_height * .16):
        return None, "printed_index_rows_do_not_fit_grid"
    if target_error > max(12.0, cell_height * .22):
        return None, "printed_index_target_does_not_fit_grid"
    return {
        "supporting_index_rows": len(rows),
        "neighboring_index_rows": neighboring,
        "row_center_slope": slope,
        "maximum_row_center_residual": max(residuals, default=0.0),
        "target_row_center_error": target_error,
        "gutter_bbox": (min(box[0] for _, _, box in points),
                        min(box[1] for _, _, box in points),
                        max(box[2] for _, _, box in points),
                        max(box[3] for _, _, box in points)),
    }, None


def _fused_index_components(gray, grid, row_number, thresholds):
    try:
        col_x1, col_x2 = map(float, grid["col_bounds"][0])
        row_y1, row_y2 = map(float, grid["row_bounds"][row_number])
    except (KeyError, IndexError, TypeError, ValueError):
        return None, "date_cell_grid_bounds_missing"
    x0, y0 = int(round(col_x1 + 3)), int(round(row_y1 + 6))
    x1, y1 = int(round(col_x2 - 3)), int(round(row_y2 - 6))
    if x1 <= x0 or y1 <= y0 or y1 > gray.shape[0] or x1 > gray.shape[1]:
        return None, "date_cell_pixel_crop_invalid"
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None, "date_cell_pixel_crop_empty"
    runs = []
    for threshold in thresholds:
        binary = cv2.threshold(crop, int(threshold), 255, cv2.THRESH_BINARY_INV)[1]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        components = []
        for label, (x, y, width, height, area) in enumerate(stats[1:count], start=1):
            x, y, width, height, area = map(int, (x, y, width, height, area))
            if area < 5 or x <= 2 or x + width >= crop.shape[1] - 2:
                continue
            ink = labels[y:y + height, x:x + width] == label
            values = crop[y:y + height, x:x + width][ink]
            if values.size == 0:
                continue
            components.append({
                "bbox": (x0 + x, y0 + y, x0 + x + width, y0 + y + height),
                "area": area,
                "mean_gray": float(values.mean()),
            })
        components.sort(key=lambda item: (item["bbox"][0], item["bbox"][1]))
        dark = [item for item in components if item["mean_gray"] <= 160]
        first_dark = min(dark, key=lambda item: item["bbox"][0]) if dark else None
        light = [item for item in components if first_dark is not None
                 and item["bbox"][0] < first_dark["bbox"][0]
                 and item["mean_gray"] > 160]
        runs.append({"threshold": int(threshold), "components": components,
                     "light_prefix": light, "first_dark_writing": first_dark,
                     "dark_components": dark})
    return {"crop_bbox": (x0, y0, x1, y1), "runs": runs}, None


def verify_fused_printed_prefix(
    raw_text,
    row,
    cell_info,
    cell,
    index_layout,
    stock_date_box,
    survey_family,
    field_id,
):
    raw = str(raw_text or "").strip()
    row_id = str((row or {}).get("_row", "")).strip()
    if str(survey_family or "").upper() != "DETRITUS" or str(field_id or "").upper() != "DATE":
        return None, {"reason": "wrong_survey_or_field"}
    if not isinstance(cell_info, dict) or not isinstance(cell, dict):
        return None, {"reason": "date_cell_inputs_invalid"}
    if not row_id.isdigit() or not raw.startswith(row_id):
        return None, {"reason": "printed_prefix_mismatch"}
    if (cell.get("col") != 0 or cell.get("row") is None
            or str(cell.get("row")) != row_id
            or str(cell.get("text_page", "")).strip() != raw
            or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")):
        return None, {"reason": "date_cell_or_physical_row_not_verified"}
    cell_bbox = _bbox(cell.get("bbox"))
    grid = cell_info.get("grid")
    page_boxes = cell_info.get("page_ocr_boxes")
    image = cell_info.get("table_image")
    if cell_bbox is None or not isinstance(grid, dict) or not isinstance(page_boxes, list):
        return None, {"reason": "date_cell_geometry_or_ocr_boxes_missing"}
    if image is None:
        return None, {"reason": "stock_table_image_missing"}
    header_row = int(grid.get("header_row", 0))
    headers = {
        int(item.get("col", -1)): _normalized_header(item.get("text_page", item.get("text", "")))
        for item in grid.get("cells", []) if int(item.get("row", -1)) == header_row
    }
    if headers.get(0) != "DATE" or headers.get(1) != "SITE" or headers.get(2) != "TRANSECT":
        return None, {"reason": "detritus_date_site_transect_headers_not_verified"}
    try:
        physical_row = int(cell.get("row"))
        row_y1, row_y2 = map(float, grid["row_bounds"][physical_row])
        table_x1 = float(grid["col_bounds"][0][0])
        table_x2 = float(grid["col_bounds"][-1][1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None, {"reason": "date_cell_grid_bounds_missing"}
    row_bbox = (table_x1, row_y1, table_x2, row_y2)
    if not _contains(row_bbox, cell_bbox):
        return None, {"reason": "date_cell_outside_grid_row"}
    cell_height = row_y2 - row_y1
    target_center = (row_y1 + row_y2) / 2
    layout_evidence, layout_reason = _verified_fused_index_layout(
        index_layout, row_id, grid, page_boxes, cell_height, target_center
    )
    if layout_reason:
        return None, {"reason": layout_reason}
    for item in page_boxes:
        if str(item.get("text", "")).strip() != row_id:
            continue
        bbox = _bbox(item.get("bbox"))
        if bbox is None:
            continue
        try:
            confidence = float(item.get("conf", 0) or 0)
        except (TypeError, ValueError):
            continue
        overlap_y = max(0.0, min(cell_bbox[3], bbox[3]) - max(cell_bbox[1], bbox[1])) / cell_height
        overlap_x = max(0.0, min(cell_bbox[2], bbox[2]) - max(cell_bbox[0], bbox[0])) / max(cell_bbox[2] - cell_bbox[0], 1.0)
        if confidence >= .5 and overlap_y >= .35 and overlap_x > 0:
            return None, {"reason": "standalone_or_conflicting_row_index_box",
                          "conflicting_box": {"text": row_id, "bbox": bbox, "confidence": confidence}}
    if not isinstance(stock_date_box, dict) or str(stock_date_box.get("text", "")).strip() != raw:
        return None, {"reason": "fused_stock_date_box_missing"}
    stock_bbox = _bbox(stock_date_box.get("bbox"))
    try:
        stock_confidence = float(stock_date_box.get("confidence", 0) or 0)
    except (TypeError, ValueError):
        return None, {"reason": "fused_stock_date_box_invalid"}
    component_boxes = stock_date_box.get("component_boxes")
    if (stock_bbox is None or stock_confidence < .5 or not isinstance(component_boxes, list)
            or len(component_boxes) != 1):
        return None, {"reason": "fused_stock_date_box_not_single_direct_box"}
    component = component_boxes[0]
    if (not isinstance(component, dict) or str(component.get("text", "")).strip() != raw
            or _bbox(component.get("bbox")) is None
            or any(abs(first - second) > 1.0 for first, second in zip(_bbox(component.get("bbox")), stock_bbox))):
        return None, {"reason": "fused_stock_date_box_components_conflict"}
    gray_image = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                  if getattr(image, "ndim", 0) == 3 else image)
    if getattr(gray_image, "ndim", 0) != 2:
        return None, {"reason": "stock_table_image_invalid"}
    pixel_evidence, pixel_reason = _fused_index_components(
        gray_image, grid, physical_row, (185, 195, 205, 215)
    )
    if pixel_reason:
        return None, {"reason": pixel_reason}
    gutter = layout_evidence["gutter_bbox"]
    threshold_evidence = []
    for run in pixel_evidence["runs"]:
        light = run["light_prefix"]
        first_dark = run["first_dark_writing"]
        dark = run["dark_components"]
        if len(light) < len(row_id) or first_dark is None or not dark:
            return None, {"reason": "separate_gutter_index_ink_not_found",
                          "threshold_evidence": threshold_evidence}
        prefix_left = min(item["bbox"][0] for item in light)
        prefix_top = min(item["bbox"][1] for item in light)
        prefix_right = max(item["bbox"][2] for item in light)
        prefix_bottom = max(item["bbox"][3] for item in light)
        writing_start = first_dark["bbox"][0]
        gap = writing_start - prefix_right
        light_area = sum(item["area"] for item in light)
        dark_area = sum(item["area"] for item in dark)
        light_mean = sum(item["mean_gray"] * item["area"] for item in light) / max(light_area, 1)
        dark_mean = sum(item["mean_gray"] * item["area"] for item in dark) / max(dark_area, 1)
        if (gap <= 0 or light_mean - dark_mean < 20
                or prefix_left < gutter[0] - 2 or prefix_right > gutter[2] + 2
                or (prefix_top + prefix_bottom) / 2 < row_y1 - 5
                or (prefix_top + prefix_bottom) / 2 > row_y2 + 5
                or prefix_bottom - prefix_top > cell_height * .85):
            return None, {"reason": "gutter_index_ink_not_separated_or_aligned",
                          "threshold_evidence": threshold_evidence + [{
                              "threshold": run["threshold"], "gap": gap,
                              "contrast": light_mean - dark_mean,
                              "prefix_bbox": (prefix_left, prefix_top, prefix_right, prefix_bottom),
                              "writing_start": writing_start,
                          }]}
        threshold_evidence.append({
            "threshold": run["threshold"],
            "prefix_component_count": len(light),
            "prefix_bbox": (prefix_left, prefix_top, prefix_right, prefix_bottom),
            "writing_component_bbox": first_dark["bbox"],
            "gap_px": gap,
            "prefix_mean_gray": light_mean,
            "writing_mean_gray": dark_mean,
            "contrast_gray_levels": light_mean - dark_mean,
        })
    prefix_rights = [item["prefix_bbox"][2] for item in threshold_evidence]
    writing_starts = [item["writing_component_bbox"][0] for item in threshold_evidence]
    gaps = [item["gap_px"] for item in threshold_evidence]
    cell_width = cell_bbox[2] - cell_bbox[0]
    if (max(prefix_rights) - min(prefix_rights) > max(2.0, cell_width * .03)
            or max(writing_starts) - min(writing_starts) > max(2.0, cell_width * .03)
            or max(gaps) - min(gaps) > max(2.0, cell_width * .03)):
        return None, {"reason": "gutter_index_gap_not_stable", "threshold_evidence": threshold_evidence}
    prefix_bbox = (
        min(item["prefix_bbox"][0] for item in threshold_evidence),
        min(item["prefix_bbox"][1] for item in threshold_evidence),
        max(prefix_rights),
        max(item["prefix_bbox"][3] for item in threshold_evidence),
    )
    handwriting_x = min(writing_starts)
    handwriting_bbox = (handwriting_x, cell_bbox[1] + 5, cell_bbox[2] - 2, cell_bbox[3] - 5)
    if (not _contains(cell_bbox, prefix_bbox) or not _contains(cell_bbox, handwriting_bbox)
            or prefix_bbox[2] >= handwriting_bbox[0]
            or stock_bbox[0] > prefix_bbox[0] or stock_bbox[2] <= handwriting_bbox[0]):
        return None, {"reason": "fused_stock_box_does_not_span_verified_prefix_and_writing",
                      "prefix_bbox": prefix_bbox, "handwriting_bbox": handwriting_bbox,
                      "stock_box": stock_bbox}
    geometry = PrefixGeometry(
        verified=True,
        survey_family="DETRITUS",
        field_id="DATE",
        row_id=row_id,
        printed_prefix=row_id,
        row_bbox=row_bbox,
        cell_bbox=cell_bbox,
        prefix_bbox=prefix_bbox,
        handwriting_bbox=handwriting_bbox,
    )
    evidence = {
        "reason": "scan_verified_fused_printed_row_prefix",
        "prefix": row_id,
        "prefix_bbox": prefix_bbox,
        "handwriting_bbox": handwriting_bbox,
        "fused_stock_date_box": {"text": raw, "confidence": stock_confidence, "bbox": stock_bbox},
        "neighbor_index_layout": layout_evidence,
        "thresholds": threshold_evidence,
    }
    return geometry, evidence


def verify_date_separator_override(
    raw_text,
    raw_w7_is_strict_date,
    candidate,
    v4_candidate_date,
    prefix_geometry,
    component_runs,
):
    text = str(raw_text or "").strip()
    geometry, reason = _verified_prefix_geometry(text, prefix_geometry)
    if reason:
        return {"candidate": None, "reason": reason}
    if raw_w7_is_strict_date:
        return {"candidate": None, "reason": "raw_w7_already_strict_date"}
    if not isinstance(candidate, DateCandidate):
        return {"candidate": None, "reason": "missing_typed_candidate_evidence"}
    if candidate.candidate_count != 1 or not candidate.strict or not candidate.complete:
        return {"candidate": None, "reason": "candidate_not_unique_complete_and_strict"}
    candidate_value = str(candidate.value or "").strip()
    control_value = str(v4_candidate_date or "").strip()
    if not re.fullmatch(r"\d{1,2}/\d{1,2}/(?:\d{2}|\d{4})", candidate_value):
        return {"candidate": None, "reason": "candidate_not_a_complete_date_shape"}
    if not re.fullmatch(r"\d{1,2}/\d{1,2}/(?:\d{2}|\d{4})", control_value):
        return {"candidate": None, "reason": "v4_candidate_not_a_complete_date_shape"}
    if candidate_value == control_value:
        return {"candidate": None, "reason": "candidate_matches_v4_candidate"}
    suffix = text[len(geometry["prefix"]):]
    if any(mark in suffix for mark in "/-."):
        return {"candidate": None, "reason": "raw_contains_valid_separator"}
    match = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})", candidate_value)
    month, day, year = match.groups()
    first_separator = len(month)
    second_separator = first_separator + 1 + len(day)
    encoded = month + "1" + day + "1" + year
    if suffix != encoded:
        return {"candidate": None, "reason": "candidate_does_not_match_raw_glyphs",
                "raw_suffix": suffix, "candidate_glyph_sequence": encoded}
    if not isinstance(component_runs, (tuple, list)) or len(component_runs) < 3:
        return {"candidate": None, "reason": "insufficient_threshold_checks"}
    counts = [len(run) for run in component_runs]
    if any(count != len(encoded) for count in counts):
        return {"candidate": None, "reason": "not_one_component_per_glyph",
                "expected_components": len(encoded), "observed_counts": counts}
    separator_metrics = []
    for run in component_runs:
        if not isinstance(run, (tuple, list)) or any(not isinstance(box, GlyphComponent) for box in run):
            return {"candidate": None, "reason": "invalid_glyph_components"}
        ordered = sorted(run, key=lambda box: (box.x, box.y))
        if any(box.width <= 0 or box.height <= 0 for box in ordered):
            return {"candidate": None, "reason": "invalid_glyph_components"}
        box = geometry["handwriting_bbox"]
        if any(not (box[0] <= part.x and box[1] <= part.y
                    and part.x + part.width <= box[2] and part.y + part.height <= box[3])
               for part in ordered):
            return {"candidate": None, "reason": "glyph_component_outside_handwriting_roi"}
        digit_indices = [index for index in range(len(encoded)) if index not in (first_separator, second_separator)]
        day_start = first_separator + 1
        day_indices = list(range(day_start, day_start + len(day)))
        digit_width = median(ordered[index].width for index in digit_indices)
        digit_height = median(ordered[index].height for index in digit_indices)
        day_height = median(ordered[index].height for index in day_indices)
        separators = [ordered[first_separator], ordered[second_separator]]
        day_boxes = [ordered[index] for index in day_indices]
        if not (separators[0].x + separators[0].width < min(part.x for part in day_boxes)
                and separators[1].x > max(part.x + part.width for part in day_boxes)):
            return {"candidate": None, "reason": "separators_do_not_flank_day"}
        for separator in separators:
            ratio = separator.width / max(separator.height, 1)
            if (ratio > 0.28 or separator.width > 0.40 * digit_width
                    or separator.height < 0.90 * digit_height
                    or separator.height < 1.20 * day_height):
                return {"candidate": None, "reason": "separator_shape_not_distinct"}
            separator_metrics.append({
                **asdict(separator),
                "width_to_height": round(ratio, 4),
                "digit_width_median": digit_width,
                "digit_height_median": digit_height,
                "day_height_median": day_height,
            })
    return {"candidate": candidate_value, "reason": "two_separator_strokes_verified",
            "raw_suffix": suffix, "candidate_glyph_sequence": encoded,
            "separator_indices": [first_separator, second_separator],
            "component_counts": counts, "separator_metrics": separator_metrics}

