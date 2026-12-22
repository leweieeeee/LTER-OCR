import math

import re

import cv2

import numpy as np

def _string(value):
    if value is None:
        return ""
    try:
        if bool(np.isscalar(value)) and bool(np.isnan(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _compact(value):
    return re.sub(r"[^A-Z0-9]", "", _string(value).upper())


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _index_key(value):
    return str(_plain(value))


def _survey(context):
    value = _compact((context or {}).get("survey_family") or (context or {}).get("survey"))
    return value.removeprefix("SBS")


def _valid_value(field, value):
    text = _string(value).upper()
    if field == "SIDE_N_OR_S":
        return text in {"N", "S"}
    return bool(re.fullmatch(r"\d{1,3}", text))


def _table_key(key):
    if isinstance(key, tuple) and len(key) >= 2:
        return str(key[0]), str(key[1])
    text = str(key).replace("\\", "/").strip("/")
    parts = text.split("/")
    if len(parts) >= 2:
        return parts[-2], parts[-1]
    return None


def _row_number(value):
    try:
        number = int(str(value))
        return number if number >= 0 else None
    except (TypeError, ValueError):
        return None


def _geometry(cell):
    try:
        x1, y1, x2, y2 = [float(value) for value in cell.get("bbox", [])]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def recover_frond_transect_index_prefix(*, raw, row, field, grid, target_cell, table_image, page_ocr_boxes):
    text = _string(raw)
    row_text = _string(row)
    evidence = {"raw": text, "row_index": row_text, "field": _string(field)}

    def abstain(reason, details=None):
        return {"action": "abstain", "value": text, "reason": reason,
                "evidence": _plain({**evidence, **(details or {})})}

    if _compact(field) != "TRANSECT" or not re.fullmatch(r"\d+", row_text) or not re.fullmatch(r"\d+", text):
        return abstain("not_a_numeric_frond_transect_reading")
    if not isinstance(grid, dict) or grid.get("header_row") != 0:
        return abstain("grid_header_unverified")
    try:
        target_row = int(row_text)
        target_col = int(target_cell.get("col", -1))
        cell_row = int(target_cell.get("row", -1))
        index_column = grid.get("index_column", -1)
        index_col = target_col - 1 if isinstance(index_column, dict) else int(index_column)
        col_bounds = [tuple(float(value) for value in bounds) for bounds in grid.get("col_bounds", [])]
        row_bounds = [tuple(float(value) for value in bounds) for bounds in grid.get("row_bounds", [])]
    except (AttributeError, TypeError, ValueError):
        return abstain("physical_grid_bounds_unavailable")
    if (index_col < 0 or target_col != index_col + 1 or cell_row != target_row
            or target_row >= len(row_bounds) or target_col >= len(col_bounds) or index_col >= len(col_bounds)):
        return abstain("printed_index_not_adjacent_to_transect_cell")
    grid_cells = _grid_cells(grid)
    header = grid_cells.get((0, target_col), {})
    index_cell = grid_cells.get((target_row, index_col), {})
    target_grid_cell = grid_cells.get((target_row, target_col), {})
    if _compact(header.get("text_page") or header.get("text")) != "TRANSECT":
        return abstain("separate_transect_header_unverified")
    index_read = _string(index_cell.get("text_cell") or index_cell.get("text_page") or index_cell.get("text"))
    if index_read != row_text:
        return abstain("printed_index_cell_read_mismatch", {"index_cell_read": index_read})
    index_bbox = _geometry(index_cell)
    target_bbox = _geometry(target_cell)
    target_grid_bbox = _geometry(target_grid_cell)
    if index_bbox is None or target_bbox is None or target_grid_bbox is None:
        return abstain("printed_index_or_transect_cell_geometry_unavailable")
    if any(abs(a - b) > 2.0 for a, b in zip(target_bbox, target_grid_bbox)):
        return abstain("transect_cell_geometry_mismatch")
    index_bounds = (index_bbox[0], index_bbox[2])
    data_bounds = col_bounds[target_col]
    index_width = index_bounds[1] - index_bounds[0]
    if (len(index_bounds) != 2 or len(data_bounds) != 2 or index_width < 15
            or index_bounds[1] > data_bounds[0] + 1.5):
        return abstain("separate_physical_index_gutter_unverified")
    if isinstance(index_column, dict):
        try:
            measured_gutter = [float(index_column["x1"]), float(index_column["x2"])]
        except (KeyError, TypeError, ValueError):
            return abstain("printed_index_gutter_geometry_unavailable")
        if (not all(math.isfinite(value) for value in measured_gutter)
                or measured_gutter[1] <= measured_gutter[0]
                or abs(measured_gutter[0] - index_bounds[0]) > 2.0
                or measured_gutter[1] < index_bounds[1] - 2.0):
            return abstain("printed_index_gutter_cell_mismatch", {
                "measured_index_gutter": measured_gutter,
                "printed_index_cell_bounds": list(index_bounds),
            })
    if not text.startswith(row_text) or len(text) <= len(row_text):
        return abstain("reading_does_not_contain_a_nonempty_index_prefix")
    suffix = text[len(row_text):]
    if not re.fullmatch(r"\d+", suffix):
        return abstain("suffix_not_a_numeric_transect")
    bbox = _geometry(target_cell)
    gray = _gray(table_image)
    if bbox is None or gray is None:
        return abstain("target_cell_image_or_geometry_unavailable")
    bx1_cell, by1_cell, bx2_cell, by2_cell = bbox
    row_y1, row_y2 = row_bounds[target_row]
    row_height = row_y2 - row_y1
    boxes = []
    for box in page_ocr_boxes or []:
        if _string(box.get("text")) != text:
            continue
        box_bbox = box.get("bbox")
        if not isinstance(box_bbox, (list, tuple)) or len(box_bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(value) for value in box_bbox]
        except (TypeError, ValueError):
            continue
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        overlap_y = max(0.0, min(y2, row_y2) - max(y1, row_y1))
        if (x2 > index_bounds[1] and x1 < data_bounds[1]
                and index_bounds[0] <= center_x <= data_bounds[1]
                and row_y1 <= center_y <= row_y2
                and overlap_y >= row_height * 0.75):
            boxes.append({"text": text, "bbox": [x1, y1, x2, y2], "confidence": _plain(box.get("conf")),
                          "center": [center_x, center_y], "row_overlap_px": overlap_y})
    if len(boxes) != 1:
        return abstain("unique_fused_stock_ocr_box_unavailable", {"matching_boxes": boxes})
    fused_box = boxes[0]
    x1, y1, x2, y2 = fused_box["bbox"]
    slot_width = (x2 - x1) / len(text)
    prefix_center = x1 + slot_width * len(row_text) / 2
    suffix_centers = [x1 + slot_width * (len(row_text) + offset + 0.5) for offset in range(len(suffix))]
    neighbor_indexes = []
    first_row = max(1, target_row - 4)
    last_row = min(len(row_bounds) - 1, target_row + 4)
    for neighbor_row in range(first_row, last_row + 1):
        if neighbor_row == target_row:
            continue
        ny1, ny2 = row_bounds[neighbor_row]
        matches = []
        for box in page_ocr_boxes or []:
            if _string(box.get("text")) != str(neighbor_row):
                continue
            neighbor_bbox = box.get("bbox")
            if not isinstance(neighbor_bbox, (list, tuple)) or len(neighbor_bbox) != 4:
                continue
            try:
                ox1, oy1, ox2, oy2 = [float(value) for value in neighbor_bbox]
            except (TypeError, ValueError):
                continue
            center_x, center_y = (ox1 + ox2) / 2, (oy1 + oy2) / 2
            if (index_bounds[0] <= center_x <= index_bounds[1]
                    and ny1 <= center_y <= ny2):
                matches.append({"row": neighbor_row, "center_x": center_x, "center_y": center_y,
                                "width_px": ox2 - ox1, "height_px": oy2 - oy1,
                                "bbox": [ox1, oy1, ox2, oy2]})
        if matches:
            neighbor_indexes.append(matches[0])
    neighbor_indexes.sort(key=lambda item: abs(item["row"] - target_row))
    neighbor_indexes = neighbor_indexes[:4]
    if len(neighbor_indexes) < 2:
        return abstain("neighboring_printed_index_spacing_unavailable", {"neighbor_indexes": neighbor_indexes})
    expected_index_x = float(np.median([item["center_x"] for item in neighbor_indexes]))
    median_index_width = float(np.median([item["width_px"] for item in neighbor_indexes]))
    prefix_tolerance = max(6.0, index_width * 0.14, median_index_width * 0.35)
    if (not index_bounds[0] <= prefix_center <= index_bounds[1]
            or abs(prefix_center - expected_index_x) > prefix_tolerance):
        return abstain("prefix_position_not_aligned_to_printed_index_gutter", {
            "fused_box": fused_box, "prefix_center_x": prefix_center,
            "neighbor_indexes": neighbor_indexes, "expected_index_center_x": expected_index_x,
            "prefix_tolerance_px": prefix_tolerance,
        })
    if any(not data_bounds[0] <= center <= data_bounds[1] for center in suffix_centers):
        return abstain("suffix_character_positions_not_in_transect_cell", {
            "fused_box": fused_box, "prefix_center_x": prefix_center,
            "suffix_centers_x": suffix_centers, "neighbor_indexes": neighbor_indexes,
        })
    cell_x1, cell_y1, cell_x2, cell_y2 = [int(round(value)) for value in bbox]
    margin_x = max(3, int(round((cell_x2 - cell_x1) * 0.05)))
    margin_y = max(3, int(round((cell_y2 - cell_y1) * 0.07)))
    ink = gray[cell_y1 + margin_y:cell_y2 - margin_y, cell_x1 + margin_x:cell_x2 - margin_x] < 180
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    minimum_area = max(18, int(round(ink.size * 0.003)))
    glyph_components = []
    for label in range(1, count):
        left, top, component_width, component_height, area = [int(value) for value in stats[label]]
        if area < minimum_area:
            continue
        glyph_components.append({
            "bbox": [left, top, left + component_width, top + component_height],
            "center_x": float(cell_x1 + margin_x + centroids[label][0]),
            "size_px": [component_width, component_height],
            "area_px": area,
        })
    glyph_components.sort(key=lambda item: item["center_x"])
    if len(glyph_components) != len(suffix):
        return abstain("transect_stroke_components_do_not_match_suffix_length", {
            "fused_box": fused_box, "prefix_center_x": prefix_center,
            "suffix": suffix, "suffix_centers_x": suffix_centers,
            "neighbor_indexes": neighbor_indexes, "data_glyph_components": glyph_components,
            "minimum_component_area_px": minimum_area,
        })
    component_tolerance = max(8.0, (data_bounds[1] - data_bounds[0]) * 0.18)
    component_deltas = [abs(component["center_x"] - center)
                        for component, center in zip(glyph_components, suffix_centers)]
    if any(delta > component_tolerance for delta in component_deltas):
        return abstain("transect_strokes_do_not_align_with_suffix_slots", {
            "fused_box": fused_box, "prefix_center_x": prefix_center,
            "suffix": suffix, "suffix_centers_x": suffix_centers,
            "neighbor_indexes": neighbor_indexes, "data_glyph_components": glyph_components,
            "component_center_deltas_px": component_deltas,
            "component_tolerance_px": component_tolerance,
        })
    result_evidence = {
        **evidence,
        "index_column": index_col,
        "transect_column": target_col,
        "index_gutter_bounds": list(index_bounds),
        "measured_index_gutter": _plain(index_column) if isinstance(index_column, dict) else None,
        "transect_bounds": list(data_bounds),
        "index_cell_read": index_read,
        "fused_ocr_box": fused_box,
        "prefix_center_x": prefix_center,
        "neighbor_indexes": neighbor_indexes,
        "expected_index_center_x": expected_index_x,
        "prefix_tolerance_px": prefix_tolerance,
        "suffix": suffix,
        "suffix_character_centers_x": suffix_centers,
        "data_glyph_components": glyph_components,
        "component_center_deltas_px": component_deltas,
        "component_tolerance_px": component_tolerance,
        "minimum_component_area_px": minimum_area,
        "separate_physical_gutter": True,
    }
    return {"action": "correct", "value": suffix,
            "reason": "printed_index_prefix_separated_from_transect_strokes", "evidence": _plain(result_evidence)}


def _grid_cells(grid):
    result = {}
    for cell in (grid or {}).get("cells", []):
        try:
            row, col = int(cell.get("row", -1)), int(cell.get("col", -1))
        except (TypeError, ValueError):
            continue
        result[(row, col)] = cell
    return result


def _grid_cell_unique(grid, row, column):
    matches = []
    for cell in (grid or {}).get("cells", []):
        try:
            if int(cell.get("row", -1)) == int(row) and int(cell.get("col", -1)) == int(column):
                matches.append(cell)
        except (AttributeError, TypeError, ValueError):
            continue
    return matches[0] if len(matches) == 1 else None


def _header_semantic(cell):
    values = [_compact(cell.get(name)) for name in ("text_page", "text") if _string(cell.get(name))]
    if not values:
        return None
    semantics = []
    for value in values:
        if value == "TRANSECT":
            semantics.append("TRANSECT")
        elif value in {"SIDENORS", "SIDENS", "SIDESN"}:
            semantics.append("SIDE_N_OR_S")
        else:
            return None
    return semantics[0] if len(set(semantics)) == 1 else None


def resolve_frond_layout(grid):
    try:
        header_row = int(grid.get("header_row", -1)) if isinstance(grid, dict) else -1
    except (TypeError, ValueError):
        return None
    if not isinstance(grid, dict):
        return None
    row_bounds = grid.get("row_bounds") or []
    col_bounds = grid.get("col_bounds") or []
    if header_row < 0 or header_row + 1 >= len(row_bounds) or len(col_bounds) < 2:
        return None
    try:
        x_ranges = [tuple(float(value) for value in bounds) for bounds in col_bounds]
        y_ranges = [tuple(float(value) for value in bounds) for bounds in row_bounds]
    except (TypeError, ValueError):
        return None
    if any(len(item) != 2 or not all(math.isfinite(value) for value in item) or item[1] <= item[0]
           for item in x_ranges + y_ranges):
        return None
    header_cells_by_column = {}
    semantic_headers = {"TRANSECT": [], "SIDE_N_OR_S": []}
    for cell in grid.get("cells", []):
        try:
            row, column = int(cell.get("row", -1)), int(cell.get("col", -1))
        except (AttributeError, TypeError, ValueError):
            continue
        if row != header_row:
            continue
        if column < 0 or column >= len(x_ranges):
            return None
        header_cells_by_column.setdefault(column, []).append(cell)
        semantic = _header_semantic(cell)
        if semantic:
            semantic_headers[semantic].append((column, cell))
    if any(len(items) != 1 for items in header_cells_by_column.values()):
        return None
    if any(len(semantic_headers[name]) != 1 for name in semantic_headers):
        return None
    transect_column, transect_header = semantic_headers["TRANSECT"][0]
    side_column, side_header = semantic_headers["SIDE_N_OR_S"][0]
    if side_column != transect_column + 1:
        return None
    transect_bounds = x_ranges[transect_column]
    side_bounds = x_ranges[side_column]
    if abs(transect_bounds[1] - side_bounds[0]) > 1.5:
        return None
    for column, header_cell in ((transect_column, transect_header), (side_column, side_header)):
        header_bbox = _geometry(header_cell)
        if header_bbox is None:
            return None
        expected_bbox = [x_ranges[column][0], y_ranges[header_row][0],
                         x_ranges[column][1], y_ranges[header_row][1]]
        if any(abs(left - right) > 2.0 for left, right in zip(header_bbox, expected_bbox)):
            return None
    return {
        "header_row": header_row,
        "transect_column": transect_column,
        "side_column": side_column,
        "transect_header": _string(transect_header.get("text_page") or transect_header.get("text")),
        "side_header": _string(side_header.get("text_page") or side_header.get("text")),
        "col_bounds": [list(bounds) for bounds in x_ranges],
        "row_bounds": y_ranges,
    }


def _layout(grid, field, physical_col=None):
    layout = resolve_frond_layout(grid)
    if layout is None or field not in {"TRANSECT", "SIDE_N_OR_S"}:
        return None
    expected_col = layout["transect_column"] if field == "TRANSECT" else layout["side_column"]
    if physical_col is not None:
        try:
            if int(physical_col) != expected_col:
                return None
        except (TypeError, ValueError):
            return None
    return {
        **layout,
        "physical_column": expected_col,
        "field": field,
        "x_bounds": layout["col_bounds"][expected_col],
    }


def _gray(image):
    if image is None:
        return None
    if isinstance(image, str):
        image = cv2.imread(image, cv2.IMREAD_COLOR)
    if image is None or not isinstance(image, np.ndarray):
        return None
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return None


def _segments(binary, width, height):
    threshold = max(5, int(round(min(width, height) * 0.11)))
    min_length = max(6, int(round(height * 0.13)))
    max_gap = max(3, int(round(height * 0.11)))
    lines = cv2.HoughLinesP(binary, 1, np.pi / 180, threshold, minLineLength=min_length, maxLineGap=max_gap)
    if lines is None:
        return []
    return [tuple(int(value) for value in line) for line in lines.reshape(-1, 4)]


def _local_arrow(image, bbox):
    geometry = _geometry({"bbox": bbox})
    gray = _gray(image)
    if geometry is None or gray is None:
        return {"supported": False, "reason": "missing_image_or_geometry"}
    x1, y1, x2, y2 = [int(round(value)) for value in geometry]
    x1, x2 = max(0, x1), min(gray.shape[1], x2)
    y1, y2 = max(0, y1), min(gray.shape[0], y2)
    if x2 - x1 < 24 or y2 - y1 < 24:
        return {"supported": False, "reason": "cell_too_small"}
    cell = gray[y1:y2, x1:x2]
    height, width = cell.shape[:2]
    margin_x = max(2, int(round(width * 0.055)))
    roi = cell[1:-1, margin_x:width - margin_x]
    roi_h, roi_w = roi.shape[:2]
    if roi_h < 14 or roi_w < 18:
        return {"supported": False, "reason": "cell_interior_too_small"}
    binary = (roi < 215).astype(np.uint8) * 255
    row_coverage = np.mean(binary > 0, axis=1)
    border_rows = np.flatnonzero(row_coverage >= 0.64)
    for y in border_rows:
        binary[y, :] = 0
    segments = _segments(binary, roi_w, roi_h)
    vertical = []
    diagonals = []
    for ax, ay, bx, by in segments:
        dx, dy = bx - ax, by - ay
        adx, ady = abs(dx), abs(dy)
        if ady >= max(6, roi_h * 0.17) and adx <= max(5, ady * 0.18):
            center_x = (ax + bx) / 2
            vertical.append({"x": center_x, "top": min(ay, by), "bottom": max(ay, by), "length": ady, "segment": [ax, ay, bx, by]})
        is_diagonal = (adx >= max(3, roi_w * 0.035) and ady >= max(2, roi_h * 0.04)
                       and 0.10 <= ady / max(adx, 1) <= 5.0)
        is_short_steep_branch = (ady >= max(4, roi_h * 0.08) and ady <= roi_h * 0.25
                                 and adx <= max(2, roi_w * 0.025))
        if is_diagonal or is_short_steep_branch:
            diagonals.append({"segment": [ax, ay, bx, by]})
    branches = []
    junction_tolerance = max(5.0, roi_h * 0.25)
    for item in diagonals:
        ax, ay, bx, by = item["segment"]
        if ay >= by:
            low = (ax, ay)
            high = (bx, by)
        else:
            low = (bx, by)
            high = (ax, ay)
        if low[1] < roi_h * 0.57 or high[1] > low[1] + roi_h * 0.02:
            continue
        if low[1] - high[1] < roi_h * 0.04:
            continue
        branches.append({"tip": (float(low[0]), float(low[1])), "outer": (float(high[0]), float(high[1])), "segment": item["segment"]})
    head_pair = None
    for i, first in enumerate(branches):
        for second in branches[i + 1:]:
            p1, p2 = first["tip"], second["tip"]
            tip_x = (p1[0] + p2[0]) / 2
            tip_y = (p1[1] + p2[1]) / 2
            left, right = sorted((first["outer"], second["outer"]), key=lambda point: point[0])
            if abs(p1[0] - p2[0]) > junction_tolerance or abs(p1[1] - p2[1]) > junction_tolerance:
                continue
            if left[0] >= tip_x - roi_w * 0.035 or right[0] <= tip_x + roi_w * 0.035:
                continue
            branch_lifts = [tip_y - left[1], tip_y - right[1]]
            if min(branch_lifts) < roi_h * 0.04 or max(branch_lifts) < roi_h * 0.12:
                continue
            head_pair = {"tip": [tip_x, tip_y], "branches": [first["segment"], second["segment"]]}
            break
        if head_pair:
            break
    if not head_pair:
        return {
            "supported": False,
            "reason": "two_sided_down_head_not_found",
            "cell_bbox": [x1, y1, x2, y2],
            "roi_shape": [roi_h, roi_w],
            "segments": [list(line) for line in segments],
        }
    tip_x, tip_y = head_pair["tip"]
    near_shaft = [
        line for line in vertical
        if abs(line["x"] - tip_x) <= roi_w * 0.20
        and line["top"] <= tip_y - roi_h * 0.16
        and line["bottom"] >= tip_y - max(6, roi_h * 0.22)
    ]
    if not near_shaft:
        return {
            "supported": False,
            "reason": "head_without_same_cell_shaft",
            "cell_bbox": [x1, y1, x2, y2],
            "roi_shape": [roi_h, roi_w],
            "head": head_pair,
            "vertical_segments": [line["segment"] for line in vertical],
        }
    shaft = max(near_shaft, key=lambda line: line["length"])
    return {
        "supported": True,
        "reason": "same_cell_shaft_and_two_sided_down_head",
        "cell_bbox": [x1, y1, x2, y2],
        "roi_shape": [roi_h, roi_w],
        "shaft": shaft["segment"],
        "head": head_pair,
        "segments": [list(line) for line in segments],
    }


def _residual_ink(image, bbox, arrow_features):
    gray = _gray(image)
    geometry = _geometry({"bbox": bbox})
    if gray is None or geometry is None or not arrow_features.get("supported"):
        return {"supported": False, "reason": "arrow_geometry_or_image_unavailable"}
    x1, y1, x2, y2 = [int(round(value)) for value in geometry]
    x1, x2 = max(0, x1), min(gray.shape[1], x2)
    y1, y2 = max(0, y1), min(gray.shape[0], y2)
    cell = gray[y1:y2, x1:x2]
    height, width = cell.shape[:2]
    margin_x = max(2, int(round(width * 0.055)))
    roi = cell[1:-1, margin_x:width - margin_x]
    roi_h, roi_w = roi.shape[:2]
    if roi_h < 14 or roi_w < 18:
        return {"supported": False, "reason": "cell_interior_too_small"}
    binary = (roi < 215).astype(np.uint8) * 255
    row_coverage = np.mean(binary > 0, axis=1)
    border_rows = np.flatnonzero(row_coverage >= 0.64)
    binary[border_rows, :] = 0
    binary[0, :] = 0
    binary[-1, :] = 0
    column_coverage = np.mean(binary > 0, axis=0)
    edge_width = max(2, int(round(roi_w * 0.08)))
    border_columns = [
        index for index in range(roi_w)
        if (index < edge_width or index >= roi_w - edge_width) and column_coverage[index] >= 0.64
    ]
    binary[:, border_columns] = 0
    path_mask = np.zeros_like(binary)
    shaft = arrow_features.get("shaft")
    head = arrow_features.get("head") or {}
    branches = head.get("branches") or []
    if not isinstance(shaft, (list, tuple)) or len(shaft) != 4 or len(branches) != 2:
        return {"supported": False, "reason": "measured_shaft_or_head_incomplete"}
    thickness = max(7, int(round(min(roi_h, roi_w) * 0.14)))
    cv2.line(path_mask, tuple(int(value) for value in shaft[:2]), tuple(int(value) for value in shaft[2:]), 255, thickness, cv2.LINE_AA)
    for branch in branches:
        if not isinstance(branch, (list, tuple)) or len(branch) != 4:
            return {"supported": False, "reason": "measured_head_branch_incomplete"}
        cv2.line(path_mask, tuple(int(value) for value in branch[:2]), tuple(int(value) for value in branch[2:]), 255, thickness, cv2.LINE_AA)
    shaft_x = (float(shaft[0]) + float(shaft[2])) / 2
    shaft_top, shaft_bottom = sorted((float(shaft[1]), float(shaft[3])))
    shaft_segments = []
    for segment in arrow_features.get("segments", []):
        if not isinstance(segment, (list, tuple)) or len(segment) != 4:
            continue
        ax, ay, bx, by = [float(value) for value in segment]
        dx, dy = abs(bx - ax), abs(by - ay)
        top, bottom = sorted((ay, by))
        overlap = max(0.0, min(bottom, shaft_bottom) - max(top, shaft_top))
        center_x = (ax + bx) / 2
        if (dy >= max(6.0, roi_h * 0.12) and dx <= max(5.0, dy * 0.18)
                and abs(center_x - shaft_x) <= roi_w * 0.14
                and overlap >= roi_h * 0.12):
            cv2.line(path_mask, (int(round(ax)), int(round(ay))), (int(round(bx)), int(round(by))), 255, thickness, cv2.LINE_AA)
            shaft_segments.append([int(round(value)) for value in segment])
    path_mask = cv2.dilate(path_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    residual = cv2.bitwise_and(binary, cv2.bitwise_not(path_mask))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((residual > 0).astype(np.uint8), 8)
    minimum_area = max(8, int(round(roi_h * roi_w * 0.001)))
    components = []
    for label in range(1, count):
        left, top, component_width, component_height, area = [int(value) for value in stats[label]]
        if area < minimum_area:
            continue
        components.append({
            "bbox": [left, top, left + component_width, top + component_height],
            "size_px": [component_width, component_height],
            "area_px": area,
        })
    residual_pixels = int(np.count_nonzero(residual))
    independent = bool(components)
    return {
        "supported": True,
        "independent_ink": independent,
        "reason": "residual_component_outside_measured_arrow" if independent else "no_residual_component_outside_measured_arrow",
        "cell_bbox": [x1, y1, x2, y2],
        "roi_origin_px": [x1 + margin_x, y1 + 1],
        "roi_shape": [roi_h, roi_w],
        "threshold": 215,
        "path_mask_thickness_px": thickness,
        "measured_shaft_segments_masked": shaft_segments,
        "minimum_component_area_px": minimum_area,
        "binary_ink_pixels_before_mask": int(np.count_nonzero(binary)),
        "residual_ink_pixels": residual_pixels,
        "residual_ink_fraction": float(residual_pixels / max(1, np.count_nonzero(binary))),
        "components": components,
    }


def _run_list(arrow_inputs, page, table, physical_col):
    data = None
    for key, value in (arrow_inputs or {}).items():
        if _table_key(key) == (str(page), str(table)):
            data = value
            break
    runs = data.get("runs", []) if isinstance(data, dict) else (data or [])
    result = []
    for run in runs:
        try:
            if int(run.get("col", -1)) != physical_col:
                continue
            y1, y2 = float(run.get("y1")), float(run.get("y2"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(y1) and math.isfinite(y2) and y2 > y1:
            result.append({"col": physical_col, "y1": y1, "y2": y2})
    return result


def _run_overlap(run, bbox):
    return max(0.0, min(float(bbox[3]), run["y2"]) - max(float(bbox[1]), run["y1"]))


def _mark_map(marks):
    result = {}
    for item in marks or []:
        try:
            index = item.get("frame_index")
            column = item.get("id", {}).get("column") or item.get("column") or item.get("field")
        except AttributeError:
            continue
        if index is not None and column is not None:
            result[(_index_key(index), str(column))] = item
    return result


def _mark_for(mark_map, index, column):
    return mark_map.get((_index_key(index), str(column)), {})


def _candidate_value(candidate, index, column):
    try:
        return _string(candidate.at[index, column])
    except (KeyError, AttributeError, TypeError):
        return ""


def _frame_value(frame, index, column):
    try:
        return _string(frame.at[index, column])
    except (KeyError, AttributeError, TypeError):
        return ""


def _row_metadata(row):
    return str(row.get("_page", "")), str(row.get("_table", "")), str(row.get("_row", ""))


def _mark_kind(mark):
    return _compact(mark.get("mark_class", "")).lower()


def _direct_source(field, raw, candidate_value, mark):
    if not raw or not _valid_value(field, candidate_value) or not _valid_value(field, raw):
        return False
    kind = _mark_kind(mark)
    action = _compact(mark.get("action", "")).lower()
    if kind == "written":
        return True
    if kind == "arrowoverwrite":
        return action in {"keep", "correct"}
    return False


def _target_candidate(field, raw, candidate_value, mark):
    kind = _mark_kind(mark)
    action = _compact(mark.get("action", "")).lower()
    if kind in {"written", "dash", "blank"}:
        return False
    if kind == "arrowoverwrite" and action == "keep" and _valid_value(field, raw or candidate_value):
        return False
    if _valid_value(field, candidate_value):
        return False
    if kind not in {"arrow", "arrowoverwrite", "uncertain"}:
        return False
    return True


def _ocr_box_reliability(cell_info, source_bbox, field):
    boxes = cell_info.get("page_ocr_boxes") or []
    sx1, sy1, sx2, sy2 = source_bbox
    width, height = sx2 - sx1, sy2 - sy1
    matches = []
    raw = _string(cell_info.get("raw_value", ""))
    for box in boxes:
        bbox = box.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            bx1, by1, bx2, by2 = [float(value) for value in bbox]
        except (TypeError, ValueError):
            continue
        center_x, center_y = (bx1 + bx2) / 2, (by1 + by2) / 2
        same_read = not raw or _string(box.get("text")).upper() == raw.upper()
        if not same_read or not (sx1 <= center_x <= sx2 and sy1 <= center_y <= sy2):
            continue
        overhang = {
            "left": max(0.0, sx1 - bx1),
            "top": max(0.0, sy1 - by1),
            "right": max(0.0, bx2 - sx2),
            "bottom": max(0.0, by2 - sy2),
        }
        matches.append({
            "text": _string(box.get("text")),
            "confidence": _plain(box.get("conf")),
            "bbox": [bx1, by1, bx2, by2],
            "cell_bbox": [sx1, sy1, sx2, sy2],
            "overhang_px": overhang,
            "cell_size_px": [width, height],
        })
    threshold_x = max(2.0, width * 0.08)
    threshold_y = max(2.0, height * 0.08)
    extended_x = max(3.0, width * 0.15)
    extended_y = max(3.0, height * 0.15)
    over_primary = any(
        item["overhang_px"][edge] > (threshold_x if edge in {"left", "right"} else threshold_y)
        for item in matches for edge in ("left", "top", "right", "bottom")
    )
    beyond_extended = any(
        item["overhang_px"][edge] > (extended_x if edge in {"left", "right"} else extended_y)
        for item in matches for edge in ("left", "top", "right", "bottom")
    )
    minor_side_top_overhang = (
        field == "SIDE_N_OR_S" and raw.upper() in {"N", "S"} and bool(matches)
        and all(
            item["overhang_px"]["top"] <= extended_y
            and item["overhang_px"]["left"] <= threshold_x
            and item["overhang_px"]["right"] <= threshold_x
            and item["overhang_px"]["bottom"] <= threshold_y
            for item in matches
        )
    )
    confidence_floor = (0.75 if minor_side_top_overhang else 0.95) if field == "SIDE_N_OR_S" else 0.99
    confidence_values = [
        float(item["confidence"])
        for item in matches
        if isinstance(item.get("confidence"), (int, float)) and math.isfinite(float(item["confidence"]))
    ]
    confidence_ok = bool(confidence_values) and min(confidence_values) >= confidence_floor
    unreliable = beyond_extended or (over_primary and not confidence_ok)
    return {
        "reliable": bool(matches) and not unreliable,
        "reason": "ocr_box_overhangs_source_cell" if unreliable else "matching_ocr_box_within_extended_cell_bounds" if over_primary else "matching_ocr_box_inside_source_cell" if matches else "source_ocr_box_unavailable",
        "threshold_px": {"x": threshold_x, "y": threshold_y},
        "extended_threshold_px": {"x": extended_x, "y": extended_y},
        "confidence_floor_when_overhanging": confidence_floor,
        "minor_side_top_overhang_accepted": bool(minor_side_top_overhang and over_primary and not beyond_extended and confidence_ok),
        "boxes": matches,
    }


def _neighbor_written_overhangs(frame, candidate, column, field, target_row, target_bbox,
                                index_by_row, info_by_row, cell_by_row, mark_map):
    neighbor_row = target_row + 1
    neighbor_index = index_by_row.get(neighbor_row)
    neighbor_info = info_by_row.get(neighbor_row)
    neighbor_cell = cell_by_row.get(neighbor_row)
    if neighbor_index is None or neighbor_info is None or neighbor_cell is None:
        return []
    raw = _frame_value(frame, neighbor_index, column)
    value = _candidate_value(candidate, neighbor_index, column)
    mark = _mark_for(mark_map, neighbor_index, column)
    if not _direct_source(field, raw, value, mark):
        return []
    neighbor_bbox = _geometry(neighbor_cell)
    if neighbor_bbox is None or abs(neighbor_bbox[1] - target_bbox[3]) > 2.0:
        return []
    reliability = _ocr_box_reliability({**neighbor_info, "raw_value": raw}, neighbor_bbox, field)
    if not reliability.get("reliable") or not reliability.get("minor_side_top_overhang_accepted"):
        return []
    result = []
    for box in reliability.get("boxes", []):
        x1, y1, x2, y2 = box["bbox"]
        extension = max(0.0, neighbor_bbox[1] - y1)
        overlap = max(0.0, min(target_bbox[3], y2) - max(target_bbox[1], y1))
        if extension <= 0 or overlap <= 0 or abs(extension - overlap) > 2.0:
            continue
        result.append({
            "row": neighbor_row,
            "index": _plain(neighbor_index),
            "value": value,
            "cell_bbox": neighbor_bbox,
            "ocr_bbox": box["bbox"],
            "confidence": box["confidence"],
            "overhang_px": box["overhang_px"],
            "reliability_reason": reliability["reason"],
        })
    return result


def _explain_neighbor_overhang_residuals(residual_ink, neighbor_overhangs):
    if not residual_ink.get("supported") or not residual_ink.get("components") or not neighbor_overhangs:
        return residual_ink
    try:
        origin_x, origin_y = [float(value) for value in residual_ink["roi_origin_px"]]
    except (KeyError, TypeError, ValueError):
        return residual_ink
    explained = []
    unexplained = []
    for component in residual_ink["components"]:
        left, top, right, bottom = [float(value) for value in component["bbox"]]
        page_bbox = [origin_x + left, origin_y + top, origin_x + right, origin_y + bottom]
        matches = []
        for neighbor in neighbor_overhangs:
            nx1, ny1, nx2, _ = neighbor["cell_bbox"]
            ox1, oy1, ox2, _ = neighbor["ocr_bbox"]
            extension_box = [ox1, oy1, ox2, ny1]
            if (page_bbox[0] >= extension_box[0] - 1.0
                    and page_bbox[1] >= extension_box[1] - 1.0
                    and page_bbox[2] <= extension_box[2] + 1.0
                    and page_bbox[3] <= extension_box[3] + 1.0):
                matches.append({**neighbor, "extension_bbox": extension_box})
        if matches:
            explained.append({**component, "page_bbox": page_bbox, "neighbor_evidence": matches})
        else:
            unexplained.append({**component, "page_bbox": page_bbox})
    residual_ink["neighbor_overhang_components"] = explained
    residual_ink["unexplained_components"] = unexplained
    residual_ink["independent_ink"] = bool(unexplained)
    if explained and not unexplained:
        residual_ink["reason"] = "residual_components_explained_by_neighbor_written_ocr_overhang"
    elif unexplained:
        residual_ink["reason"] = "residual_component_outside_measured_arrow"
    return residual_ink


def _cell_key(page, table, row, column):
    return str(page), str(table), str(row), str(column)


def _event(frame, candidate, cells, arrow_inputs, mark_map, field, column, table_key,
           target_index, target_row, source_index, source_row, layout, source_reliability,
           arrow_features, residual_ink, path_rows, stop):
    target_info = cells[_cell_key(*table_key, target_row, column)]
    target_cell = target_info.get("cell", {})
    target_bbox = _geometry(target_cell)
    run_evidence = []
    for run in _run_list(arrow_inputs, table_key[0], table_key[1], layout["physical_column"]):
        overlap = _run_overlap(run, target_bbox)
        if overlap > 0:
            run_evidence.append({"col": run["col"], "y1": run["y1"], "y2": run["y2"], "overlap_px": overlap})
    source_value = _candidate_value(candidate, source_index, column)
    allow_repeat = source_reliability.get("reliable", False) and _valid_value(field, source_value)
    reason = "verified_same_field_arrow_path" if allow_repeat else source_reliability.get("reason", "source_value_unavailable")
    source_mark = _mark_for(mark_map, source_index, column)
    target_mark = _mark_for(mark_map, target_index, column)
    evidence = {
        "survey": "FROND_DENSITY",
        "field": field,
        "layout": _plain(layout),
        "target": {
            "index": _plain(target_index),
            "row": target_row,
            "physical_column": layout["physical_column"],
            "bbox": _plain(target_bbox),
            "raw": _frame_value(frame, target_index, column),
            "candidate": _candidate_value(candidate, target_index, column),
            "mark_class": _string(target_mark.get("mark_class")),
            "mark_action": _string(target_mark.get("action")),
            "arrow_geometry": _plain(arrow_features),
            "saved_arrow_run_overlap": run_evidence,
        },
        "source": {
            "index": _plain(source_index),
            "row": source_row,
            "raw": _frame_value(frame, source_index, column),
            "candidate": source_value,
            "mark_class": _string(source_mark.get("mark_class")),
            "mark_action": _string(source_mark.get("action")),
            "reliability": _plain(source_reliability),
        },
        "path": _plain(path_rows),
        "stop": _plain(stop),
    }
    if residual_ink.get("supported"):
        independent = bool(residual_ink.get("independent_ink"))
        evidence["target"]["independent_ink"] = independent
        evidence["target"]["direct_mark"] = independent
        evidence["target"]["residual_ink_scan"] = _plain(residual_ink)
    return {
        "frame_index": _plain(target_index),
        "column": str(column),
        "source_index": _plain(source_index),
        "allow_repeat": bool(allow_repeat),
        "reason": reason,
        "evidence": evidence,
    }


def detect_frond_paths(*, frame, candidate, field_report, cells, context, arrow_inputs, marks):
    if _survey(context) != "FRONDDENSITY" or frame is None or candidate is None:
        return []
    if not hasattr(frame, "iterrows") or not hasattr(candidate, "at"):
        return []
    marks_by_cell = _mark_map(marks)
    rows_by_table = {}
    frame_rows = {}
    for index, row in frame.iterrows():
        page, table, row_id = _row_metadata(row)
        row_number = _row_number(row_id)
        if row_number is None:
            continue
        frame_rows[(page, table, row_id)] = index
        rows_by_table.setdefault((page, table), []).append((row_number, index, row))
    events = []
    for column in (field_report or {}):
        field = _compact(column)
        if field not in {"TRANSECT", "SIDENORS"} or column not in frame.columns:
            continue
        field_alias = "SIDE_N_OR_S" if field == "SIDENORS" else "TRANSECT"
        for table_key, table_rows in rows_by_table.items():
            table_cells = []
            grid = None
            table_image = None
            for row_number, index, row in table_rows:
                page, table, row_id = _row_metadata(row)
                cell_info = cells.get(_cell_key(page, table, row_id, column)) or {}
                cell = cell_info.get("cell") or {}
                try:
                    cell_col = int(cell.get("col", -1))
                except (TypeError, ValueError):
                    continue
                cell_grid = cell_info.get("grid")
                if not isinstance(cell_grid, dict):
                    continue
                if grid is None:
                    grid = cell_grid
                    table_image = cell_info.get("table_image")
                table_cells.append((row_number, index, row, cell_info, cell, cell_col))
            if not table_cells or grid is None or table_image is None:
                continue
            layout = _layout(grid, field_alias)
            if layout is None:
                continue
            expected_col = layout["physical_column"]
            eligible_rows = [item[:5] for item in table_cells if item[5] == expected_col]
            if not eligible_rows:
                continue
            layout_signature = (layout["header_row"], layout["transect_column"],
                                layout["side_column"], layout["col_bounds"], layout["row_bounds"])
            row_layouts = [_layout(item[3].get("grid"), field_alias, expected_col)
                           for item in eligible_rows]
            if any(item is None for item in row_layouts) or any(
                (item["header_row"], item["transect_column"], item["side_column"],
                 item["col_bounds"], item["row_bounds"]) != layout_signature
                for item in row_layouts
            ):
                continue
            row_bounds = layout["row_bounds"]
            if len({item[0] for item in eligible_rows}) != len(eligible_rows):
                continue
            eligible_rows.sort(key=lambda item: item[0])
            index_by_row = {item[0]: item[1] for item in eligible_rows}
            info_by_row = {item[0]: item[3] for item in eligible_rows}
            cell_by_row = {item[0]: item[4] for item in eligible_rows}
            grid_row_by_row = {}
            row_offsets = set()
            for row, cell in cell_by_row.items():
                try:
                    grid_row = int(cell.get("row", -1))
                except (AttributeError, TypeError, ValueError):
                    continue
                if grid_row != layout["header_row"] + row or grid_row >= len(row_bounds):
                    continue
                grid_row_by_row[row] = grid_row
                row_offsets.add(grid_row - row)
            if len(grid_row_by_row) != len(cell_by_row) or len(row_offsets) != 1:
                continue
            if any(_geometry(cell_by_row[row]) is None for row in index_by_row):
                continue
            for target_row, target_index, target_frame_row, target_info, target_cell in eligible_rows:
                grid_row = grid_row_by_row.get(target_row)
                if target_row <= 0 or grid_row is None or grid_row >= len(row_bounds):
                    continue
                if target_cell.get("split"):
                    continue
                raw = _frame_value(frame, target_index, column)
                current = _candidate_value(candidate, target_index, column)
                target_mark = _mark_for(marks_by_cell, target_index, column)
                if not _target_candidate(field_alias, raw, current, target_mark):
                    continue
                target_bbox = _geometry(target_cell)
                target_grid_cell = _grid_cell_unique(grid, grid_row, expected_col)
                if target_bbox is None or target_grid_cell is None:
                    continue
                grid_bbox = _geometry(target_grid_cell)
                if grid_bbox is None or any(abs(a - b) > 2.0 for a, b in zip(target_bbox, grid_bbox)):
                    continue
                arrow_features = _local_arrow(table_image, target_bbox)
                if not arrow_features.get("supported"):
                    continue
                residual_ink = _residual_ink(table_image, target_bbox, arrow_features)
                neighbor_overhangs = _neighbor_written_overhangs(
                    frame, candidate, column, field_alias, target_row, target_bbox,
                    index_by_row, info_by_row, cell_by_row, marks_by_cell,
                )
                residual_ink = _explain_neighbor_overhang_residuals(residual_ink, neighbor_overhangs)
                source = None
                for source_row in range(target_row - 1, 0, -1):
                    source_index = index_by_row.get(source_row)
                    source_info = info_by_row.get(source_row)
                    source_cell = cell_by_row.get(source_row)
                    if source_index is None or source_info is None or source_cell is None:
                        break
                    source_raw = _frame_value(frame, source_index, column)
                    source_candidate = _candidate_value(candidate, source_index, column)
                    source_mark = _mark_for(marks_by_cell, source_index, column)
                    if _direct_source(field_alias, source_raw, source_candidate, source_mark):
                        source = (source_row, source_index, source_info, source_cell)
                        break
                    mark_kind = _mark_kind(source_mark)
                    if mark_kind in {"arrow", "uncertain", "blank"} or mark_kind == "arrowoverwrite":
                        continue
                    break
                if source is None:
                    continue
                source_row, source_index, source_info, source_cell = source
                source_bbox = _geometry(source_cell)
                source_reliability = _ocr_box_reliability({**source_info, "raw_value": _frame_value(frame, source_index, column)}, source_bbox, field_alias)
                source_reliability["direct_value_matches_field"] = _valid_value(field_alias, _candidate_value(candidate, source_index, column))
                if _frame_value(frame, source_index, column) != _candidate_value(candidate, source_index, column):
                    source_reliability["raw_candidate_match"] = False
                    source_reliability["reliable"] = False
                    source_reliability["reason"] = "source_raw_candidate_disagree"
                else:
                    source_reliability["raw_candidate_match"] = True
                if not source_reliability["direct_value_matches_field"]:
                    source_reliability["reliable"] = False
                    source_reliability["reason"] = "source_value_not_valid_for_field"
                path_rows = [{"row": source_row, "index": _plain(source_index), "role": "written_source", "raw": _frame_value(frame, source_index, column)}]
                if source_row + 1 < target_row:
                    runs = _run_list(arrow_inputs, table_key[0], table_key[1], expected_col)
                    path_valid = True
                    for path_row in range(source_row + 1, target_row):
                        path_index = index_by_row.get(path_row)
                        path_info = info_by_row.get(path_row)
                        path_cell = cell_by_row.get(path_row)
                        path_mark = _mark_for(marks_by_cell, path_index, column) if path_index is not None else {}
                        if path_index is None or path_info is None or path_cell is None:
                            path_valid = False
                            break
                        if _mark_kind(path_mark) not in {"arrow", "uncertain", "blank"}:
                            path_valid = False
                            break
                        path_bbox = _geometry(path_cell)
                        row_height = path_bbox[3] - path_bbox[1]
                        if not any(_run_overlap(run, path_bbox) >= row_height * 0.50 for run in runs):
                            path_valid = False
                            break
                        path_rows.append({"row": path_row, "index": _plain(path_index), "role": "shaft_path", "mark_class": _string(path_mark.get("mark_class")), "run_coverage_px": max(_run_overlap(run, path_bbox) for run in runs)})
                    if not path_valid:
                        continue
                path_rows.append({"row": target_row, "index": _plain(target_index), "role": "arrow_target", "mark_class": _string(target_mark.get("mark_class")), "arrow_geometry": arrow_features})
                next_row = target_row + 1
                stop = {"row": next_row, "kind": "table_end"}
                if next_row < len(row_bounds):
                    next_index = index_by_row.get(next_row)
                    next_cell = cell_by_row.get(next_row)
                    next_info = info_by_row.get(next_row)
                    if next_index is not None and next_cell is not None and next_info is not None:
                        next_raw = _frame_value(frame, next_index, column)
                        next_candidate = _candidate_value(candidate, next_index, column)
                        next_mark = _mark_for(marks_by_cell, next_index, column)
                        if _direct_source(field_alias, next_raw, next_candidate, next_mark):
                            stop = {"row": next_row, "index": _plain(next_index), "kind": "new_written_value", "raw": next_raw, "candidate": next_candidate}
                        else:
                            stop = {"row": next_row, "index": _plain(next_index), "kind": "unused_or_non_arrow_cell", "raw": next_raw, "candidate": next_candidate, "mark_class": _string(next_mark.get("mark_class"))}
                path_rows = [item for item in path_rows if item.get("role") != "source_or_path_context"]
                events.append(_event(frame, candidate, cells, arrow_inputs, marks_by_cell, field_alias, column, table_key,
                                     target_index, target_row, source_index, source_row, layout, source_reliability,
                                     arrow_features, residual_ink, path_rows, stop))
    events.sort(key=lambda item: (int(item["evidence"]["target"].get("row", 0)), str(item["column"]), str(item["frame_index"])))
    return events

