import json

import math

import re

import cv2

import numpy as np

from .marks import _cell_crop, _down_arrow_geometry, _ink_mask, _independent_writing, _shaft_ink_mask, _vertical_shaft_geometry

_FIELDS = {"DATE", "SITE", "TRANSECT", "QUAD", "SORTED_BY"}


_DIRECT_MARKS = {"written", "arrow_overwrite", "dash", "zero"}


_MAX_PATH_ROWS = 12


def _text(value):
    if value is None:
        return ""
    return str(value).strip()


def _field_name(value):
    name = re.sub(r"[^A-Z0-9]+", "_", _text(value).upper()).strip("_")
    if name in {"SORTEDBY", "SORTED_BY"}:
        return "SORTED_BY"
    return name


def _row_number(value):
    value = _text(value)
    return int(value) if value.isdigit() else None


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _frame_scalar(index):
    if isinstance(index, np.generic):
        return index.item()
    return index


def _dict(value):
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(_text(value) or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _mark_map(marks):
    result = {}
    if isinstance(marks, dict):
        items = []
        for key, value in marks.items():
            if isinstance(key, tuple) and len(key) == 2 and isinstance(value, dict):
                result[key] = value
            elif isinstance(value, list):
                items.extend(value)
            elif isinstance(value, dict):
                items.append(value)
    else:
        items = marks or []
    for item in items:
        if not isinstance(item, dict):
            continue
        index = item.get("frame_index")
        column = item.get("id", {}).get("column", item.get("column"))
        if index is not None and column is not None:
            result[(index, str(column))] = item
    return result


def _runs(arrow_inputs, table_key):
    data = (arrow_inputs or {}).get(table_key)
    if data is None:
        slash_key = "/".join(table_key)
        data = (arrow_inputs or {}).get(slash_key)
    if isinstance(data, dict):
        data = data.get("runs", [])
    return [run for run in (data or []) if isinstance(run, dict)]


def _cell_links(row, column):
    return _dict(row.get("_filled_from", "" )).get(column)


def _header_matches(grid, physical_col, field):
    if not isinstance(grid, dict):
        return False
    header_row = grid.get("header_row", 0)
    for cell in grid.get("cells", []):
        if cell.get("row") != header_row or cell.get("col") != physical_col:
            continue
        header = _field_name(cell.get("text_page") or cell.get("text", ""))
        return header == field
    return False


def _geometry(cell_info, cell):
    image = cell_info.get("table_image")
    crop, bbox = _cell_crop(image, cell)
    if crop is None or bbox is None:
        return None
    return image, crop, tuple(int(value) for value in bbox)


def _mask_printed_date_indices(items):
    date_items = [item for item in items if item["field"] == "DATE"]
    ordinary_left = [item["bbox"][0] for item in date_items
                     if not (item["raw"] == item["row"] and
                             _text(item["candidate"]) in ("", item["row"]))]
    if len(ordinary_left) < 2:
        return
    typical_left = float(np.median(ordinary_left))
    median_height = float(np.median([item["bbox"][3] - item["bbox"][1] for item in date_items]))
    offset_limit = max(12.0, median_height * .18)
    for item in date_items:
        if (_text(item["candidate"]) not in ("", item["row"]) or
                item["raw"] != item["row"] or item["row_number"] is None):
            continue
        cell = item["cell"]
        ocr_text = _text(cell.get("text_page") or cell.get("text_cell"))
        offset = typical_left - float(item["bbox"][0])
        width = float(item["bbox"][2] - item["bbox"][0])
        if ocr_text != item["row"] or offset < offset_limit or offset > width * .45:
            continue
        gray = item["gray_crop"]
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        masked = gray.copy()
        prefix = min(masked.shape[1], max(0, int(round(offset)) + 2))
        masked[:, :prefix] = 255
        item["gray_crop"] = masked
        item["printed_index_only"] = True
        item["printed_index_mask_px"] = prefix


def _independent_path_ink(crop, geometry):
    clean = _ink_mask(crop)
    if clean is None or not geometry or not geometry.get("shaft"):
        return _independent_writing(crop, geometry)
    height, width = clean.shape
    path = np.zeros_like(clean)
    shaft_x, shaft_top, shaft_bottom = geometry["shaft"]
    cv2.line(path, (int(shaft_x), int(shaft_top)), (int(shaft_x), int(shaft_bottom)), 255, 7)
    for near, free in geometry.get("arms", []):
        cv2.line(path, tuple(map(int, near)), tuple(map(int, free)), 255, 7)
    radius = max(3, int(round(min(height, width) * .08)))
    kernel = np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8)
    path = cv2.dilate(path, kernel)
    residual = cv2.bitwise_and(clean, cv2.bitwise_not(path))
    count, _, stats, _ = cv2.connectedComponentsWithStats(residual)
    min_area = max(8, int(height * width * .004))
    for _, _, box_width, box_height, area in stats[1:count]:
        if (area >= min_area and box_width >= max(3, width * .025)
                and box_height >= max(5, height * .1)):
            return True
    return False


def _independent_terminal_glyph_pair(crop, geometry):
    clean = _ink_mask(crop)
    if clean is None or not geometry or not geometry.get("shaft"):
        return False
    height, width = clean.shape
    shaft_x, shaft_top, shaft_bottom = geometry["shaft"]
    stroke_width = max(3, min(6, int(round(min(height, width) * .075))))
    path = np.zeros_like(clean)
    cv2.line(path, (int(shaft_x), int(shaft_top)), (int(shaft_x), int(shaft_bottom)), 255, stroke_width)
    for near, free in geometry.get("arms", []):
        cv2.line(path, tuple(map(int, near)), tuple(map(int, free)), 255, stroke_width)
    residual = cv2.bitwise_and(clean, cv2.bitwise_not(path))
    count, _, stats, _ = cv2.connectedComponentsWithStats(residual)
    min_area = max(8, int(height * width * .001))
    min_width = max(4, int(width * .07))
    min_height = max(8, int(height * .2))
    glyphs = [(x, y, box_width, box_height, area)
              for x, y, box_width, box_height, area in stats[1:count]
              if area >= min_area and box_width >= min_width and box_height >= min_height]
    for index, left in enumerate(glyphs):
        for right in glyphs[index + 1:]:
            x, y, box_width, box_height, _ = left
            other_x, other_y, other_width, other_height, _ = right
            horizontal_gap = max(0, max(x, other_x) - min(x + box_width, other_x + other_width))
            center_y = y + box_height / 2
            other_center_y = other_y + other_height / 2
            height_ratio = min(box_height, other_height) / max(box_height, other_height)
            if (horizontal_gap <= width * .08
                    and abs(center_y - other_center_y) <= max(3, height * .1)
                    and height_ratio >= .65):
                return True
    return False


def _independent_terminal_writing(crop, geometry, mark_class):
    if mark_class == "arrow_overwrite":
        broad_residual = _independent_path_ink(crop, geometry)
    else:
        broad_residual = _independent_writing(crop, geometry)
    return bool(broad_residual or _independent_terminal_glyph_pair(crop, geometry))


def _relaxed_terminal_geometry(gray):
    height, width = gray.shape[:2]
    if min(height, width) < 24:
        return None
    candidates = []
    for threshold_constant in (4, 5, 6):
        mask = _shaft_ink_mask(gray, threshold_constant)
        if mask is None:
            continue
        lines = cv2.HoughLinesP(mask, 1, np.pi / 180,
                                threshold=max(3, int(min(height, width) * .045)),
                                minLineLength=max(4, int(min(height, width) * .06)),
                                maxLineGap=max(2, int(min(height, width) * .08)))
        if lines is None:
            continue
        segments = []
        verticals = []
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
            length = float(np.hypot(dx, dy))
            if length < max(4, min(height, width) * .06):
                continue
            segments.append(((int(x1), int(y1)), (int(x2), int(y2)), length))
            if (dy >= max(8, height * .17) and dx <= max(4, width * .09)):
                x = (int(x1) + int(x2)) / 2
                if .12 <= x / max(width, 1) <= .88:
                    verticals.append({"x": x, "top": min(int(y1), int(y2)),
                                      "bottom": max(int(y1), int(y2))})
        merged = []
        for shaft in sorted(verticals, key=lambda item: (item["x"], item["top"])):
            match = next((item for item in merged
                          if abs(item["x"] - shaft["x"]) <= max(4, width * .1)
                          and max(item["top"], shaft["top"]) <= min(item["bottom"], shaft["bottom"]) + height * .14), None)
            if match is None:
                merged.append(dict(shaft))
            else:
                match["x"] = (match["x"] + shaft["x"]) / 2
                match["top"] = min(match["top"], shaft["top"])
                match["bottom"] = max(match["bottom"], shaft["bottom"])
        arms = []
        for point_a, point_b, length in segments:
            dx = abs(point_b[0] - point_a[0])
            dy = abs(point_b[1] - point_a[1])
            if (dx < max(3, width * .02) or dy < max(3, height * .035)
                    or length > height * .55 or not .3 <= dy / max(dx, 1) <= 3.2):
                continue
            arms.append((point_a, point_b))
        for shaft in merged:
            if shaft["bottom"] - shaft["top"] < height * .18:
                continue
            near = []
            for arm_index, (point_a, point_b) in enumerate(arms):
                for tip, free in ((point_a, point_b), (point_b, point_a)):
                    side_offset = free[0] - shaft["x"]
                    if (abs(tip[0] - shaft["x"]) <= max(5, width * .14)
                            and abs(tip[1] - shaft["bottom"]) <= max(7, height * .14)
                            and free[1] <= tip[1] - max(2, height * .035)
                            and max(2, width * .025) <= abs(side_offset) <= width * .35):
                        near.append({"index": arm_index, "side": -1 if side_offset < 0 else 1,
                                     "tip": tip, "free": free})
            for left in (item for item in near if item["side"] < 0):
                for right in (item for item in near if item["side"] > 0 and item["index"] != left["index"]):
                    tip_x = (left["tip"][0] + right["tip"][0]) / 2
                    tip_y = (left["tip"][1] + right["tip"][1]) / 2
                    if (abs(left["tip"][0] - right["tip"][0]) > width * .18
                            or abs(left["tip"][1] - right["tip"][1]) > height * .14
                            or abs(shaft["bottom"] - tip_y) > height * .14
                            or shaft["top"] > tip_y - height * .18
                            or not .3 * height <= tip_y <= .99 * height):
                        continue
                    geometry = {"shaft": [int(round(shaft["x"])), int(shaft["top"]), int(shaft["bottom"])],
                                "arms": [[list(left["tip"]), list(left["free"])],
                                         [list(right["tip"]), list(right["free"])]],
                                "tip_y": int(round(tip_y)), "detector": "relaxed_segment_pair"}
                    score = abs(left["tip"][0] - right["tip"][0]) + abs(left["tip"][1] - right["tip"][1])
                    candidates.append((score, geometry))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def _terminal_geometry(image, path_items):
    if not path_items:
        return None
    for first in range(len(path_items) - 1, -1, -1):
        boxes = [item["bbox"] for item in path_items[first:]]
        x1 = min(box[0] for box in boxes)
        y1 = min(box[1] for box in boxes)
        x2 = max(box[2] for box in boxes)
        y2 = max(box[3] for box in boxes)
        if x2 - x1 < 16 or y2 - y1 < 24:
            continue
        crop = image[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        for threshold in (5, 4, 6):
            geometry = _down_arrow_geometry(gray, threshold)
            if geometry:
                return {"bbox": [x1, y1, x2, y2], "geometry": geometry}
        geometry = _relaxed_terminal_geometry(gray)
        if geometry:
            return {"bbox": [x1, y1, x2, y2], "geometry": geometry}
    return None


def _run_support(runs, physical_col, path_items, source_bbox, source_row=None):
    path_boxes = [item["bbox"] for item in path_items]
    path_rows = [item["row"] for item in path_items]
    median_height = float(np.median([box[3] - box[1] for box in path_boxes]))
    source_bottom = float(source_bbox[3])
    qualifying = []
    for run_index, run in enumerate(runs):
        try:
            if int(run.get("col")) != int(physical_col):
                continue
            top, bottom = float(run.get("y1")), float(run.get("y2"))
        except (TypeError, ValueError):
            continue
        if bottom <= top:
            continue
        covered = [row for row, box in zip(path_rows, path_boxes)
                   if min(float(box[3]), bottom) > max(float(box[1]), top)]
        source_gap = max(0.0, top - source_bottom)
        coverage = len(covered) / max(len(path_items), 1)
        endpoint_overshoot = max(0.0, bottom - float(path_boxes[-1][3]))
        if source_gap > median_height * .5:
            prefix = [item for item in path_items if float(item["bbox"][1]) < top]
            linked_prefix = bool(prefix and all(
                _text(_cell_links(item["candidate_row"], item["column"]) or
                      _cell_links(item["raw_row"], item["column"])) == _text(source_row)
                for item in prefix))
            if not linked_prefix:
                continue
        if (len(covered) < 2 or coverage < .45 or endpoint_overshoot > median_height * .14):
            continue
        qualifying.append({"run_index": run_index, "col": int(physical_col), "y1": top, "y2": bottom,
                           "covered_rows": covered, "coverage": round(float(coverage), 3),
                           "source_gap": round(float(source_gap), 2),
                           "endpoint_overshoot": round(float(endpoint_overshoot), 2)})
    return max(qualifying, key=lambda item: (len(item["covered_rows"]), item["coverage"], -item["source_gap"])) \
        if qualifying else None


def _value_fits(field, value):
    token = _text(value)
    if not token:
        return False
    if field == "QUAD":
        return bool(re.fullmatch(r"\d+(?:\s*,\s*\d+)*", token))
    if field == "TRANSECT":
        return bool(re.fullmatch(r"\d+", token))
    if field in {"SITE", "SORTED_BY"}:
        return bool(re.fullmatch(r"[A-Za-z]{2,5}", token))
    if field == "DATE":
        return True
    return False


def _written_source_separate_from_arrow_run(item, runs):
    if not item["raw"] or item["candidate"] != item["raw"]:
        return False
    if not any(box.get("inside_cell") for box in _source_ocr_boxes(item)):
        return False
    try:
        x1, y1, x2, y2 = [float(value) for value in item["bbox"]]
        physical_col = int(item["cell"].get("col"))
    except (TypeError, ValueError):
        return False
    cell_height = y2 - y1
    if cell_height <= 0:
        return False
    for run in runs:
        try:
            if int(run.get("col")) != physical_col:
                continue
            run_y1, run_y2 = float(run.get("y1")), float(run.get("y2"))
        except (TypeError, ValueError):
            continue
        if run_y2 <= run_y1:
            continue
        if min(y2, run_y2) > max(y1, run_y1):
            return False
        gap = run_y1 - y2
        if 0 <= gap <= cell_height * .5:
            return True
    return False


def _source_status(item, has_outbound, runs):
    mark = item["mark"]
    mark_class = _text(mark.get("mark_class")).casefold()
    value = item["candidate"]
    raw = item["raw"]
    if not value and not raw:
        return False, False, "source_value_missing"
    if item.get("printed_index_only"):
        return False, False, "source_is_printed_row_index_only"
    if mark_class in _DIRECT_MARKS:
        separable = True
        if mark_class == "written":
            x1, y1, x2, y2 = item["bbox"]
            col = item["cell"].get("col")
            source_run_overlap = False
            for run in runs:
                try:
                    if (int(run.get("col")) == int(col)
                            and min(float(y2), float(run.get("y2")))
                            > max(float(y1), float(run.get("y1")))):
                        source_run_overlap = True
                        break
                except (TypeError, ValueError):
                    continue
            if source_run_overlap and not has_outbound:
                return False, False, "source_w6_run_overlaps_written_cell"
            if not source_run_overlap and _written_source_separate_from_arrow_run(item, runs):
                return True, True, "source_written_ocr_separate_from_below_arrow_run"
        if mark_class == "written":
            geometry = _vertical_shaft_geometry(item["gray_crop"])
            head = _down_arrow_geometry(item["gray_crop"])
            if geometry or head:
                evidence_geometry = head or geometry
                separable = _independent_writing(item["gray_crop"], evidence_geometry)
        return True, separable, "source_direct_mark"
    if has_outbound:
        x1, y1, x2, y2 = item["bbox"]
        source_run_overlap = False
        for run in runs:
            try:
                if (int(run.get("col")) == int(item["cell"].get("col"))
                        and min(float(y2), float(run.get("y2"))) > max(float(y1), float(run.get("y1")))):
                    source_run_overlap = True
                    break
            except (TypeError, ValueError):
                continue
        if not source_run_overlap:
            return True, True, "source_text_separate_from_arrow_run"
        arrow_geometry = _down_arrow_geometry(item["gray_crop"]) or _vertical_shaft_geometry(item["gray_crop"])
        if not arrow_geometry:
            return True, True, "source_text_separate_from_next_row_arrow"
        return True, False, "source_mark_overlaps_arrow"
    return False, False, "source_not_directly_supported"


def _row_has_direct_boundary(item, source_row):
    if item["row"] == source_row:
        return False
    if item.get("is_source"):
        return True
    if _cell_links(item["candidate_row"], item["column"]) is not None:
        return False
    if _cell_links(item["raw_row"], item["column"]) is not None:
        return False
    mark_class = _text(item["mark"].get("mark_class")).casefold()
    if not (item["candidate"] or item["raw"]):
        return False
    if mark_class in {"written", "dash", "zero"}:
        return True
    if mark_class in {"arrow", "arrow_overwrite"}:
        geometry = _down_arrow_geometry(item["gray_crop"], 5) or _vertical_shaft_geometry(item["gray_crop"])
        if geometry:
            return bool(_independent_writing(item["gray_crop"], geometry))
        return mark_class == "arrow_overwrite"
    return False


def _source_ocr_boxes(source_item):
    cell = source_item["cell"]
    x1, y1, x2, y2 = [float(value) for value in source_item["bbox"]]
    value = source_item["raw"]
    matches = []
    for box in source_item["cell_info"].get("page_ocr_boxes", []):
        if _text(box.get("text")) != value or not value:
            continue
        try:
            bx1, by1, bx2, by2 = [float(item) for item in box.get("bbox", [])]
        except (TypeError, ValueError):
            continue
        if min(x2, bx2) <= max(x1, bx1) or min(y2, by2) <= max(y1, by1):
            continue
        matches.append({
            "text": _text(box.get("text")),
            "confidence": box.get("conf"),
            "bbox": [bx1, by1, bx2, by2],
            "inside_cell": bool(bx1 >= x1 and by1 >= y1 and bx2 <= x2 and by2 <= y2),
        })
    return matches


def _source_geometry_evidence(source_item, run_support, runs):
    bbox = [float(value) for value in source_item["bbox"]]
    physical_col = int(source_item["cell"].get("col"))
    run = None
    try:
        run = runs[int(run_support["run_index"])]
    except (TypeError, ValueError, IndexError, KeyError):
        pass
    measured_run = None
    if run is not None:
        try:
            run_col = int(run.get("col"))
            run_y1, run_y2 = float(run.get("y1")), float(run.get("y2"))
        except (TypeError, ValueError):
            run_col, run_y1, run_y2 = None, None, None
        if run_col is not None:
            gap = run_y1 - bbox[3]
            overlap = max(0.0, min(bbox[3], run_y2) - max(bbox[1], run_y1))
            measured_run = {
                "physical_col": run_col,
                "y1": run_y1,
                "y2": run_y2,
                "source_gap_px": round(float(gap), 2),
                "source_overlap_px": round(float(overlap), 2),
                "same_physical_column": run_col == physical_col,
                "starts_below_source_cell": bool(run_col == physical_col and gap >= 0 and overlap == 0),
            }
    raw_link = _cell_links(source_item["raw_row"], source_item["column"])
    candidate_link = _cell_links(source_item["candidate_row"], source_item["column"])
    return {
        "cell_bbox": bbox,
        "physical_col": physical_col,
        "stock_cell_text_page": _text(source_item["cell"].get("text_page")),
        "stock_cell_text_cell": _text(source_item["cell"].get("text_cell")),
        "matching_stock_page_ocr_boxes": _source_ocr_boxes(source_item),
        "run": measured_run,
        "has_inbound_source_link": raw_link is not None or candidate_link is not None,
        "raw_inbound_source_row": _text(raw_link) or None,
        "candidate_inbound_source_row": _text(candidate_link) or None,
    }


def _existing_prefix_link_evidence(source_item, path_items, target_position):
    source_row_number = source_item["row_number"]
    source_row = source_item["row"]
    source_col = int(source_item["cell"].get("col"))
    prefix_items = path_items[:target_position]
    links = []
    contiguous = True
    for offset, item in enumerate(prefix_items, start=1):
        raw_link = _cell_links(item["raw_row"], item["column"])
        candidate_link = _cell_links(item["candidate_row"], item["column"])
        selected = candidate_link if candidate_link is not None else raw_link
        immediate = bool(source_row_number is not None and
                          item["row_number"] == source_row_number + offset)
        same_column = int(item["cell"].get("col")) == source_col
        links_to_source = _text(selected) == source_row
        supported = immediate and same_column and links_to_source
        contiguous = contiguous and supported
        links.append({
            "row": item["row"],
            "raw_source_row": _text(raw_link) or None,
            "candidate_source_row": _text(candidate_link) or None,
            "same_physical_column": same_column,
            "immediate_row_after_previous": immediate,
            "linked_to_source": links_to_source,
            "supported": supported,
        })
    return {
        "rows": links,
        "count": sum(item["supported"] for item in links),
        "contiguous": bool(links) and contiguous,
    }


def _path_positions(source_item, path_items, terminal):
    positions = []
    for item in path_items[:-1]:
        shaft = _vertical_shaft_geometry(item["gray_crop"])
        if not shaft:
            return None
        width = max(item["bbox"][2] - item["bbox"][0], 1)
        positions.append({"row": item["row"], "x": float(item["bbox"][0] + shaft["x_center_fraction"] * width),
                          "shaft": shaft,
                          "independent_ink": bool(_independent_writing(item["gray_crop"], shaft))})
    head = terminal["geometry"]
    head_bbox = terminal["bbox"]
    head_x = float(head_bbox[0] + head["shaft"][0])
    positions.append({"row": path_items[-1]["row"], "x": head_x, "shaft": head["shaft"],
                      "terminal_head": True})
    width = min(item["bbox"][2] - item["bbox"][0] for item in path_items)
    if any(abs(right["x"] - left["x"]) > max(12.0, width * .18)
           for left, right in zip(positions, positions[1:])):
        return None
    return positions


def _target_head_in_cell(item, terminal):
    image, crop, bbox = item["image"], item["crop"], item["bbox"]
    head = terminal["geometry"]
    head_bbox = terminal["bbox"]
    x_shift = bbox[0] - head_bbox[0]
    y_shift = bbox[1] - head_bbox[1]
    height, width = crop.shape[:2]
    shaft_x, shaft_top, shaft_bottom = head["shaft"]
    local = {"shaft": [int(shaft_x - x_shift), max(0, int(shaft_top - y_shift)),
                        min(height - 1, int(shaft_bottom - y_shift))], "arms": []}
    for arm in head.get("arms", []):
        points = []
        for x, y in arm:
            points.append([min(width - 1, max(0, int(x - x_shift))),
                           min(height - 1, max(0, int(y - y_shift)))])
        local["arms"].append(points)
    return local


def _build_proposal(source_item, path_items, terminal, run_support, runs):
    head = terminal["geometry"]
    head_bbox = terminal["bbox"]
    tip_y = float(head_bbox[1] + head["tip_y"])
    target_bbox = path_items[-1]["bbox"]
    if not float(target_bbox[1]) <= tip_y <= float(target_bbox[3]):
        return None
    positions = _path_positions(source_item, path_items, terminal)
    if positions is None:
        return None
    source_mark = source_item["mark"]
    source_separable = source_item["source_separable"]
    source_value = source_item["candidate"]
    source_schema = _value_fits(source_item["field"], source_value)
    source_value_available = bool(source_value)
    source_can_repeat = bool(source_separable and source_schema and source_value_available)
    source_geometry = _source_geometry_evidence(source_item, run_support, runs)
    all_rows = [source_item["row"]] + [item["row"] for item in path_items]
    terminal_row = path_items[-1]["row"]
    proposals = []
    for position, item in enumerate(path_items):
        is_terminal = position == len(path_items) - 1
        if is_terminal:
            target_geometry = _target_head_in_cell(item, terminal)
            terminal_mark = _text(item["mark"].get("mark_class")).casefold()
            extra_ink = _independent_terminal_writing(item["gray_crop"], target_geometry, terminal_mark)
        else:
            shaft = positions[position]["shaft"]
            extra_ink = bool(_independent_writing(item["gray_crop"], shaft))
        if extra_ink:
            return None
        target_mark_class = _text(item["mark"].get("mark_class")).casefold()
        target_direct_mark = target_mark_class in {"written", "dash", "zero"}
        allow_repeat = bool(source_can_repeat and not extra_ink and not target_direct_mark)
        if allow_repeat:
            reason = "verified_arrow_path_source_and_target_supported"
        elif not source_value_available:
            reason = "physical_arrow_link_source_value_unresolved"
        elif not source_separable:
            reason = "physical_arrow_link_source_writing_not_separable"
        elif not source_schema:
            reason = "physical_arrow_link_source_schema_unverified"
        elif extra_ink or target_direct_mark:
            reason = "physical_arrow_link_target_has_separate_writing"
        else:
            reason = "physical_arrow_link_value_withheld"
        shaft_rows = []
        for shaft_position in positions:
            shaft_rows.append({"row": shaft_position["row"], "x": round(float(shaft_position["x"]), 2),
                               "geometry": shaft_position["shaft"],
                               "independent_ink": shaft_position.get("independent_ink", extra_ink if is_terminal else False),
                               "terminal_head": bool(shaft_position.get("terminal_head", False))})
        evidence = {
            "geometry": {
                "physical_col": int(item["cell"].get("col")),
                "source_bbox": source_item["bbox"],
                "source": source_geometry,
                "target_bbox": item["bbox"],
                "head_bbox": head_bbox,
                "head": head,
                "shaft_rows": shaft_rows,
                "arrow_run": run_support,
            },
            "path": {"source_row": source_item["row"], "rows": all_rows[1:],
                     "target_row": item["row"], "terminal_row": terminal_row,
                     "continuous_same_column": True,
                     "existing_repeat_prefix": _existing_prefix_link_evidence(
                         source_item, path_items, position),
                     "printed_index_rows_masked": [row_item["row"] for row_item in path_items
                                                    if row_item.get("printed_index_only")]},
            "stop": {"row": terminal_row, "kind": "terminal_head",
                     "head_verified_at_path_end": True, "reason": reason},
            "source": {"raw": source_item["raw"], "candidate": source_value,
                       "mark_class": _text(source_mark.get("mark_class")),
                       "separable": bool(source_separable), "schema_shape": bool(source_schema),
                       "printed_index_only": bool(source_item.get("printed_index_only")),
                       "separability_reason": source_item.get("source_reason", "")},
            "target": {"mark_class": _text(item["mark"].get("mark_class")),
                       "independent_ink": bool(extra_ink), "direct_mark": bool(target_direct_mark)},
            "core_validation_required": {"field_grammar": True,
                                         "target_site_scope": item["field"] == "SITE"},
        }
        proposals.append({"frame_index": _frame_scalar(item["index"]), "column": item["column"],
                          "source_index": _frame_scalar(source_item["index"]),
                          "allow_repeat": allow_repeat, "reason": reason,
                          "evidence": _json_value(evidence)})
    return proposals


def detect_detritus_paths(*, frame, candidate, field_report, cells, context, arrow_inputs, marks):
    survey = _text((context or {}).get("survey_family") or (context or {}).get("survey")).upper()
    if survey != "DETRITUS" or frame is None or candidate is None:
        return []
    if not hasattr(frame, "iterrows") or not hasattr(candidate, "index"):
        return []

    decisions = _mark_map(marks)
    groups = {}
    for column, report in (field_report or {}).items():
        field = _field_name((report or {}).get("history_column") or (report or {}).get("field") or column)
        if field not in _FIELDS or column not in frame.columns or column not in candidate.columns:
            continue
        for index, row in frame.iterrows():
            page, table = _text(row.get("_page")), _text(row.get("_table"))
            row_text = _text(row.get("_row"))
            if not page or not table or not row_text:
                continue
            key = (page, table, row_text, column)
            cell_info = (cells or {}).get(key) or {}
            cell = dict(cell_info.get("cell") or {})
            try:
                physical_col = int(cell.get("col"))
                bbox = [float(value) for value in cell.get("bbox", [])]
            except (TypeError, ValueError):
                continue
            if len(bbox) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            grid = cell_info.get("grid")
            if not _header_matches(grid, physical_col, field):
                continue
            measured = _geometry(cell_info, cell)
            if measured is None:
                continue
            image, crop, clipped_bbox = measured
            gray_crop = crop
            mark = decisions.get((index, column), {})
            item = {"index": index, "page": page, "table": table, "row": row_text,
                    "row_number": _row_number(row_text), "column": column, "field": field,
                    "cell": cell, "cell_info": cell_info, "image": image, "crop": crop,
                    "gray_crop": gray_crop, "bbox": clipped_bbox, "raw": _text(row.get(column)),
                    "candidate": _text(candidate.at[index, column]) if index in candidate.index else "",
                    "raw_row": row, "candidate_row": candidate.loc[index] if index in candidate.index else {},
                    "mark": mark}
            groups.setdefault((page, table, column), []).append(item)

    proposals = []
    for table_key, items in groups.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda item: (item["row_number"] is None,
                                    item["row_number"] if item["row_number"] is not None else item["row"]))
        if len({item["row_number"] for item in items}) != len(items) or items[0]["row_number"] is None:
            continue
        _mask_printed_date_indices(items)
        position_by_identity = {id(item): position for position, item in enumerate(items)}
        runs = _runs(arrow_inputs, table_key[:2])
        link_sources = {}
        for child in items:
            for row_data in (child["raw_row"], child["candidate_row"]):
                source = _cell_links(row_data, child["column"])
                if source is not None:
                    link_sources.setdefault(_text(source), set()).add(child["row"])
        source_items = []
        for item in items:
            if item.get("printed_index_only"):
                continue
            if (_cell_links(item["raw_row"], item["column"]) is not None or
                    _cell_links(item["candidate_row"], item["column"]) is not None):
                continue
            mark_class = _text(item["mark"].get("mark_class")).casefold()
            has_outbound = item["row"] in link_sources and bool(link_sources[item["row"]])
            if (not item["raw"] and not item["candidate"]) or not (mark_class in _DIRECT_MARKS or has_outbound):
                continue
            supported, separable, source_reason = _source_status(item, has_outbound, runs)
            if not supported:
                continue
            item["source_supported"] = True
            item["source_separable"] = separable
            item["source_reason"] = source_reason
            item["is_source"] = True
            source_items.append(item)

        for source_item in source_items:
            source_position = position_by_identity[id(source_item)]
            source_row = source_item["row"]
            target_limit = min(len(items), source_position + _MAX_PATH_ROWS + 1)
            for target_position in range(source_position + 2, target_limit):
                path_items = items[source_position + 1:target_position + 1]
                if any(item["row_number"] != previous["row_number"] + 1
                       for previous, item in zip(path_items, path_items[1:])):
                    break
                if _row_number(source_row) + 1 != path_items[0]["row_number"]:
                    break
                if any(_row_has_direct_boundary(item, source_row) for item in path_items[:-1]):
                    break
                positions = []
                valid_path = True
                for path_item in path_items[:-1]:
                    shaft = _vertical_shaft_geometry(path_item["gray_crop"])
                    if not shaft:
                        valid_path = False
                        break
                    width = max(path_item["bbox"][2] - path_item["bbox"][0], 1)
                    positions.append(float(path_item["bbox"][0] + shaft["x_center_fraction"] * width))
                if not valid_path:
                    break
                terminal_mark = _text(path_items[-1]["mark"].get("mark_class")).casefold()
                if terminal_mark not in {"arrow", "arrow_overwrite"}:
                    continue
                terminal = _terminal_geometry(source_item["image"], path_items)
                if not terminal:
                    continue
                head = terminal["geometry"]
                head_bbox = terminal["bbox"]
                tip_y = float(head_bbox[1] + head["tip_y"])
                if not path_items[-1]["bbox"][1] <= tip_y <= path_items[-1]["bbox"][3]:
                    continue
                head_x = float(head_bbox[0] + head["shaft"][0])
                path_width = min(item["bbox"][2] - item["bbox"][0] for item in path_items)
                positions_with_head = positions + [head_x]
                if any(abs(right - left) > max(12.0, path_width * .18)
                       for left, right in zip(positions_with_head, positions_with_head[1:])):
                    continue
                run_support = _run_support(runs, int(source_item["cell"].get("col")),
                                           path_items, source_item["bbox"], source_row=source_row)
                if not run_support:
                    continue
                _path = _build_proposal(source_item, path_items, terminal, run_support, runs)
                if _path is None:
                    break
                expected_source = source_row
                for proposal, path_item in zip(_path, path_items):
                    current_link = _cell_links(path_item["candidate_row"], path_item["column"])
                    if _text(current_link) == expected_source:
                        continue
                    proposals.append(proposal)
                break
    return proposals

