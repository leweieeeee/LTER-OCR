import re

from pathlib import Path

from typing import Any

import cv2

import numpy as np

def _compact(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def identify_layout(grid: dict[str, Any], column: int = 0) -> dict[str, Any] | None:
    if column != 0 or int(grid.get("header_row", -1)) != 0:
        return None
    rows = grid.get("row_bounds") or []
    columns = grid.get("col_bounds") or []
    index = grid.get("index_column") or {}
    if len(rows) < 6 or not columns or not isinstance(index, dict):
        return None
    header = next((cell for cell in grid.get("cells", []) if cell.get("row") == 0 and cell.get("col") == column), None)
    header_text = str((header or {}).get("text_page", (header or {}).get("text", "")))
    compact = _compact(header_text)
    side_at = compact.find("SIDE")
    if side_at < 1:
        return None
    prefix = compact[:side_at]
    suffix = compact[side_at + 4:]
    combined_prefix = prefix.startswith(("TRANSECT", "TRAC", "RACT", "RAC"))
    has_ns_pair = "NS" in suffix[:8] or "SN" in suffix[:8]
    if not combined_prefix or not has_ns_pair:
        return None
    try:
        col_x1, col_x2 = map(float, columns[column])
        strip_x1 = float(index["x1"])
        strip_x2 = float(index["x2"])
        hits = int(index.get("hits", 0))
        n_data_rows = int(index.get("n_data_rows", len(rows) - 1))
    except (KeyError, TypeError, ValueError):
        return None
    width = col_x2 - col_x1
    strip_width = strip_x2 - strip_x1
    if width <= 0 or strip_width <= 0:
        return None
    if abs(strip_x1 - col_x1) > 3 or strip_x2 >= col_x2 - 8:
        return None
    ratio = strip_width / width
    if not 0.20 <= ratio <= 0.65 or hits < 3 or n_data_rows < 5:
        return None
    return {
        "column": column,
        "header_text": header_text,
        "header_compact": compact,
        "column_bounds": [col_x1, col_x2],
        "index_bounds": [strip_x1, strip_x2],
        "index_fraction": ratio,
        "index_hits": hits,
        "data_rows": min(n_data_rows, len(rows) - 1),
    }


def _read_gray(image: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        gray = image
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.ndim != 2:
        raise ValueError("table image could not be read as grayscale")
    return gray


def _max_vertical_run(binary: np.ndarray) -> tuple[int, float]:
    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 6)),
    )
    count, labels, stats, centers = cv2.connectedComponentsWithStats(vertical, 8)
    candidates: list[tuple[int, int, float]] = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if height >= 6 and width <= max(9, int(binary.shape[1] * 0.22)):
            candidates.append((height, area, float(centers[label][0])))
    if not candidates:
        return 0, float("nan")
    height, _, center = max(candidates, key=lambda item: (item[0], item[1]))
    return height, center


def _down_head(binary: np.ndarray) -> tuple[bool, float]:
    row_extents: list[int] = []
    row_centers: list[float] = []
    last_ink = -1
    for y, line in enumerate(binary):
        xs = np.flatnonzero(line)
        if len(xs):
            last_ink = y
            row_extents.append(int(xs[-1] - xs[0] + 1))
            row_centers.append(float((xs[0] + xs[-1]) / 2))
        else:
            row_extents.append(0)
            row_centers.append(float("nan"))
    height = binary.shape[0]
    if last_ink < int(height * 0.68):
        return False, float("nan")
    lower_start = int(height * 0.35)
    maximum = max(row_extents[lower_start:last_ink + 1], default=0)
    tail_width = row_extents[last_ink]
    if maximum < 9 or tail_width > max(8, int(maximum * 0.55)):
        return False, float("nan")
    tail = [row_centers[y] for y in range(max(0, last_ink - 2), last_ink + 1) if np.isfinite(row_centers[y])]
    center = float(np.median(tail)) if tail else float("nan")
    return True, center


def _cell_features(gray: np.ndarray, grid: dict[str, Any], layout: dict[str, Any], row: int) -> dict[str, Any]:
    rows = grid["row_bounds"]
    _, cell_x2 = layout["column_bounds"]
    _, index_x2 = layout["index_bounds"]
    y1, y2 = map(float, rows[row])
    margin_y = max(4, int(round((y2 - y1) * 0.09)))
    x1 = int(round(index_x2))
    x2 = int(round(cell_x2)) - 3
    top = int(round(y1)) + margin_y
    bottom = int(round(y2)) - margin_y
    if bottom <= top or x2 <= x1:
        return {"ink_pixels": 0, "ink_fraction": 0.0, "shaft_length": 0, "shaft_center": None, "down_head": False}
    roi = gray[top:bottom, x1:x2]
    binary = (roi < 200).astype(np.uint8)
    shaft_length, shaft_x = _max_vertical_run(binary)
    down_head, head_x = _down_head(binary)
    center = shaft_x if shaft_length >= 6 else head_x
    return {
        "ink_pixels": int(binary.sum()),
        "ink_fraction": float(binary.mean()) if binary.size else 0.0,
        "shaft_length": int(shaft_length),
        "shaft_center": None if not np.isfinite(center) else float(center + x1),
        "down_head": bool(down_head),
    }


def _data_ink(gray: np.ndarray, grid: dict[str, Any], layout: dict[str, Any], row: int) -> int:
    y1, y2 = map(float, grid["row_bounds"][row])
    _, index_x2 = layout["index_bounds"]
    _, cell_x2 = layout["column_bounds"]
    top = int(round(y1 + max(4, (y2 - y1) * 0.10)))
    bottom = int(round(y2 - max(4, (y2 - y1) * 0.10)))
    left = int(round(index_x2))
    right = int(round(cell_x2)) - 3
    if bottom <= top or right <= left:
        return 0
    return int((gray[top:bottom, left:right] < 220).sum())


def _normalize_value(text: str) -> tuple[str, bool] | None:
    match = re.fullmatch(r"([0-9]{1,2})([NS5])", text)
    if not match:
        return None
    body, side = match.groups()
    changed = side == "5"
    return body + ("S" if changed else side), changed


def _direct_value(
    raw: str,
    row: int,
    confidence: float,
    data_ink: int,
    ink_fraction: float,
    ocr_bbox: Any,
    layout: dict[str, Any],
) -> tuple[str, list[str]] | None:
    compact = _compact(raw)
    row_text = str(row)
    index_x1, index_x2 = layout["index_bounds"]
    full_value = _normalize_value(compact)
    if full_value:
        value, side_changed = full_value
        reasons = ["combined_transect_side_value"]
        if side_changed:
            if confidence < 0.85 or data_ink < 8 or ink_fraction >= 0.34:
                return None
            reasons.append("final_side_5_to_S")
        return value, reasons
    if compact.startswith(row_text):
        suffix = compact[len(row_text):]
        if compact.isdigit() and len(compact) >= 5 and suffix.endswith("5"):
            return None
        parsed = _normalize_value(suffix) if re.fullmatch(r"[0-9]{2}[NS5]", suffix) else None
        if parsed and confidence >= 0.85 and data_ink >= 8 and ink_fraction < 0.34 and ocr_bbox:
            try:
                text_x1, _, text_x2, _ = map(float, ocr_bbox)
            except (TypeError, ValueError):
                text_x1, text_x2 = layout["column_bounds"][1], layout["column_bounds"][1]
            if text_x1 <= index_x2 - 3 and text_x2 >= index_x2 + 6:
                value, side_changed = parsed
                reasons = ["printed_row_prefix_removed"]
                if side_changed:
                    reasons.append("final_side_5_to_S")
                return value, reasons
    return None


def _index_contamination(raw: str, row: int) -> bool:
    compact = _compact(raw)
    row_text = str(row)
    if not compact.startswith(row_text):
        return False
    suffix = compact[len(row_text):]
    return suffix == "" or (suffix.isdigit() and len(suffix) <= 3)


def apply_combined_transect_side(
    grid: dict[str, Any],
    table_image: str | Path | np.ndarray,
    ocr_boxes: list[dict[str, Any]] | None = None,
    column: int = 0,
    max_repeat_cells: int = 12,
) -> dict[str, Any]:
    layout = identify_layout(grid, column)
    cells = {
        int(cell["row"]): cell
        for cell in grid.get("cells", [])
        if int(cell.get("col", -1)) == column and int(cell.get("row", -1)) > 0
    }
    row_count = min(len(grid.get("row_bounds", [])) - 1, max(cells, default=0))
    if not layout:
        return {
            "layout_eligible": False,
            "column": column,
            "cells": [
                {"row": row, "raw": str(cells.get(row, {}).get("text_page", "") or ""), "value": str(cells.get(row, {}).get("text_page", "") or ""), "state": "unchanged", "source_row": None, "reasons": ["layout_not_eligible"]}
                for row in range(1, row_count + 1)
            ],
        }
    gray = _read_gray(table_image)
    output: dict[int, dict[str, Any]] = {}
    features: dict[int, dict[str, Any]] = {}
    for row in range(1, row_count + 1):
        cell = cells.get(row, {})
        raw = str(cell.get("text_page", "") or "")
        confidence = float(cell.get("conf_page", 0.0) or 0.0)
        data_ink = _data_ink(gray, grid, layout, row)
        feature = _cell_features(gray, grid, layout, row)
        features[row] = feature
        cell_y1, cell_y2 = map(float, grid["row_bounds"][row])
        cell_x1, cell_x2 = layout["column_bounds"]
        text_bbox = None
        wanted_text = _compact(raw)
        if wanted_text:
            matching_boxes = []
            for box in ocr_boxes or []:
                if _compact(box.get("text", "")) != wanted_text:
                    continue
                try:
                    bx1, by1, bx2, by2 = map(float, box["bbox"])
                except (KeyError, TypeError, ValueError):
                    continue
                overlap_y = max(0.0, min(cell_y2, by2) - max(cell_y1, by1))
                overlap_x = max(0.0, min(cell_x2, bx2) - max(cell_x1, bx1))
                if overlap_y >= min(8.0, max(1.0, (by2 - by1) * 0.35)) and overlap_x >= 8.0:
                    matching_boxes.append((float(box.get("conf", 0.0)), overlap_y * overlap_x, [bx1, by1, bx2, by2]))
            if matching_boxes:
                text_bbox = max(matching_boxes, key=lambda item: (item[0], item[1]))[2]
        direct = _direct_value(raw, row, confidence, data_ink, feature["ink_fraction"], text_bbox, layout)
        if direct:
            value, reasons = direct
            output[row] = {
                "row": row,
                "raw": raw,
                "value": value,
                "state": "direct",
                "source_row": None,
                "reasons": reasons,
                "confidence": confidence,
                "image": feature,
            }
        elif not raw and feature["ink_pixels"] == 0:
            output[row] = {
                "row": row,
                "raw": raw,
                "value": "",
                "state": "blank",
                "source_row": None,
                "reasons": ["no_page_ocr_text_or_masked_ink"],
                "confidence": confidence,
                "image": feature,
            }
        elif _compact(raw) == str(row) and data_ink == 0 and feature["ink_pixels"] == 0:
            output[row] = {
                "row": row,
                "raw": raw,
                "value": "",
                "state": "blank",
                "source_row": None,
                "reasons": ["printed_row_number_only"],
                "confidence": confidence,
                "image": feature,
            }
        else:
            output[row] = {
                "row": row,
                "raw": raw,
                "value": None,
                "state": "review",
                "source_row": None,
                "reasons": ["unrecognized_or_unresolved_cell_mark"],
                "confidence": confidence,
                "image": feature,
            }
    source_rows = [
        row for row, decision in output.items()
        if decision["state"] == "direct" and float(decision.get("confidence", 0.0)) >= 0.80
    ]
    for source_row in source_rows:
        source_value = output[source_row]["value"]
        candidates: list[int] = []
        previous_center: float | None = None
        found_head = False
        for row in range(source_row + 1, min(row_count, source_row + max_repeat_cells) + 1):
            current = output[row]
            feature = features[row]
            if current["state"] == "direct":
                break
            raw = current["raw"]
            has_arrow_evidence = feature["shaft_length"] >= 6 or feature["down_head"]
            if not has_arrow_evidence:
                break
            if feature["ink_fraction"] >= 0.30:
                break
            if raw and float(current.get("confidence", 0.0)) >= 0.55 and not _index_contamination(raw, row):
                break
            center = feature.get("shaft_center")
            if center is None:
                break
            max_shift = max(7.0, (layout["column_bounds"][1] - layout["index_bounds"][1]) * 0.20)
            if previous_center is not None and abs(center - previous_center) > max_shift:
                break
            candidates.append(row)
            previous_center = center
            found_head = found_head or bool(feature["down_head"])
        if candidates and found_head:
            for row in candidates:
                if output[row]["state"] == "direct":
                    continue
                output[row].update({
                    "value": source_value,
                    "state": "repeat",
                    "source_row": source_row,
                    "reasons": ["masked_index_strip", "tracked_vertical_shaft", "downward_arrowhead", "nearest_valid_source"],
                })
    return {
        "layout_eligible": True,
        "layout": layout,
        "column": column,
        "cells": [output[row] for row in range(1, row_count + 1)],
    }

