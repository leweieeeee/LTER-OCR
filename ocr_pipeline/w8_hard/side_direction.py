import math

import cv2

import numpy as np

_BORDER_MARGIN = 5


_INK_THRESHOLD = 185


def _decision(raw_text, corrected, action, reason, evidence=None):
    return {
        "raw": raw_text,
        "corrected": corrected,
        "action": action,
        "reason": reason,
        "evidence": evidence or {},
    }


def _interior_crop(table_image, cell_bbox):
    if not isinstance(table_image, np.ndarray) or table_image.ndim not in (2, 3):
        return None, None, "invalid_table_image"
    height, width = table_image.shape[:2]
    try:
        x1, y1, x2, y2 = (float(value) for value in cell_bbox)
    except (TypeError, ValueError):
        return None, None, "invalid_geometry"
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None, None, "invalid_geometry"
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
        return None, None, "invalid_geometry"
    x1, y1 = int(math.floor(x1)), int(math.floor(y1))
    x2, y2 = int(math.ceil(x2)), int(math.ceil(y2))
    if x2 - x1 <= 2 * _BORDER_MARGIN or y2 - y1 <= 2 * _BORDER_MARGIN:
        return None, None, "invalid_geometry"
    crop_bbox = [x1 + _BORDER_MARGIN, y1 + _BORDER_MARGIN,
                 x2 - _BORDER_MARGIN, y2 - _BORDER_MARGIN]
    crop = table_image[crop_bbox[1]:crop_bbox[3], crop_bbox[0]:crop_bbox[2]]
    if crop.size == 0:
        return None, None, "invalid_geometry"
    return crop, crop_bbox, None


def _gray_image(image):
    array = np.asarray(image)
    if not np.issubdtype(array.dtype, np.number):
        return None
    if np.issubdtype(array.dtype, np.floating):
        if not np.isfinite(array).all():
            return None
        if array.size and float(np.max(array)) <= 1.0:
            array = array * 255.0
    array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        gray = array
    elif array.ndim == 3 and array.shape[2] == 3:
        gray = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    elif array.ndim == 3 and array.shape[2] == 4:
        gray = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
    else:
        return None
    return np.clip(gray, 0, 255).astype(np.uint8)


def _safe_bbox(cell_bbox):
    try:
        values = [float(value) for value in cell_bbox]
    except (TypeError, ValueError):
        return None
    return values if len(values) == 4 and all(math.isfinite(value) for value in values) else None


def _n_features(image):
    gray = _gray_image(image)
    if gray is None or gray.size == 0:
        return {"qualifies": False, "reason": "invalid_image"}
    ink = (gray < _INK_THRESHOLD).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    components = [index for index in range(1, count) if stats[index, cv2.CC_STAT_AREA] >= 8]
    if len(components) != 1:
        return {"qualifies": False, "reason": "not_one_connected_glyph", "components": len(components)}
    component = components[0]
    x, y, width, height, area = (int(value) for value in stats[component])
    if height < 12 or width < 6 or area < 20:
        return {"qualifies": False, "reason": "too_small", "width": width, "height": height, "area": area}
    aspect_ratio = float(width / height)
    glyph = (labels[y:y + height, x:x + width] == component).astype(np.uint8)
    normalized = cv2.resize(glyph, (32, 48), interpolation=cv2.INTER_NEAREST)
    row_start, row_end = 7, 42
    left_rail = float(np.mean(np.any(normalized[row_start:row_end, :8] > 0, axis=1)))
    right_rail = float(np.mean(np.any(normalized[row_start:row_end, 24:] > 0, axis=1)))
    lower = normalized[39:48, :]
    baseline = float(np.max(np.mean(lower, axis=1))) if lower.size else 0.0
    qualifies = (0.32 <= aspect_ratio <= 1.15 and left_rail >= 0.75
                 and right_rail >= 0.75 and baseline < 0.60)
    return {
        "qualifies": bool(qualifies),
        "reason": "two_rails_without_baseline" if qualifies else "shape_not_specific_enough",
        "glyph_bbox_local": [x, y, x + width, y + height],
        "width": width,
        "height": height,
        "area": area,
        "aspect_ratio": aspect_ratio,
        "left_rail_coverage": left_rail,
        "right_rail_coverage": right_rail,
        "bottom_baseline_coverage": baseline,
    }


def classify_side_n_from_cell(*, table_image, cell_bbox, raw_text, survey, field,
                              physical_column, mark_state, single_cell):
    raw_text = "" if raw_text is None else str(raw_text)
    normalized_survey = str(survey or "").strip().upper()
    if normalized_survey.startswith("SBS_"):
        normalized_survey = normalized_survey[4:]
    normalized_field = str(field or "").strip().upper()
    mark_state = str(mark_state or "").strip().lower()
    try:
        column_value = float(physical_column)
        normalized_column = int(column_value) if math.isfinite(column_value) and column_value.is_integer() else None
    except (TypeError, ValueError, OverflowError):
        normalized_column = None
    if normalized_survey != "FROND_DENSITY":
        return _decision(raw_text, raw_text, "keep", "survey_guard")
    if normalized_field != "SIDE_N_OR_S" or normalized_column != 2:
        return _decision(raw_text, raw_text, "keep", "field_or_physical_column_guard")
    if single_cell is not True:
        return _decision(raw_text, raw_text, "keep", "combined_or_unverified_cell")
    if mark_state != "written":
        return _decision(raw_text, raw_text, "keep", "mark_state_guard")
    if raw_text.strip() != "2":
        return _decision(raw_text, raw_text, "keep", "not_ocr_two")
    crop, crop_bbox, geometry_error = _interior_crop(table_image, cell_bbox)
    if geometry_error:
        return _decision(raw_text, raw_text, "abstain", geometry_error,
                         {"cell_bbox": _safe_bbox(cell_bbox)})
    features = _n_features(crop)
    evidence = {
        "cell_bbox": _safe_bbox(cell_bbox),
        "crop_bbox": crop_bbox,
        **features,
    }
    local_bbox = features.get("glyph_bbox_local")
    if local_bbox:
        evidence["glyph_bbox"] = [crop_bbox[0] + local_bbox[0], crop_bbox[1] + local_bbox[1],
                                  crop_bbox[0] + local_bbox[2], crop_bbox[1] + local_bbox[3]]
    if not features.get("qualifies"):
        return _decision(raw_text, raw_text, "abstain", "ambiguous_side_glyph", evidence)
    return _decision(raw_text, "N", "correct", "local_n_shape", evidence)

