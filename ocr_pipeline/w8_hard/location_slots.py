import math

import re

import json

from collections.abc import Mapping

import numpy as np

from .side_direction import _interior_crop, _n_features

_BLANK_MARKS = {"", "-", "–", "—", "−"}


_DIRECT_MARK_STATES = {"accepted", "written"}


_OBSERVATION_STATES = {"accepted", "written", "explicit_null_mark", "dash"}


_PLANT_TAG = re.compile(r"[A-Za-z]{2,5}\s*[A-Za-z0-9]{2,5}\Z")


_NUMERIC_MARK = re.compile(r"\d+(?:[.,]\d+)?\Z")


def _text(value):
    return "" if value is None else str(value).strip()


def _survey_name(value):
    name = _text(value).upper()
    return name[4:] if name.startswith("SBS_") else name


def _integer(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def _json_map(value):
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        result = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {}
    return result if isinstance(result, dict) else {}


def _bbox(cell):
    if not isinstance(cell, Mapping):
        return None
    try:
        coords = [float(value) for value in cell.get("bbox", [])]
    except (TypeError, ValueError):
        return None
    if len(coords) != 4 or not all(math.isfinite(value) for value in coords):
        return None
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        return None
    return coords


def _header_text(cell):
    return _text(cell.get("text_page") or cell.get("text"))


def _contiguous_header_group(headers, group_columns):
    selected = [headers.get(column) for column in group_columns]
    if any(item is None for item in selected):
        return False, [], "missing_header_geometry"
    boxes = [_bbox(item) for item in selected]
    if any(box is None for box in boxes):
        return False, [], "invalid_header_geometry"
    boxes.sort(key=lambda box: box[0])
    gaps = [boxes[index + 1][0] - boxes[index][2] for index in range(len(boxes) - 1)]
    if any(gap < -2 or gap > 3 for gap in gaps):
        return False, [], "noncontiguous_header_geometry"
    widths = [box[2] - box[0] for box in boxes]
    return True, widths, "header_geometry_verified"


def detect_location_layout(*, grid, table_image, survey="FROND_LOSS"):
    result = {
        "verified": False,
        "survey": _survey_name(survey),
        "layout": "unverified",
        "location_group_columns": [],
        "slot_roles": {},
        "terminal_direction_column": None,
        "legacy_composite_column": None,
        "evidence": {},
    }
    if result["survey"] != "FROND_LOSS":
        result["reason"] = "survey_guard"
        return result
    if not isinstance(grid, Mapping) or not isinstance(grid.get("cells"), list):
        result["reason"] = "invalid_grid"
        return result
    if not isinstance(table_image, np.ndarray) or table_image.ndim not in (2, 3) or table_image.size == 0:
        result["reason"] = "invalid_table_image"
        return result
    header_row = _integer(grid.get("header_row"))
    if header_row is None:
        result["reason"] = "missing_header_row"
        return result
    headers = {}
    for cell in grid.get("cells", []):
        if _integer(cell.get("row")) != header_row:
            continue
        column = _integer(cell.get("col"))
        if column is None:
            continue
        headers[column] = cell
    if not headers:
        result["reason"] = "missing_header_cells"
        return result
    named = {column: _header_text(cell).casefold() for column, cell in headers.items()
             if _header_text(cell)}
    new_columns = [column for column, name in named.items() if name == "new"]
    location_columns = [column for column, name in named.items() if name == "location"]
    if len(new_columns) != 1 or len(location_columns) != 1:
        result["reason"] = "ambiguous_location_header"
        result["evidence"] = {"named_headers": named}
        return result
    start = new_columns[0] + 1
    location_column = location_columns[0]
    if location_column < start:
        result["reason"] = "location_header_precedes_group"
        return result
    following_named = [column for column in named if column > location_column]
    end = min(following_named) - 1 if following_named else max(headers)
    group_columns = list(range(start, end + 1))
    if not group_columns or location_column not in group_columns:
        result["reason"] = "invalid_location_group"
        return result
    if any(named.get(column, "") not in ("", "location") for column in group_columns):
        result["reason"] = "interior_named_header"
        return result
    geometry_ok, widths, geometry_reason = _contiguous_header_group(headers, group_columns)
    if not geometry_ok:
        result["reason"] = geometry_reason
        return result
    height, width = table_image.shape[:2]
    group_boxes = [_bbox(headers[column]) for column in group_columns]
    if any(box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height for box in group_boxes):
        result["reason"] = "header_geometry_outside_image"
        return result
    evidence = {
        "header_row": header_row,
        "new_header_column": new_columns[0],
        "location_header_column": location_column,
        "named_headers": named,
        "group_header_boxes": group_boxes,
        "group_column_widths": widths,
        "header_geometry": geometry_reason,
    }
    if len(group_columns) == 5:
        typical_width = float(np.median(widths)) if widths else 0.0
        max_to_median = max(widths) / typical_width if typical_width > 0 else 0.0
        evidence["split_max_to_median_width_ratio"] = max_to_median
        if max_to_median > 1.75:
            result["reason"] = "split_slot_widths_not_consistent"
            result["evidence"] = evidence
            return result
        result.update({
            "verified": True,
            "layout": "split_five_slot",
            "location_group_columns": group_columns,
            "slot_roles": {
                str(group_columns[0]): "leading_numeric",
                str(group_columns[1]): "measurement",
                str(group_columns[2]): "east_west_compass",
                str(group_columns[3]): "measurement",
                str(group_columns[4]): "terminal_direction",
            },
            "terminal_direction_column": group_columns[-1],
            "evidence": evidence,
        })
        result["reason"] = "verified_split_five_slot_header_and_geometry"
        return result
    if len(group_columns) == 3:
        typical_width = float(np.median(widths[:-1])) if widths[:-1] else 0.0
        merged_ratio = widths[-1] / typical_width if typical_width > 0 else 0.0
        evidence["legacy_terminal_to_slot_width_ratio"] = merged_ratio
        if merged_ratio < 1.7:
            result["reason"] = "legacy_terminal_cell_not_merged"
            result["evidence"] = evidence
            return result
        result.update({
            "verified": True,
            "layout": "legacy_three_token",
            "location_group_columns": group_columns,
            "slot_roles": {
                str(group_columns[0]): "leading_numeric",
                str(group_columns[1]): "measurement",
                str(group_columns[2]): "legacy_compass_measurement_side",
            },
            "legacy_composite_column": group_columns[-1],
            "evidence": evidence,
        })
        result["reason"] = "verified_legacy_merged_three_token_header_and_geometry"
        return result
    result["reason"] = "unsupported_location_group_width"
    result["evidence"] = evidence
    return result


def _cell_matches(cell, row_record, physical_column):
    if not isinstance(cell, Mapping):
        return False, "missing_cell"
    if _integer(cell.get("col")) != physical_column:
        return False, "physical_column_mismatch"
    record_row = _text(row_record.get("_row"))
    cell_row = _integer(cell.get("row"))
    if cell_row is None or record_row and str(cell_row) != record_row:
        return False, "physical_row_mismatch"
    if _integer(cell.get("row")) == _integer(row_record.get("header_row")):
        return False, "header_cell"
    return True, "cell_identity_verified"


def _is_direct_state(state):
    return _text(state).casefold() in _DIRECT_MARK_STATES


def _is_body_row(row_record):
    raw_values = _json_map(row_record.get("_raw"))
    states = _json_map(row_record.get("_states"))
    links = _json_map(row_record.get("_filled_from"))
    tag = ""
    for field in ("PLANT_TAG", "PLANT"):
        candidate = _text(raw_values.get(field))
        suffix = re.sub(r"\D", "", candidate[2:]) if _PLANT_TAG.fullmatch(candidate) else ""
        if (_PLANT_TAG.fullmatch(candidate) and suffix and _is_direct_state(states.get(field))
                and field not in links):
            tag = field
            break
    if not tag:
        return False, {"reason": "no_direct_plant_tag"}
    observations = []
    for field in ("F_1M", "OLD", "NEW"):
        value = _text(raw_values.get(field))
        state = _text(states.get(field)).casefold()
        if field in links or state not in _OBSERVATION_STATES or not value:
            continue
        if value in _BLANK_MARKS or _NUMERIC_MARK.fullmatch(value):
            observations.append({"field": field, "value": value, "state": state})
    if not observations:
        return False, {"reason": "no_direct_body_observation", "plant_tag_field": tag}
    return True, {"reason": "direct_plant_tag_and_observation", "plant_tag_field": tag,
                  "observations": observations}


def _decision(raw, corrected, action, reason, evidence=None):
    return {
        "raw": raw,
        "corrected": corrected,
        "action": action,
        "reason": reason,
        "evidence": evidence or {},
        "evidence_ids": [],
    }


def _shape_evidence(table_image, cell):
    if not isinstance(cell, Mapping):
        return None, {"reason": "missing_cell"}
    crop, crop_bbox, error = _interior_crop(table_image, cell.get("bbox"))
    if error:
        return None, {"reason": error, "cell_bbox": _bbox(cell)}
    features = _n_features(crop)
    aspect = features.get("aspect_ratio")
    left_rail = features.get("left_rail_coverage", 0.0)
    right_rail = features.get("right_rail_coverage", 0.0)
    baseline = features.get("bottom_baseline_coverage", 1.0)
    qualifies = (features.get("reason") == "shape_not_specific_enough"
                 or features.get("reason") == "two_rails_without_baseline")
    qualifies = bool(qualifies and aspect is not None and 0.32 <= aspect <= 1.65
                     and left_rail >= 0.75 and right_rail >= 0.75 and baseline < 0.60
                     and features.get("components") in (None, 1))
    evidence = {
        "cell_bbox": _bbox(cell),
        "crop_bbox": crop_bbox,
        **features,
        "field_specific_qualifies": qualifies,
        "field_specific_gate": {
            "aspect_min": 0.32,
            "aspect_max": 1.65,
            "left_rail_min": 0.75,
            "right_rail_min": 0.75,
            "baseline_max_exclusive": 0.60,
        },
    }
    local_bbox = features.get("glyph_bbox_local")
    if local_bbox:
        evidence["glyph_bbox"] = [crop_bbox[0] + local_bbox[0], crop_bbox[1] + local_bbox[1],
                                  crop_bbox[0] + local_bbox[2], crop_bbox[1] + local_bbox[3]]
    return qualifies, evidence


def _legacy_value(raw):
    tokens = raw.split()
    if len(tokens) != 3 or tokens[0].upper() not in {"N", "S", "E", "W"}:
        return None, "legacy_three_token_grammar_unresolved"
    measurement, side = tokens[1], tokens[2]
    if measurement.upper() == "S":
        measurement = "5"
    elif not _NUMERIC_MARK.fullmatch(measurement):
        return None, "legacy_measurement_grammar_unresolved"
    if side == "5":
        side = "S"
    elif side.upper() not in {"N", "S"}:
        return None, "legacy_side_grammar_unresolved"
    if measurement == tokens[1] and side == tokens[2]:
        return raw, "legacy_three_token_slot_grammar"
    return f"{tokens[0]} {measurement} {side}", "legacy_three_token_slot_grammar"


def evaluate_location_slot(*, raw, field, physical_column, cell, table_image, layout,
                           row_record, mark_state, arrow_linked=False, survey="FROND_LOSS"):
    raw_text = _text(raw)
    result = _decision(raw_text, raw_text, "keep", "location_slot_not_applicable")
    if _survey_name(survey) != "FROND_LOSS":
        result["reason"] = "survey_guard"
        return result
    if not isinstance(layout, Mapping) or layout.get("verified") is not True:
        result["action"] = "abstain" if _text(field).upper() == "LOCATION" and raw_text else "keep"
        result["reason"] = "unverified_location_layout"
        return result
    column = _integer(physical_column)
    if column is None:
        result["reason"] = "invalid_physical_column"
        return result
    identity_ok, identity_reason = _cell_matches(cell, row_record, column)
    if not identity_ok:
        result["reason"] = identity_reason
        return result
    evidence = {
        "layout": layout.get("layout"),
        "location_group_columns": layout.get("location_group_columns", []),
        "physical_column": column,
        "field": _text(field),
        "cell_bbox": _bbox(cell),
    }
    if layout.get("layout") == "split_five_slot":
        if column != _integer(layout.get("terminal_direction_column")):
            result["reason"] = "not_terminal_direction_slot"
            result["evidence"] = evidence
            return result
        result["evidence"] = evidence
    elif layout.get("layout") == "legacy_three_token":
        if column != _integer(layout.get("legacy_composite_column")) or _text(field).upper() != "LOCATION":
            result["reason"] = "not_legacy_composite_slot"
            result["evidence"] = evidence
            return result
        result["evidence"] = evidence
    else:
        result["reason"] = "unsupported_location_layout"
        result["evidence"] = evidence
        return result
    if not raw_text or raw_text in _BLANK_MARKS:
        result["reason"] = "blank_or_dash_preserved"
        return result
    if arrow_linked or _text(mark_state).casefold() in {"arrow", "arrow_overwrite"}:
        result["reason"] = "arrow_or_propagated_value_preserved"
        return result
    source_raw = _json_map(row_record.get("_raw")).get(_text(field))
    if source_raw is not None and _text(source_raw) != raw_text:
        result["action"] = "abstain"
        result["reason"] = "raw_value_differs_from_saved_w7_source"
        result["evidence"] = evidence
        return result
    raw_states = _json_map(row_record.get("_states"))
    state = _text(mark_state).casefold()
    if state not in _DIRECT_MARK_STATES and not _is_direct_state(raw_states.get(_text(field))):
        result["reason"] = "not_direct_written_mark"
        result["evidence"] = evidence
        return result
    filled_from = _json_map(row_record.get("_filled_from"))
    if _text(field) in filled_from:
        result["reason"] = "saved_w7_arrow_link_preserved"
        result["evidence"] = evidence
        return result
    cell_text = _text(cell.get("text_before_arrow") or cell.get("text_page") or cell.get("text_cell") or cell.get("text"))
    if cell_text and re.sub(r"\s+", " ", cell_text) != re.sub(r"\s+", " ", raw_text):
        result["action"] = "abstain"
        result["reason"] = "cell_text_disagrees_with_saved_w7_source"
        result["evidence"] = {**evidence, "cell_text": cell_text}
        return result
    direct_body, body_evidence = _is_body_row(row_record)
    evidence["body_row"] = body_evidence
    if not direct_body:
        result["reason"] = "non_body_row_preserved"
        result["evidence"] = evidence
        return result
    bbox = _bbox(cell)
    height, width = table_image.shape[:2] if isinstance(table_image, np.ndarray) else (0, 0)
    try:
        ink = float(cell.get("ink"))
    except (TypeError, ValueError):
        ink = 0.0
    if (bbox is None or bbox[0] < 0 or bbox[1] < 0 or bbox[2] > width or bbox[3] > height
            or cell.get("frame_only_blank") is True or not math.isfinite(ink) or ink <= 0):
        result["action"] = "abstain"
        result["reason"] = "invalid_or_frame_only_cell_geometry"
        result["evidence"] = evidence
        return result
    if _text(layout.get("layout")) == "legacy_three_token":
        corrected, reason = _legacy_value(raw_text)
        if corrected is None:
            result["action"] = "abstain"
            result["reason"] = reason
            result["evidence"] = evidence
            return result
        result.update({"corrected": corrected, "action": "correct" if corrected != raw_text else "keep",
                       "reason": reason, "evidence": evidence})
        return result
    upper = raw_text.upper()
    if upper in {"N", "S"}:
        result["reason"] = "valid_terminal_direction_preserved"
        result["evidence"] = evidence
        return result
    if raw_text == "5":
        result.update({"corrected": "S", "action": "correct", "reason": "terminal_direction_5_to_s",
                       "evidence": evidence})
        return result
    if raw_text == "2":
        qualifies, shape_evidence = _shape_evidence(table_image, cell)
        evidence["n_shape"] = shape_evidence
        result["evidence"] = evidence
        if not qualifies:
            result["action"] = "abstain"
            result["reason"] = "terminal_two_shape_not_specific_enough"
            return result
        result.update({"corrected": "N", "action": "correct", "reason": "terminal_two_matches_n_shape",
                       "evidence": evidence})
        return result
    result.update({"action": "abstain", "reason": "invalid_terminal_direction_preserved_raw",
                   "evidence": evidence})
    return result

