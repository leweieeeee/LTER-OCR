import itertools

import math

import re

from functools import lru_cache

import cv2

import numpy as np

from .current_survey_policies import master_codes

_SIDE_HEADERS = {"SIDE_1_0", "SIDE_1_O", "SIDE_I_0", "SIDE_I_O"}


_SIDE_FIELDS = {"SIDE_1_0", "SIDE_IO"}


def _text(value):
    return "" if value is None else str(value)


def _name(value):
    return re.sub(r"[^A-Z0-9]+", "_", _text(value).upper()).strip("_")


def _survey(value):
    name = _name(value).replace("_", " ")
    return name[4:] if name.startswith("SBS ") else name


def _decision(raw, current, corrected, action, rule, evidence=None):
    return {
        "raw": raw,
        "corrected": corrected,
        "action": action,
        "rule": rule,
        "evidence": evidence or {},
    }


def _integer(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def _grid_headers(grid):
    if not isinstance(grid, dict):
        return None, {}
    header_row = _integer(grid.get("header_row"))
    cells = grid.get("cells")
    row_bounds = grid.get("row_bounds")
    col_bounds = grid.get("col_bounds")
    if (header_row is None or not isinstance(cells, list) or not isinstance(row_bounds, (list, tuple))
            or not isinstance(col_bounds, (list, tuple)) or len(row_bounds) < 2 or len(col_bounds) < 2):
        return header_row, {}
    headers = {}
    for item in cells:
        if not isinstance(item, dict) or _integer(item.get("row")) != header_row:
            continue
        column = _integer(item.get("col"))
        if column is None:
            continue
        headers.setdefault(column, []).append(_name(item.get("text_page", item.get("text", ""))))
    return header_row, headers


def _header_at(headers, physical_column):
    values = headers.get(physical_column, [])
    return values[0] if len(values) == 1 else None


def _cryptic_layout(grid):
    if not isinstance(grid, dict):
        return None
    header_row, headers = _grid_headers(grid)
    row_bounds = grid.get("row_bounds")
    col_bounds = grid.get("col_bounds")
    if (header_row != 0 or not isinstance(row_bounds, (list, tuple)) or len(row_bounds) < 3
            or not isinstance(col_bounds, (list, tuple)) or len(col_bounds) < 7):
        return None
    flattened = [(column, value) for column, values in headers.items() for value in values]
    transect = [column for column, value in flattened if value == "TRANSECT"]
    sections = [column for column, value in flattened
                if value.startswith("SECTION") and "0_20" in value and "20_40" in value]
    sides = [column for column, value in flattened if value in _SIDE_HEADERS]
    species = [column for column, value in flattened if value in {"SPECIES", "SP_CODE"}]
    sizes = [column for column, value in flattened if value.startswith("SIZE")]
    counts = [column for column, value in flattened if value == "COUNT"]
    if not all(len(values) == 1 for values in (transect, sections, sides, species, sizes, counts)):
        return None
    return {
        "headers": {column: values[0] for column, values in headers.items() if len(values) == 1},
        "transect_column": transect[0],
        "section_column": sections[0],
        "side_column": sides[0],
        "species_column": species[0],
        "size_column": sizes[0],
        "count_column": counts[0],
    }


def _cell_ok(grid, cell, physical_column):
    if not isinstance(cell, dict):
        return False, "missing_cell_geometry"
    column = _integer(physical_column)
    if column is None or _integer(cell.get("col")) != column:
        return False, "physical_column_mismatch"
    header_row = _integer(grid.get("header_row")) if isinstance(grid, dict) else None
    row = _integer(cell.get("row"))
    if header_row is None or row is None or row <= header_row:
        return False, "not_a_data_cell"
    if cell.get("split") or cell.get("split_fields"):
        return False, "split_cell"
    if cell.get("frame_only_blank") or cell.get("empty"):
        return False, "empty_cell"
    if cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow"):
        return False, "arrow_cell"
    return True, "verified_cell"


def _mark_written(mark_state):
    if isinstance(mark_state, dict):
        mark_state = mark_state.get("mark_class")
    return _text(mark_state).strip().lower() == "written"


def _read_pair(same_cell_reads):
    if not isinstance(same_cell_reads, dict):
        return None, None
    page = _text(same_cell_reads.get("page"))
    crop = _text(same_cell_reads.get("crop"))
    return page.strip(), crop.strip()


def _reads_support(page_read, crop_read, raw_value):
    return ((page_read == raw_value and crop_read == raw_value)
            or (page_read == "" and crop_read == raw_value)
            or (crop_read == "" and page_read == raw_value))


def _verified_read_support(page_read, crop_read, raw_value, single_read_verified):
    if page_read == raw_value and crop_read == raw_value:
        return True
    return bool(single_read_verified and (
        page_read == raw_value and crop_read == ""
        or crop_read == raw_value and page_read == ""
    ))


def _unsafe_mark(cell, mark_state, arrow_linked, shaft_runs):
    unsafe = _unsafe_arrow(cell, arrow_linked, shaft_runs)
    if unsafe:
        return unsafe
    if not _mark_written(mark_state):
        return "mark_not_written"
    return None


def _unsafe_arrow(cell, arrow_linked, shaft_runs):
    if arrow_linked:
        return "arrow_linked"
    if isinstance(cell, dict) and (cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")):
        return "arrow_cell"
    if shaft_runs:
        return "shaft_run_intersects_cell"
    return None


def _gray(image):
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
        return None
    if not np.issubdtype(image.dtype, np.number):
        return None
    array = image
    if np.issubdtype(array.dtype, np.floating):
        if not np.isfinite(array).all():
            return None
        if array.size and float(np.max(array)) <= 1.0:
            array = array * 255
    array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return array
    if array.shape[2] == 3:
        return cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    if array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
    return None


def _clean_cell_crop(gray):
    height, width = gray.shape[:2]
    dark = (gray < 160).astype(np.uint8) * 255
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 31, 5)
    binary = cv2.bitwise_or(dark, adaptive)
    frame = np.zeros_like(binary)
    kernels = ((True, np.ones((1, max(3, int(width * 0.8))), np.uint8)),
               (False, np.ones((max(3, int(height * 0.8)), 1), np.uint8)))
    for horizontal, kernel in kernels:
        lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(lines, 8)
        for index in range(1, count):
            x, y, line_width, line_height, _ = (int(value) for value in stats[index])
            if horizontal:
                at_edge = y + line_height <= height * 0.15 or y >= height * 0.85
                spans = x <= 2 and x + line_width >= width - 2
            else:
                at_edge = x + line_width <= width * 0.15 or x >= width * 0.85
                spans = y <= 2 and y + line_height >= height - 2
            if at_edge and spans:
                frame[labels == index] = 255
    frame = cv2.dilate(frame, np.ones((3, 3), np.uint8))
    clean = cv2.bitwise_and(binary, cv2.bitwise_not(frame))
    clean[:2] = 0
    clean[-2:] = 0
    clean[:, :2] = 0
    clean[:, -2:] = 0
    return clean


def _glyph_features(table_image, cell):
    gray = _gray(table_image)
    if gray is None:
        return None, "invalid_table_image"
    try:
        x1, y1, x2, y2 = (float(value) for value in cell.get("bbox"))
    except (TypeError, ValueError, AttributeError):
        return None, "invalid_cell_geometry"
    height, width = gray.shape[:2]
    if (not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or x1 < 0 or y1 < 0
            or x2 > width or y2 > height or x2 <= x1 or y2 <= y1):
        return None, "invalid_cell_geometry"
    x1, y1 = int(math.floor(x1)), int(math.floor(y1))
    x2, y2 = int(math.ceil(x2)), int(math.ceil(y2))
    margin = 2
    if x2 - x1 <= 2 * margin + 8 or y2 - y1 <= 2 * margin + 8:
        return None, "invalid_cell_geometry"
    crop = gray[y1 + margin:y2 - margin, x1 + margin:x2 - margin]
    if crop.size == 0:
        return None, "invalid_cell_geometry"
    ink = cv2.morphologyEx(_clean_cell_crop(crop), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    ink = (ink > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    components = [index for index in range(1, count) if stats[index, cv2.CC_STAT_AREA] >= 8]
    component = components[0] if len(components) == 1 else None
    ignored_areas = []
    if len(components) > 1:
        loop_components = []
        for index in components:
            x, y, glyph_width, glyph_height, area = (int(value) for value in stats[index])
            component_mask = (labels == index).astype(np.uint8) * 255
            contours, hierarchy = cv2.findContours(component_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            has_hole = bool(hierarchy is not None and any(hierarchy[0][item][3] >= 0 for item in range(len(contours))))
            ratio = glyph_width / max(1, glyph_height)
            if has_hole and glyph_height >= 12 and area >= 40 and 0.45 <= ratio <= 1.60:
                loop_components.append(index)
        if len(loop_components) != 1:
            areas = sorted((int(stats[index, cv2.CC_STAT_AREA]) for index in components), reverse=True)
            return {"components": len(components), "component_areas": areas}, "not_one_isolated_glyph"
        component = loop_components[0]
        ignored_areas = sorted((int(stats[index, cv2.CC_STAT_AREA]) for index in components if index != component), reverse=True)
    x, y, glyph_width, glyph_height, area = (int(value) for value in stats[component])
    touches_edge = bool(x <= 0 or y <= 0 or x + glyph_width >= crop.shape[1] - 1
                        or y + glyph_height >= crop.shape[0] - 1)
    if glyph_height < 12 or glyph_width < 2 or area < 18:
        return {"components": 1, "width": glyph_width, "height": glyph_height, "area": area}, "glyph_too_small"
    mask = (labels == component).astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = []
    if hierarchy is not None:
        for index, contour in enumerate(contours):
            if hierarchy[0][index][3] >= 0:
                holes.append(float(cv2.contourArea(contour)))
    external_area = float(max((cv2.contourArea(contour) for index, contour in enumerate(contours)
                               if hierarchy is None or hierarchy[0][index][3] < 0), default=0.0))
    aspect_ratio = float(glyph_width / glyph_height)
    fill_ratio = float(area / (glyph_width * glyph_height))
    feature = {
        "components": 1,
        "glyph_bbox_local": [x, y, x + glyph_width, y + glyph_height],
        "width": glyph_width,
        "height": glyph_height,
        "area": area,
        "aspect_ratio": round(aspect_ratio, 4),
        "fill_ratio": round(fill_ratio, 4),
        "touches_cell_interior_edge": touches_edge,
        "hole_count": len(holes),
        "hole_area_ratio": round(max(holes, default=0.0) / external_area, 4) if external_area else 0.0,
    }
    if ignored_areas:
        feature["other_component_areas"] = ignored_areas
    return feature, None


def _direction_shape(feature, target):
    if not feature or feature.get("components") != 1:
        return False
    if target == "I":
        return (feature.get("aspect_ratio", 1.0) <= 0.45 and feature.get("height", 0) >= 14
                and feature.get("area", 0) >= 18 and feature.get("hole_count", 0) == 0)
    return (0.55 <= feature.get("aspect_ratio", 0.0) <= 1.55
            and feature.get("height", 0) >= 12 and feature.get("area", 0) >= 40
            and 0.12 <= feature.get("fill_ratio", 1.0) <= 0.70)


def classify_cryptic_side_cell(*, survey, column_alias, field, physical_column, grid, cell,
                               table_image, raw_text, current_text, mark_state, same_cell_reads,
                               shaft_runs=(), arrow_linked=False):
    raw = _text(raw_text)
    current = _text(current_text)
    if _survey(survey) != "CRYPTIC FISH":
        return _decision(raw, current, current, "keep", "survey_guard")
    alias = _name(column_alias)
    if alias not in _SIDE_HEADERS or _name(field) not in _SIDE_FIELDS:
        return _decision(raw, current, current, "keep", "side_field_alias_guard")
    layout = _cryptic_layout(grid)
    column = _integer(physical_column)
    if not layout or column != layout["side_column"] or layout["headers"].get(column) not in _SIDE_HEADERS:
        return _decision(raw, current, current, "keep", "cryptic_layout_guard")
    valid_cell, cell_rule = _cell_ok(grid, cell, physical_column)
    if not valid_cell:
        return _decision(raw, current, current, "abstain", cell_rule, {"physical_column": column})
    if current.strip().upper() in {"I", "O"}:
        return _decision(raw, current, current, "keep", "valid_side_literal_preserved")
    raw_value = raw.strip()
    current_value = current.strip()
    restore_o = current_value == "" and raw_value in {"", "0", "O"}
    if restore_o:
        unsafe = _unsafe_arrow(cell, arrow_linked, shaft_runs)
        if unsafe:
            return _decision(raw, current, current, "abstain", unsafe,
                             {"shaft_run_count": len(shaft_runs or [])})
        mark_name = _text(mark_state.get("mark_class") if isinstance(mark_state, dict) else mark_state).strip().lower()
        if mark_name not in {"written", "uncertain"}:
            return _decision(raw, current, current, "keep", "empty_side_read_preserved")
        page_read, crop_read = _read_pair(same_cell_reads)
        if page_read != "O" or crop_read != "O":
            return _decision(raw, current, current, "abstain", "same_cell_reads_do_not_support_oval",
                             {"page_read": page_read, "crop_read": crop_read})
        features, error = _glyph_features(table_image, cell)
        evidence = {"page_read": page_read, "crop_read": crop_read, **(features or {})}
        if error:
            return _decision(raw, current, current, "abstain", error, evidence)
        if not _direction_shape(features, "O"):
            return _decision(raw, current, current, "abstain", "glyph_shape_not_specific", evidence)
        return _decision(raw, current, "O", "correct", "isolated_cryptic_side_oval_recovered", evidence)
    if current_value != raw_value or raw_value not in {"1", "0"}:
        return _decision(raw, current, current, "keep", "not_unchanged_digit_side_read")
    unsafe = _unsafe_mark(cell, mark_state, arrow_linked, shaft_runs)
    if unsafe:
        return _decision(raw, current, current, "abstain", unsafe,
                         {"shaft_run_count": len(shaft_runs or [])})
    page_read, crop_read = _read_pair(same_cell_reads)
    if not _reads_support(page_read, crop_read, raw.strip()):
        return _decision(raw, current, current, "abstain", "same_cell_reads_do_not_agree",
                         {"page_read": page_read, "crop_read": crop_read})
    target = "I" if raw.strip() == "1" else "O"
    features, error = _glyph_features(table_image, cell)
    evidence = {"page_read": page_read, "crop_read": crop_read, **(features or {})}
    if error:
        return _decision(raw, current, current, "abstain", error, evidence)
    if not _direction_shape(features, target):
        return _decision(raw, current, current, "abstain", "glyph_shape_not_specific", evidence)
    return _decision(raw, current, target, "correct", "isolated_cryptic_side_glyph", evidence)


def classify_section_range_cell(*, survey, column_alias, field, physical_column, grid, cell,
                                raw_text, current_text, mark_state, same_cell_reads,
                                shaft_runs=(), arrow_linked=False, single_read_verified=False):
    raw = _text(raw_text)
    current = _text(current_text)
    if _survey(survey) != "CRYPTIC FISH":
        return _decision(raw, current, current, "keep", "survey_guard")
    alias = _name(column_alias)
    if not alias.startswith("SECTION") or not _name(field).startswith("SECTION"):
        return _decision(raw, current, current, "keep", "section_field_alias_guard")
    layout = _cryptic_layout(grid)
    column = _integer(physical_column)
    if not layout or column != layout["section_column"]:
        return _decision(raw, current, current, "keep", "cryptic_layout_guard")
    valid_cell, cell_rule = _cell_ok(grid, cell, physical_column)
    if not valid_cell:
        return _decision(raw, current, current, "abstain", cell_rule, {"physical_column": column})
    if current.strip() in {"0-20", "20-40"}:
        return _decision(raw, current, current, "keep", "valid_section_literal_preserved")
    if current.strip() != "2040" or raw.strip() != "2040":
        return _decision(raw, current, current, "keep", "not_exact_section_candidate")
    unsafe = _unsafe_mark(cell, mark_state, arrow_linked, shaft_runs)
    if unsafe:
        return _decision(raw, current, current, "abstain", unsafe,
                         {"shaft_run_count": len(shaft_runs or [])})
    page_read, crop_read = _read_pair(same_cell_reads)
    if not _verified_read_support(page_read, crop_read, "2040", single_read_verified):
        return _decision(raw, current, current, "abstain", "same_cell_reads_do_not_agree",
                         {"page_read": page_read, "crop_read": crop_read,
                          "single_read_verified": bool(single_read_verified)})
    return _decision(raw, current, "20-40", "correct", "exact_section_range_format", {
        "header": layout["headers"].get(column),
        "page_read": page_read,
        "crop_read": crop_read,
        "single_read_verified": bool(single_read_verified),
    })


@lru_cache(maxsize=1)
def _master_snapshot():
    return master_codes()


def _code_values(values):
    if values is None:
        return []
    if isinstance(values, str):
        return [values.strip().upper()] if values.strip() else []
    if isinstance(values, dict):
        values = values.keys()
    try:
        return [_text(value).strip().upper() for value in values if _text(value).strip()]
    except TypeError:
        return []


def _survey_master(survey):
    normalized = _survey(survey)
    if normalized not in {"CRYPTIC FISH", "DETRITUS"}:
        return normalized, set(), ""
    _, by_survey, master_sha = _master_snapshot()
    return normalized, set(by_survey.get(normalized, set())), master_sha


def _species_header_ok(survey, column_alias, field, physical_column, grid):
    column = _integer(physical_column)
    alias = _name(column_alias)
    field_name = _name(field)
    if survey == "CRYPTIC FISH":
        layout = _cryptic_layout(grid)
        if not layout or column != layout["species_column"]:
            return False, None, "cryptic_layout_guard"
        if alias not in {"SPECIES", "SP_CODE"} or field_name not in {"SPECIES", "SP_CODE"}:
            return False, None, "species_field_alias_guard"
        return True, layout["headers"].get(column), "verified_cryptic_species_slot"
    if survey == "DETRITUS":
        header_row, headers = _grid_headers(grid)
        header = _header_at(headers, column) if column is not None else None
        if header_row is None or column is None or header != "SP_CODE":
            return False, None, "detritus_code_layout_guard"
        if alias != "SP_CODE" or field_name != "SP_CODE":
            return False, None, "species_field_alias_guard"
        return True, header, "verified_detritus_code_slot"
    return False, None, "survey_guard"


def _legend_support(candidate, page_legend_codes):
    values = _code_values(page_legend_codes)
    return values.count(candidate.upper()) == 1


def _mapped_candidates(raw, survey_master, codebook, page_legend_codes):
    if not re.fullmatch(r"[A-Z0-9]{2,6}", raw) or not any(char in raw for char in "20"):
        return set()
    choices = []
    for char in raw:
        if char == "2":
            choices.append(("2", "Z"))
        elif char == "0":
            choices.append(("0", "O"))
        else:
            choices.append((char,))
    candidates = set()
    for values in itertools.product(*choices):
        candidate = "".join(values)
        if candidate == raw:
            continue
        canonical = next((code for code in survey_master if code.casefold() == candidate.casefold()), None)
        if canonical is None or canonical.upper() not in codebook:
            continue
        if _legend_support(canonical, page_legend_codes):
            candidates.add(canonical)
    return candidates


def classify_species_code_cell(*, survey, column_alias, field, physical_column, grid, cell,
                               raw_text, current_text, mark_state, same_cell_reads,
                               page_legend_codes, codebook_codes=None, shaft_runs=(),
                               arrow_linked=False, single_read_verified=False):
    raw = _text(raw_text)
    current = _text(current_text)
    normalized_survey, survey_master, master_sha = _survey_master(survey)
    if normalized_survey not in {"CRYPTIC FISH", "DETRITUS"}:
        return _decision(raw, current, current, "keep", "survey_guard")
    header_ok, physical_header, header_rule = _species_header_ok(
        normalized_survey, column_alias, field, physical_column, grid
    )
    if not header_ok:
        return _decision(raw, current, current, "keep", header_rule)
    valid_cell, cell_rule = _cell_ok(grid, cell, physical_column)
    if not valid_cell:
        return _decision(raw, current, current, "abstain", cell_rule,
                         {"physical_column": _integer(physical_column), "physical_header": physical_header})
    if not raw.strip() or raw.strip() in {"-", "—", "–", "."}:
        return _decision(raw, current, current, "keep", "empty_or_mark_preserved")
    raw_token = raw.strip()
    current_token = current.strip()
    master_by_fold = {code.casefold(): code for code in survey_master}
    if raw_token.casefold() in master_by_fold:
        return _decision(raw, current, current, "keep", "valid_raw_master_code_preserved", {
            "physical_header": physical_header,
            "master_sha256": master_sha,
        })
    if current_token.casefold() in master_by_fold:
        return _decision(raw, current, current, "keep", "valid_current_master_code_preserved", {
            "physical_header": physical_header,
            "master_sha256": master_sha,
        })
    if current_token != raw_token:
        return _decision(raw, current, current, "keep", "candidate_differs_from_raw", {
            "physical_header": physical_header,
            "master_sha256": master_sha,
        })
    unsafe = _unsafe_mark(cell, mark_state, arrow_linked, shaft_runs)
    if unsafe:
        return _decision(raw, current, current, "abstain", unsafe, {
            "physical_header": physical_header,
            "master_sha256": master_sha,
            "shaft_run_count": len(shaft_runs or []),
        })
    page_read, crop_read = _read_pair(same_cell_reads)
    if not _verified_read_support(page_read, crop_read, raw_token, single_read_verified):
        return _decision(raw, current, current, "abstain", "same_cell_reads_do_not_agree", {
            "physical_header": physical_header,
            "page_read": page_read,
            "crop_read": crop_read,
            "single_read_verified": bool(single_read_verified),
            "master_sha256": master_sha,
        })
    if normalized_survey == "CRYPTIC FISH" and raw_token.count(".") == 1:
        period_index = raw_token.find(".")
        if 0 < period_index < len(raw_token) - 1:
            candidate_raw = raw_token[:period_index] + raw_token[period_index + 1:]
            candidate = master_by_fold.get(candidate_raw.casefold())
            if candidate and _legend_support(candidate, page_legend_codes):
                return _decision(raw, current, candidate, "correct", "unique_cryptic_period_removal", {
                    "physical_header": physical_header,
                    "candidate": candidate,
                    "page_read": page_read,
                    "crop_read": crop_read,
                    "single_read_verified": bool(single_read_verified),
                    "same_page_legend_match": candidate,
                    "master_sha256": master_sha,
                })
    if normalized_survey == "DETRITUS":
        codebook = set(_code_values(codebook_codes))
        candidates = _mapped_candidates(raw_token.upper(), survey_master, codebook, page_legend_codes)
        if len(candidates) == 1:
            candidate = next(iter(candidates))
            return _decision(raw, current, candidate, "correct", "unique_detritus_code_slot_map", {
                "physical_header": physical_header,
                "candidate": candidate,
                "page_read": page_read,
                "crop_read": crop_read,
                "single_read_verified": bool(single_read_verified),
                "codebook_match": candidate.upper(),
                "same_page_legend_match": candidate,
                "master_sha256": master_sha,
            })
        return _decision(raw, current, current, "abstain", "detritus_code_map_not_unique", {
            "physical_header": physical_header,
            "candidate_count": len(candidates),
            "candidates": sorted(candidates),
            "master_sha256": master_sha,
        })
    return _decision(raw, current, current, "abstain", "no_unique_cryptic_code_candidate", {
        "physical_header": physical_header,
        "page_read": page_read,
        "crop_read": crop_read,
        "single_read_verified": bool(single_read_verified),
        "master_sha256": master_sha,
    })

