import json

import math

import re

import cv2

import numpy as np

from .engine import ALIASES, norm_label as normalize_label, string_value

from .current_corrections_support import DASHES

from .current_recognition_policies import strict_date

from .current_survey_policies import master_codes, one_edit

from .date_marks import DateCandidate, GlyphComponent, PrefixGeometry, verify_date_separator_override, verify_fused_printed_prefix

from .side_direction import classify_side_n_from_cell

from .frond_paths import resolve_frond_layout

from .combined_transect_side import apply_combined_transect_side, identify_layout

from .field_codes import classify_cryptic_side_cell, classify_section_range_cell, classify_species_code_cell, _clean_cell_crop, _gray

from .streaks import detect_header_spanning_streaks, evaluate_streak_cell

PHYSICAL_ROLES = {
    "FROND_DENSITY": {
        "TRANSECT": "int",
        "SIDE_N_OR_S": "code",
        "DIST": "decimal",
        "DISTANCE_M": "decimal",
        "DISTANCE": "decimal",
        "F_1M": "int",
        "FRONDS_1M": "int",
        "F_SFC": "int",
        "FRONDS_SFC": "int",
        "SFC_LONG": "decimal",
        "MEAN_F": "decimal",
        "DEPTH": "decimal",
        "C_P_T": "code",
    },
    "FROND_LOSS": {
        "F_1M": "int",
        "OLD": "int",
        "NEW": "int",
        "PLANT_TAG": "identifier",
        "LOCATION": "text",
    },
    "DETRITUS": {
        "DATE": "date",
        "SITE": "code",
        "TRANSECT": "int",
        "QUAD": "int_expression",
        "SP_CODE": "code",
        "WET_WT": "decimal",
    },
    "CRYPTIC_FISH": {
        "SIDE_1_0": "cryptic_side",
    },
}


def _survey(context):
    return str(context.get("survey_family") or context.get("survey") or "").upper().replace("SBS_", "")


def _field(column, info, survey):
    name = normalize_label(column)
    if survey == "CRYPTIC_FISH" and name == "SIDE_1_0":
        return "SIDE_IO"
    if survey == "FROND_DENSITY" and name == "SIDE_N_OR_S":
        return "SIDE"
    configured = info.get("hard_field") or info.get("history_column")
    if configured:
        return normalize_label(configured)
    return ALIASES.get(name, name)


def _physical_role(column, field, context):
    profile = PHYSICAL_ROLES.get(_survey(context), {})
    return profile.get(normalize_label(column)) or profile.get(field)


def _loads_json(value):
    try:
        parsed = json.loads(string_value(value) or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _arrow_runs(arrow_inputs, key):
    data = (arrow_inputs or {}).get(key, {})
    return data.get("runs", []) if isinstance(data, dict) else data or []


def _geometry_valid(cell):
    try:
        x1, y1, x2, y2 = (float(value) for value in cell.get("bbox"))
        return all(math.isfinite(value) for value in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1
    except (TypeError, ValueError, AttributeError):
        return False


def _verified_cryptic_layout(grid):
    if not isinstance(grid, dict) or int(grid.get("header_row", -1)) != 0:
        return False
    if len(grid.get("row_bounds", [])) < 3 or len(grid.get("col_bounds", [])) < 6:
        return False
    headers = {}
    for cell in grid.get("cells", []):
        if int(cell.get("row", -1)) != 0:
            continue
        headers[int(cell.get("col", -1))] = normalize_label(cell.get("text_page", cell.get("text", "")))
    required = (
        lambda name: name == "TRANSECT",
        lambda name: name.startswith("SECTION"),
        lambda name: name in ("SIDE_1_0", "SIDE_1_O", "SIDE_I_0", "SIDE_I_O"),
        lambda name: name == "SPECIES",
        lambda name: name.startswith("SIZE"),
        lambda name: name == "COUNT",
    )
    return all(sum(test(name) for name in headers.values()) == 1 for test in required)


def _apply_combined_transect_side(out, frame, field_report, cells, survey, trace):
    if survey != "FROND_DENSITY":
        return
    table_inputs = {}
    for key, cell_info in cells.items():
        cell = cell_info.get("cell", {})
        if cell.get("col") == 0 and cell_info.get("grid") is not None:
            table_inputs.setdefault(key[:2], cell_info)
    frame_rows = {
        (string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row"))): index
        for index, row in frame.iterrows()
    }
    for (page, table), cell_info in table_inputs.items():
        image = cell_info.get("table_image")
        if image is None:
            continue
        result = apply_combined_transect_side(
            cell_info["grid"], image, ocr_boxes=cell_info.get("page_ocr_boxes", []), column=0
        )
        if not result.get("layout_eligible"):
            continue
        for decision in result.get("cells", []):
            state = decision.get("state")
            if state not in ("direct", "repeat"):
                continue
            row_id = string_value(decision.get("row"))
            index = frame_rows.get((page, table, row_id))
            if index is None:
                continue
            physical_columns = [
                column for column in field_report
                if (cells.get((page, table, row_id, column)) or {}).get("cell", {}).get("col") == 0
            ]
            if len(physical_columns) != 1:
                continue
            column = physical_columns[0]
            proposed = string_value(decision.get("value"))
            if not proposed:
                continue
            source_row = decision.get("source_row") if state == "repeat" else None
            if state == "repeat":
                source_id = string_value(source_row)
                source_index = frame_rows.get((page, table, source_id))
                if source_index is None or string_value(out.at[source_index, column]) != proposed:
                    continue
            before = string_value(out.at[index, column])
            original_link = _loads_json(out.at[index, "_filled_from"]).get(column) if "_filled_from" in out else None
            out.at[index, column] = proposed
            _write_filled_from(out, index, column, source_row)
            trace.append({
                "stage": "W8H",
                "id": {"page": page, "table": table, "row": row_id, "column": column, "physical_col": 0},
                "field": column,
                "raw": string_value(frame.at[index, column]),
                "before": before,
                "after": proposed,
                "action": "correct",
                "rule": "combined_transect_side_" + state,
                "evidence": ["saved-grid:column0", "saved-table-image:index-strip", *decision.get("reasons", [])],
                "source_row": source_row,
                "original_link": original_link,
                "layout": result.get("layout"),
            })


def _apply_cryptic_streaks(out, field_report, cells, context, marks, trace):
    if _survey(context) != "CRYPTIC_FISH":
        return
    table_inputs = {}
    for key, cell_info in cells.items():
        grid = cell_info.get("grid")
        if grid is not None and _verified_cryptic_layout(grid):
            table_inputs.setdefault(key[:2], cell_info)
    streaks_by_table = {}
    mark_by_key = {
        (item.get("id", {}).get("page"), item.get("id", {}).get("table"),
         item.get("id", {}).get("row"), item.get("id", {}).get("column")): item
        for item in marks
    }
    arrow_sources = set()
    for _, row in out.iterrows():
        page, table = string_value(row.get("_page")), string_value(row.get("_table"))
        for column, source in _loads_json(row.get("_filled_from", "")).items():
            arrow_sources.add((page, table, string_value(source), column))
    for index, row in out.iterrows():
        page, table = string_value(row.get("_page")), string_value(row.get("_table"))
        for column in field_report:
            raw = string_value(row.get(column)).strip()
            if raw not in ("1", "11"):
                continue
            key = (page, table, string_value(row.get("_row")), column)
            cell_info = cells.get(key) or {}
            cell = cell_info.get("cell", {})
            grid = cell_info.get("grid")
            layout = cell_info.get("grid_layout")
            image = cell_info.get("table_image")
            if not (_geometry_valid(cell) and layout and image is not None and _verified_cryptic_layout(grid)):
                continue
            if (page, table) not in streaks_by_table:
                streaks_by_table[(page, table)] = _cryptic_streak_lines(
                    table_inputs[(page, table)], image, layout
                )
            links = _loads_json(row.get("_filled_from", ""))
            mark = mark_by_key.get(key, {})
            arrow_linked = bool(
                column in links or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")
                or mark.get("mark_class") in ("arrow", "arrow_overwrite")
                or (page, table, key[2], column) in arrow_sources
            )
            try:
                data_row = int(cell.get("row")) - int(grid.get("header_row", 0))
                physical_col = int(cell.get("col"))
            except (TypeError, ValueError, AttributeError):
                continue
            decision = evaluate_streak_cell(
                image, layout, streaks_by_table[(page, table)], row=data_row,
                physical_col=physical_col, raw=raw, arrow_linked=arrow_linked,
                verified_cryptic_layout=True,
            )
            if decision.get("action") != "abstain_blank":
                continue
            before = string_value(out.at[index, column])
            out.at[index, column] = ""
            trace.append({
                "stage": "W8H",
                "id": {"page": page, "table": table, "row": key[2], "column": column,
                       "physical_col": physical_col},
                "field": column,
                "raw": string_value(row.get(column)),
                "before": before,
                "after": "",
                "action": "abstain",
                "rule": "cryptic_header_spanning_streak_blank",
                "evidence": [decision.get("reason", ""), *decision.get("streak_contrasts", [])],
                "decision": decision,
                "arrow_linked": arrow_linked,
            })


def _write_filled_from(frame, index, column, source_row=None):
    if "_filled_from" not in frame.columns:
        return
    links = _loads_json(frame.at[index, "_filled_from"])
    if source_row is None:
        links.pop(column, None)
    else:
        links[column] = _coerce_link_row(frame, column, source_row)
    frame.at[index, "_filled_from"] = json.dumps(links, sort_keys=True, ensure_ascii=False)


def _coerce_link_row(frame, column, source_row):
    exemplar = None
    for value in frame.get("_filled_from", []):
        candidate = _loads_json(value).get(column)
        if candidate is not None:
            exemplar = candidate
            break
    if isinstance(exemplar, bool):
        return source_row
    if isinstance(exemplar, int):
        try:
            return int(source_row)
        except (TypeError, ValueError):
            return source_row
    if isinstance(exemplar, float):
        try:
            numeric = float(source_row)
            return int(numeric) if numeric.is_integer() else numeric
        except (TypeError, ValueError):
            return source_row
    if isinstance(exemplar, str):
        return string_value(source_row)
    return source_row


def _mark_source_row(decision, frame=None, column=None):
    source_id = decision.get("source_id") or decision.get("source")
    if isinstance(source_id, dict):
        row = source_id.get("row")
        return _coerce_link_row(frame, column, row) if frame is not None and column else row
    row = decision.get("source_row")
    return _coerce_link_row(frame, column, row) if row is not None and frame is not None and column else row


def _sync_filled_fields(frame):
    if "_filled" not in frame.columns or "_filled_from" not in frame.columns:
        return
    for index, row in frame.iterrows():
        links = _loads_json(row.get("_filled_from", ""))
        linked = [column for column in frame.columns if column in links]
        frame.at[index, "_filled"] = ",".join(linked)


def _sources(row, cell, column):
    result = []
    if cell.get("frame_only_blank") is True:
        return result
    if not _geometry_valid(cell or {}):
        return result
    if cell:
        for key, confidence_key, source in (("text_page", "conf_page", "page"), ("text_cell", "conf_cell", "cell")):
            value = string_value(cell.get(key)).strip()
            if value:
                try:
                    confidence = float(cell.get(confidence_key) or 0)
                except (TypeError, ValueError):
                    confidence = 0.0
                result.append({"value": value, "confidence": confidence, "source": source})
    alternatives = _loads_json(row.get("_alts", "")).get(column, [])
    if isinstance(alternatives, list):
        for item in alternatives:
            if isinstance(item, (list, tuple)) and item:
                try:
                    confidence = float(item[1]) if len(item) > 1 else 0.0
                except (TypeError, ValueError):
                    confidence = 0.0
                if string_value(item[0]).strip():
                    result.append({"value": string_value(item[0]).strip(), "confidence": confidence, "source": "saved_alternative"})
    return result


def _valid_numeric(value, role, allow_decimal_comma=False):
    value = value.strip()
    if role == "int_expression":
        return bool(re.fullmatch(r"[+-]?\d+|\d+(?:\s*[,;]\s*\d+)+|\d+\s*[-–—]\s*\d+", value))
    if role == "int":
        return bool(re.fullmatch(r"[+-]?\d+", value))
    if role == "decimal":
        return bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", value)
                    or allow_decimal_comma and re.fullmatch(r"[+-]?\d+,\d+", value))
    return True


def _quad_size_slot(column, survey):
    return survey == "QUAD" and bool(re.fullmatch(r"SIZE(?:_\d+)?", normalize_label(column)))


def _value_valid_for_cell(value, role, column, survey):
    if survey == "DETRITUS" and normalize_label(column) == "QUAD":
        from .quad_qualifiers import is_valid_qualified_quad

        if is_valid_qualified_quad(value, survey=survey, field="QUAD"):
            return True
    if (survey == "QUAD" and role == "int"
            and re.fullmatch(r"COUNT(?:_\d+)?", normalize_label(column))
            and re.fullmatch(r"[+-]?\d+(?:\s*[,;]\s*\d+)+", string_value(value).strip())):
        return True
    return _valid_numeric(value, role, allow_decimal_comma=_quad_size_slot(column, survey))


def _hard_value_valid(value, field, role, row, context, allow_dash=False, column=None):
    value = string_value(value).strip()
    if not value:
        return True
    survey = _survey(context)
    if value in DASHES:
        return allow_dash
    if field == "SITE":
        row_allowed = _row_constraints(row, field, context)
        allowed = row_allowed if row_allowed is not None else _allowed(context, field)
        if row_allowed is not None or allowed:
            parts = [part.strip().upper() for part in value.split("/")]
            return bool(parts) and all(part in allowed for part in parts)
    if field == "SIDE" and survey == "FROND_DENSITY":
        return value.upper() in {"N", "S"}
    if survey == "CRYPTIC_FISH" and field == "SIDE_IO":
        return value.upper() in {"I", "O", "1", "0"}
    if field == "LOCATION" and survey == "FROND_LOSS":
        return _location_correction(value, field, context) is not None
    if role == "identifier":
        return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{2,}", value))
    if role in ("int", "decimal", "int_expression"):
        return _value_valid_for_cell(value, role, column, survey)
    if role == "date":
        return strict_date(value) is not None
    if role == "code":
        allowed = _allowed(context, field)
        return not allowed or value.upper() in allowed
    return True


def _mark_value_valid(value, field, role, mark_class, row, context, column=None):
    return _hard_value_valid(value, field, role, row, context,
                             allow_dash=mark_class in {"dash", "arrow_overwrite", "arrow"},
                             column=column)


def _legend_codes(cell_info, allowed):
    result = {}
    sources = (("table_ocr", cell_info.get("page_ocr_boxes", [])),
               ("page_ocr_legend", cell_info.get("page_legend_ocr_boxes", [])))
    pattern = re.compile(r"^([A-Za-z][A-Za-z0-9]{1,5})(?:\s*[-:]\s*|\s+)(.{4,})$")
    for source_name, boxes in sources:
        for item in boxes:
            text = string_value(item.get("text", "")).strip()
            try:
                confidence = float(item.get("conf", 0))
            except (TypeError, ValueError):
                confidence = 0.0
            match = pattern.match(text)
            if confidence < 0.9 or not match:
                continue
            code = match.group(1).upper()
            if code not in allowed:
                continue
            evidence = {"text": text, "confidence": confidence, "source": source_name,
                        "source_path": string_value(cell_info.get("page_legend_source"))
                        if source_name == "page_ocr_legend" else "",
                        "bbox": item.get("bbox")}
            if code not in result:
                result[code] = {**evidence, "additional_sources": []}
            else:
                result[code]["additional_sources"].append(evidence)
    return result


def _typed_role_verified(column, field, role, info, cell, context):
    if not _geometry_valid(cell) or cell.get("col") is None or role not in ("int", "decimal", "int_expression"):
        return False
    explicit = _physical_role(column, field, context)
    if explicit:
        return explicit == role
    if _survey(context) == "QUAD":
        name = normalize_label(column)
        if re.fullmatch(r"COUNT(?:_\d+)?", name):
            return role == "int"
        if re.fullmatch(r"SIZE(?:_\d+)?", name):
            return role == "decimal"
    return string_value(info.get("type_source", "")).startswith("same-survey source schema / recognized column name")


def _grid_header(grid, physical_column):
    if not isinstance(grid, dict) or physical_column is None:
        return ""
    try:
        header_row = int(grid.get("header_row"))
        target_column = int(physical_column)
    except (TypeError, ValueError):
        return ""
    values = [normalize_label(item.get("text_page", item.get("text", "")))
              for item in grid.get("cells", [])
              if isinstance(item, dict) and item.get("row") == header_row
              and item.get("col") == target_column]
    return values[0] if len(values) == 1 else ""


def _nonconflicting_same_cell_reads(cell, raw):
    raw = string_value(raw).strip()
    reads = {name: string_value(cell.get(name)).strip()
             for name in ("text_page", "text_cell")}
    nonempty = [value for value in reads.values() if value]
    if not raw or not nonempty or raw not in nonempty or any(value != raw for value in nonempty):
        return None
    return reads


def _read_pair_adapter(row, column, cell, raw):
    reads = _nonconflicting_same_cell_reads(cell, raw)
    if reads is None or all(reads.values()):
        return None
    alternatives = _loads_json(row.get("_alts", "")).get(column, [])
    alt_values = [string_value(item[0]).strip() for item in alternatives
                  if isinstance(item, (list, tuple)) and item and string_value(item[0]).strip()]
    if any(value != string_value(raw).strip() for value in alt_values):
        return None
    pair = {"page": reads["text_page"], "crop": reads["text_cell"]}
    missing = [name for name, value in pair.items() if not value]
    return pair, {"actual": pair, "missing_mode": missing[0],
                  "reason": "one_same_cell_read_matches_W7_and_other_mode_is_empty"}


def _typed_candidate(source, role, options):
    value = source.strip()
    if value in DASHES or value in ("", "."):
        return None
    mapped = value
    for old, new in options.items():
        mapped = mapped.replace(old, new)
    if mapped != value and _valid_numeric(mapped, role):
        return mapped
    return None


def _row_constraints(row, field, context):
    key = "|".join(string_value(row.get(name, "")) for name in ("_page", "_table", "_row"))
    mapping = context.get("row_allowed_values") or context.get("site_by_row") or {}
    if isinstance(mapping, dict):
        value = mapping.get(key)
        if isinstance(value, dict) and field in value:
            return {string_value(item).upper() for item in value[field]}
    for constraint in context.get("row_constraints", []):
        match = constraint.get("match", {})
        if all(string_value(row.get(name, "")) == string_value(value) for name, value in match.items()):
            allowed = constraint.get("allowed", {}).get(field)
            if allowed is not None:
                return {string_value(item).upper() for item in allowed}
    return None


def _allowed(context, field):
    for key in ("field_vocab", "codebook", "allowed_values"):
        values = (context.get(key) or {}).get(field)
        if values is not None:
            if isinstance(values, dict):
                values = values.keys()
            return {string_value(value).upper() for value in values}
    return set()


def _add_trace(trace, row, column, raw, before, after, action, rule, evidence, **extra):
    if before == after and action not in ("abstain", "review"):
        return
    trace.append({
        "stage": "W8H",
        "id": {"page": string_value(row.get("_page")), "table": string_value(row.get("_table")),
               "row": string_value(row.get("_row")), "column": column},
        "field": extra.pop("field", column),
        "raw": raw,
        "before": before,
        "after": after,
        "action": action,
        "rule": rule,
        "evidence": list(evidence),
        **extra,
    })


def _add_review_trace(trace, record_id, field, raw, before, rule, evidence, **extra):
    usable = bool(raw.strip() and raw.strip() not in DASHES and raw.strip() != ".")
    trace.append({"stage": "W8H", "id": record_id, "field": field, "raw": raw,
                  "before": before, "after": "", "action": "review" if usable else "abstain",
                  "rule": rule, "evidence": list(evidence), "review": usable, **extra})


def _restore_review_values(out, frame, cells, marks, trace):
    pending = {}
    for event in trace:
        record_id = event.get("id") or {}
        key = tuple(string_value(record_id.get(name)) for name in ("page", "table", "row", "column"))
        if event.get("action") == "review" and event.get("review"):
            pending.setdefault(key, []).append(event)
        elif (event.get("action") == "correct" and string_value(event.get("after")).strip()
              or event.get("action") == "abstain" and event.get("before") and event.get("after") == ""):
            pending.pop(key, None)
    indexes = {(string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row"))): index
               for index, row in frame.iterrows()}
    mark_by_key = {(string_value(item.get("id", {}).get("page")),
                    string_value(item.get("id", {}).get("table")),
                    string_value(item.get("id", {}).get("row")),
                    string_value(item.get("id", {}).get("column"))): item for item in marks}
    for key, events in pending.items():
        index = indexes.get(key[:3])
        column = key[3]
        cell_info = cells.get(key) or {}
        cell = cell_info.get("cell", {})
        mark = mark_by_key.get(key, {})
        raw = events[-1]["raw"]
        state = (_loads_json(frame.at[index, "_states"]).get(column, "")
                 if index is not None and "_states" in frame else "")
        linked = (index is not None and "_filled_from" in out
                  and (column in _loads_json(out.at[index, "_filled_from"])
                       or column in _loads_json(frame.at[index, "_filled_from"])))
        blocked = (index is None or linked or cell_info.get("empty") or cell.get("frame_only_blank")
                   or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")
                   or state in {"blank", "rejected", "explicit_null_mark", "arrow", "arrow_null_mark", "rejected_arrow"}
                   or mark.get("mark_class") in {"blank", "dash", "arrow", "arrow_overwrite"})
        if not blocked and not string_value(out.at[index, column]).strip():
            out.at[index, column] = raw
            for event in events:
                event["after"] = raw
        else:
            for event in events:
                event.update(action="abstain", review=False)
    for event in trace:
        if event.get("action") == "review" and event.get("review") and event["after"] == "":
            event.update(action="abstain", review=False)


def _date_with_index(raw, row, column, context):
    if strict_date(raw):
        return None
    layout = (context.get("date_index_layout") or {}).get(column)
    if not layout or not layout.get("verified"):
        return None
    match = re.fullmatch(r"(\d+)\s+(\d{1,2}/\d{1,2}/\d{2,4})", raw.strip())
    if match and match[1] == string_value(row.get("_row")) and strict_date(match[2]):
        return match[2]
    row_number = string_value(row.get("_row"))
    if row_number and raw.strip().startswith(row_number) and len(raw.strip()) > len(row_number):
        remainder = raw.strip()[len(row_number):]
        if strict_date(remainder):
            return remainder
    return None


def _verified_index_layout(frame, cells, field_report, row, column, survey):
    key = (string_value(row.get("_page")), string_value(row.get("_table")),
           string_value(row.get("_row")), column)
    date_cell = (cells.get(key) or {}).get("cell", {})
    date_col = date_cell.get("col")
    if date_col is None or date_col <= 0 or not _geometry_valid(date_cell):
        return None
    index_column = next((name for name, info in field_report.items()
                         if name != column and name in frame.columns
                         and _field(name, info, survey) in {"COL_0", "ROW_INDEX"}), None)
    if index_column is None:
        index_column = next((name for name, info in field_report.items()
                             if name != column and normalize_label(name) == "COL_0"), None)
    if index_column is None:
        return None
    support = []
    for _, candidate_row in frame.iterrows():
        if string_value(candidate_row.get("_page")) != key[0] or string_value(candidate_row.get("_table")) != key[1]:
            continue
        row_id = string_value(candidate_row.get("_row"))
        candidate_key = (key[0], key[1], row_id, index_column)
        index_cell = (cells.get(candidate_key) or {}).get("cell", {})
        if index_cell.get("col") != date_col - 1 or not _geometry_valid(index_cell):
            continue
        printed = string_value(index_cell.get("text_page")).strip()
        if row_id.isdigit() and printed == row_id:
            support.append(row_id)
    if len(support) < 3:
        return None
    index_key = (key[0], key[1], key[2], index_column)
    printed_index = string_value((cells.get(index_key) or {}).get("cell", {}).get("text_page")).strip()
    if not printed_index.isdigit() or printed_index != key[2]:
        return None
    return {"verified": True, "index_column": index_column, "supporting_index_rows": len(support),
            "printed_index": printed_index}


def _date_suffix_after_row_index(raw, row_id):
    text = string_value(raw).strip()
    if strict_date(text) or not string_value(row_id).isdigit():
        return None
    spaced = re.fullmatch(r"(\d+)\s+(\d{1,2}/\d{1,2}/\d{2,4})", text)
    if spaced and spaced[1] == string_value(row_id) and strict_date(spaced[2]):
        return spaced[2]
    if text.startswith(string_value(row_id)):
        suffix = text[len(string_value(row_id)):]
        if strict_date(suffix):
            return suffix
    return None


def _verified_inline_date_index_layout(frame, cells, field_report, row, column):
    key = (string_value(row.get("_page")), string_value(row.get("_table")),
           string_value(row.get("_row")), column)
    date_cell = (cells.get(key) or {}).get("cell", {})
    if date_cell.get("col") != 0 or not _geometry_valid(date_cell):
        return None
    support = []
    for _, candidate in frame.iterrows():
        if string_value(candidate.get("_page")) != key[0] or string_value(candidate.get("_table")) != key[1]:
            continue
        row_id = string_value(candidate.get("_row"))
        candidate_key = (key[0], key[1], row_id, column)
        candidate_cell = (cells.get(candidate_key) or {}).get("cell", {})
        if candidate_cell.get("col") == 0 and _geometry_valid(candidate_cell) and _date_suffix_after_row_index(candidate.get(column), row_id):
            support.append(row_id)
    if len(set(support)) < 2:
        return None
    return {"verified": True, "index_column": "DATE_cell_leading_row_number",
            "supporting_index_rows": len(set(support)), "printed_index": key[2]}


def _box_bbox(item):
    try:
        values = tuple(float(value) for value in item.get("bbox", []))
    except (TypeError, ValueError):
        return None
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        return None
    x1, y1, x2, y2 = values
    return values if x2 > x1 and y2 > y1 else None


def _row_index_box(boxes, row_id, cell):
    bbox = _box_bbox(boxes)
    cell_bbox = cell.get("bbox") if isinstance(cell, dict) else None
    if bbox is None or not isinstance(cell_bbox, (list, tuple)) or len(cell_bbox) != 4:
        return False
    try:
        x1, y1, x2, y2 = (float(value) for value in cell_bbox)
        confidence = float(boxes.get("conf", 0))
    except (TypeError, ValueError):
        return False
    bx1, by1, bx2, by2 = bbox
    center_y = (by1 + by2) / 2
    cell_center_y = (y1 + y2) / 2
    return (string_value(boxes.get("text", "")).strip() == row_id and row_id.isdigit()
            and confidence >= .95 and bx1 <= 25 and bx2 <= 60
            and abs(center_y - cell_center_y) <= max(7, (y2 - y1) * .18)
            and by1 >= y1 - 5 and by2 <= y2 + 5)


def _verified_printed_index_layout(frame, cells, row, column):
    page, table = string_value(row.get("_page")), string_value(row.get("_table"))
    target_key = (page, table, string_value(row.get("_row")), column)
    target_info = cells.get(target_key) or {}
    target_cell = target_info.get("cell", {})
    if target_cell.get("col") != 0 or not _geometry_valid(target_cell):
        return None
    boxes = target_info.get("page_ocr_boxes", [])
    try:
        x1, y1, x2, y2 = (float(value) for value in target_cell.get("bbox"))
    except (TypeError, ValueError):
        return None
    cell_height = y2 - y1
    points = []
    for item in boxes:
        bbox = _box_bbox(item)
        text = string_value(item.get("text", "")).strip()
        if bbox is None or not text.isdigit() or int(text) < 2:
            continue
        bx1, by1, bx2, by2 = bbox
        try:
            confidence = float(item.get("conf", 0))
        except (TypeError, ValueError):
            continue
        if (confidence < .95 or bx1 > 25 or bx2 > 60 or by2 - by1 > cell_height * .85):
            continue
        points.append({"row": int(text), "text": text, "confidence": confidence,
                       "bbox": bbox, "center_y": (by1 + by2) / 2})
    distinct = {}
    for point in points:
        distinct.setdefault(point["row"], point)
    points = list(distinct.values())
    if len(points) < 3:
        return None
    mean_x = sum(point["row"] for point in points) / len(points)
    mean_y = sum(point["center_y"] for point in points) / len(points)
    variance = sum((point["row"] - mean_x) ** 2 for point in points)
    if variance <= 0:
        return None
    slope = sum((point["row"] - mean_x) * (point["center_y"] - mean_y) for point in points) / variance
    intercept = mean_y - slope * mean_x
    residuals = [abs(point["center_y"] - (intercept + slope * point["row"])) for point in points]
    target_row = string_value(row.get("_row"))
    if (not target_row.isdigit() or not cell_height * .7 <= slope <= cell_height * 1.3
            or max(residuals, default=float("inf")) > max(8.0, cell_height * .16)
            or abs((intercept + slope * int(target_row)) - (y1 + y2) / 2) > max(12.0, cell_height * .22)):
        return None
    return {"verified": True, "index_column": "DATE_cell_leading_row_number",
            "supporting_index_rows": len(points), "supporting_boxes": points,
            "row_center_slope": slope, "row_center_intercept": intercept,
            "maximum_row_center_residual": max(residuals, default=0.0),
            "target_row_center_error": abs((intercept + slope * int(target_row)) - (y1 + y2) / 2)}


def _direct_stock_date_box(raw, cell_info, cell):
    text = string_value(raw).strip()
    if not text or string_value(cell.get("text_page")).strip() != text:
        return None
    if not _geometry_valid(cell):
        return None
    try:
        x1, y1, x2, y2 = (float(value) for value in cell.get("bbox"))
    except (TypeError, ValueError):
        return None
    nearby = []
    for item in cell_info.get("page_ocr_boxes", []):
        if string_value(item.get("text", "")).strip() != text:
            bbox = _box_bbox(item)
            if bbox is None:
                continue
            bx1, by1, bx2, by2 = bbox
            overlap = max(0.0, min(y2, by2) - max(y1, by1)) / max(y2 - y1, 1.0)
            try:
                confidence = float(item.get("conf", 0) or 0)
            except (TypeError, ValueError):
                continue
            token = string_value(item.get("text", "")).strip()
            if (token and confidence >= .5 and bx1 >= x1 - 20 and bx1 < x2
                    and by1 >= y1 - 5 and by2 <= y2 + 5 and overlap >= .6):
                nearby.append({"text": token, "confidence": confidence, "bbox": bbox})
            continue
        bbox = _box_bbox(item)
        if bbox is None:
            continue
        bx1, by1, bx2, by2 = bbox
        overlap = max(0.0, min(y2, by2) - max(y1, by1)) / max(y2 - y1, 1.0)
        try:
            confidence = float(item.get("conf", 0) or 0)
        except (TypeError, ValueError):
            continue
        if (confidence >= .5 and bx1 >= x1 - 20 and bx1 < x2
                and by1 >= y1 - 5 and by2 <= y2 + 5 and overlap >= .6):
            return {"text": text, "confidence": confidence, "bbox": bbox,
                    "component_boxes": [{"text": text, "confidence": confidence, "bbox": bbox}]}
    nearby.sort(key=lambda item: (item["bbox"][0], item["bbox"][1]))
    for start in range(len(nearby)):
        for end in range(start + 2, min(len(nearby), start + 4) + 1):
            sequence = nearby[start:end]
            joined = " ".join(item["text"] for item in sequence)
            compact = "".join(item["text"] for item in sequence)
            if text not in (joined, compact):
                continue
            union = (min(item["bbox"][0] for item in sequence),
                     min(item["bbox"][1] for item in sequence),
                     max(item["bbox"][2] for item in sequence),
                     max(item["bbox"][3] for item in sequence))
            return {"text": text, "confidence": min(item["confidence"] for item in sequence),
                    "bbox": union, "component_boxes": sequence}
    return None


def _compact_strict_dates(text):
    results = set()
    if not text.isdigit():
        return results
    for month_length in (1, 2):
        for day_length in (1, 2):
            year_length = len(text) - month_length - day_length
            if year_length not in (2, 4):
                continue
            month = text[:month_length]
            day = text[month_length:month_length + day_length]
            year = text[month_length + day_length:]
            candidate = f"{month}/{day}/{year}"
            parsed = strict_date(candidate)
            if parsed:
                results.add(f"{parsed.month}/{parsed.day}/{year}")
    return results


def _one_glyph_slash_dates(text):
    results = set()
    positions = [index for index, char in enumerate(text) if char == "1"]
    for first_index, first in enumerate(positions):
        for second in positions[first_index + 1:]:
            candidate = text[:first] + "/" + text[first + 1:second] + "/" + text[second + 1:]
            parsed = strict_date(candidate)
            if parsed:
                results.add(f"{parsed.month}/{parsed.day}/{candidate.rsplit('/', 1)[1]}")
    return results


def _printed_prefix_date_candidate(raw, row, column, frame, cells, cell_info, cell):
    text = string_value(raw).strip()
    if strict_date(text) or not text or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow"):
        return None
    layout = _verified_printed_index_layout(frame, cells, row, column)
    if not layout:
        return None
    stock_box = _direct_stock_date_box(text, cell_info, cell)
    if not stock_box:
        return None
    row_id = string_value(row.get("_row"))
    if not row_id.isdigit() or not text.startswith(row_id):
        return None
    suffix = text[len(row_id):]
    if suffix.startswith(" "):
        suffix = suffix.lstrip()
    if not suffix or suffix == text:
        return None
    candidates = set()
    method = "strict_date_after_exact_printed_row_prefix"
    if strict_date(suffix):
        parsed = strict_date(suffix)
        candidates.add(f"{parsed.month}/{parsed.day}/{suffix.rsplit('/', 1)[1]}")
    elif "/" not in suffix and "-" not in suffix and "." not in suffix and len([char for char in suffix if char == "1"]) >= 2:
        method = "two_ocr_1_glyphs_as_date_separators"
        candidates.update(_one_glyph_slash_dates(suffix))
    elif suffix.isdigit():
        method = "unique_compact_month_day_two_digit_year"
        candidates.update(_compact_strict_dates(suffix))
    if len(candidates) != 1:
        return {"candidate": None, "layout": layout, "stock_box": stock_box,
                "prefix": row_id, "suffix": suffix, "candidates": sorted(candidates), "method": method}
    return {"candidate": next(iter(candidates)), "layout": layout, "stock_box": stock_box,
            "prefix": row_id, "suffix": suffix, "candidates": sorted(candidates), "method": method}


def _date_prefix_geometry(row, cell_info, cell, prefix):
    row_id = string_value(row.get("_row"))
    grid = cell_info.get("grid")
    if (not isinstance(grid, dict) or not row_id.isdigit() or prefix != row_id
            or cell.get("col") != 0 or not _geometry_valid(cell)):
        return None, {"reason": "date_prefix_cell_or_grid_not_verified"}
    try:
        physical_row = int(cell.get("row"))
        row_y1, row_y2 = map(float, grid["row_bounds"][physical_row])
        table_x1 = float(grid["col_bounds"][0][0])
        table_x2 = float(grid["col_bounds"][-1][1])
        cell_bbox = tuple(float(value) for value in cell["bbox"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None, {"reason": "date_prefix_grid_geometry_missing"}
    row_bbox = (table_x1, row_y1, table_x2, row_y2)
    matching = {}
    for item in cell_info.get("page_ocr_boxes", []):
        if string_value(item.get("text", "")).strip() != row_id or not _row_index_box(item, row_id, cell):
            continue
        bbox = _box_bbox(item)
        if bbox is None:
            continue
        matching[bbox] = {"bbox": bbox, "confidence": float(item.get("conf", 0) or 0)}
    if len(matching) != 1:
        return None, {"reason": "printed_date_prefix_box_not_unique", "matching_prefix_boxes": list(matching.values())}
    prefix_box = next(iter(matching.values()))
    handwriting_bbox = (prefix_box["bbox"][2] + 2.0, cell_bbox[1] + 5.0,
                        cell_bbox[2] - 2.0, cell_bbox[3] - 5.0)
    geometry = PrefixGeometry(
        verified=True,
        survey_family="DETRITUS",
        field_id="DATE",
        row_id=row_id,
        printed_prefix=prefix,
        row_bbox=row_bbox,
        cell_bbox=cell_bbox,
        prefix_bbox=prefix_box["bbox"],
        handwriting_bbox=handwriting_bbox,
    )
    return geometry, {"prefix_box": prefix_box, "row_bbox": row_bbox,
                      "cell_bbox": cell_bbox, "handwriting_bbox": handwriting_bbox}


def _date_component_runs(image, bbox, thresholds=(125, 135, 145), min_area=20):
    try:
        x0, y0, x1, y1 = (int(round(value)) for value in bbox)
    except (TypeError, ValueError):
        return []
    if image is None or x1 <= x0 or y1 <= y0:
        return []
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    runs = []
    for threshold in thresholds:
        binary = cv2.threshold(gray, int(threshold), 255, cv2.THRESH_BINARY_INV)[1]
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        components = [
            GlyphComponent(int(x + x0), int(y + y0), int(width), int(height), int(area))
            for x, y, width, height, area in stats[1:count]
            if int(area) >= min_area
        ]
        runs.append(sorted(components, key=lambda item: (item.x, item.y)))
    return runs


def _date_separator_override(raw, candidate_date, current_date, row, cell_info, cell, prefix_date):
    geometry, geometry_evidence = _date_prefix_geometry(row, cell_info, cell, prefix_date.get("prefix", ""))
    geometry_source = "standalone_printed_prefix_box"
    if geometry is None and geometry_evidence.get("reason") == "printed_date_prefix_box_not_unique":
        row_context = row.to_dict() if hasattr(row, "to_dict") else row
        geometry, fused_evidence = verify_fused_printed_prefix(
            raw_text=string_value(raw),
            row=row_context,
            cell_info=cell_info,
            cell=cell,
            index_layout=prefix_date.get("layout"),
            stock_date_box=prefix_date.get("stock_box"),
            survey_family="DETRITUS",
            field_id="DATE",
        )
        geometry_source = "scan_verified_fused_prefix" if geometry is not None else "fused_prefix_abstention"
        geometry_evidence = {"standalone": geometry_evidence, "fused_prefix": fused_evidence}
    candidate_values = list(prefix_date.get("candidates", []))
    strict_candidate = bool(candidate_date and strict_date(candidate_date))
    typed_candidate = DateCandidate(
        value=string_value(candidate_date),
        candidate_count=len(candidate_values),
        complete=strict_candidate,
        strict=strict_candidate,
    )
    if geometry is None:
        return {"candidate": None, **geometry_evidence}, {"geometry": geometry_evidence,
                                                           "geometry_source": geometry_source,
                                                           "typed_candidate": typed_candidate.value,
                                                           "candidate_count": typed_candidate.candidate_count}
    component_runs = _date_component_runs(cell_info.get("table_image"), geometry.handwriting_bbox)
    decision = verify_date_separator_override(
        raw_text=string_value(raw),
        raw_w7_is_strict_date=bool(strict_date(raw)),
        candidate=typed_candidate,
        v4_candidate_date=string_value(current_date),
        prefix_geometry=geometry,
        component_runs=component_runs,
    )
    component_evidence = [[{"x": item.x, "y": item.y, "width": item.width,
                            "height": item.height, "area": item.area} for item in run]
                          for run in component_runs]
    return decision, {"geometry": geometry_evidence, "geometry_source": geometry_source,
                      "typed_candidate": typed_candidate.value,
                      "candidate_count": typed_candidate.candidate_count,
                      "component_thresholds": [125, 135, 145],
                      "component_runs": component_evidence}


def _date_control_is_index_month(value, row_id):
    match = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})", string_value(value).strip())
    return bool(match and match[1] == row_id and strict_date(value))


def _field_code_shaft_runs(arrow_inputs, page, table, cell):
    bbox = cell.get("bbox") if isinstance(cell, dict) else None
    try:
        physical_col = int(cell.get("col"))
        y1, y2 = float(bbox[1]), float(bbox[3])
    except (TypeError, ValueError, IndexError, AttributeError):
        return []
    result = []
    for run in _arrow_runs(arrow_inputs, (page, table)):
        if not isinstance(run, dict):
            continue
        try:
            run_col = int(run.get("col", run.get("physical_col")))
            run_y1, run_y2 = float(run["y1"]), float(run["y2"])
        except (TypeError, ValueError, KeyError):
            continue
        if run_col == physical_col and run_y1 <= y2 and y1 <= run_y2:
            result.append(run)
    return result


def _species_codebook_values(context, column, survey_master):
    allowed = _allowed(context, "SP_CODE")
    profiles = context.get("profiles") or {}
    for name in ("SP_CODE", column):
        profile = profiles.get(name) if isinstance(profiles, dict) else None
        vocab = profile.get("vocab") if isinstance(profile, dict) else None
        if not allowed and isinstance(vocab, dict):
            allowed = {string_value(value).upper() for value in vocab}
            break
    return {value.upper() for value in allowed} & {value.upper() for value in survey_master}


def _apply_field_code_helpers(out, frame, field_report, cells, context, arrow_inputs, marks, trace,
                              suppress_reconciliation=None):
    survey = _survey(context)
    if survey not in {"CRYPTIC_FISH", "DETRITUS"}:
        return
    _, codes_by_survey, _ = master_codes()
    master_key = survey.replace("_", " ").upper()
    survey_master = set(codes_by_survey.get(master_key, set()))
    codebook = _species_codebook_values(context, "SP_CODE", survey_master)
    legend_codes = survey_master if survey == "CRYPTIC_FISH" else codebook
    mark_by_key = {(item.get("frame_index"), item.get("id", {}).get("column")): item for item in marks}
    for index, original_row in frame.iterrows():
        for column, info in field_report.items():
            field = _field(column, info, survey)
            alias = normalize_label(column)
            if survey == "CRYPTIC_FISH":
                helper_kind = ("side" if field == "SIDE_IO" else
                               "section" if field.startswith("SECTION") or alias.startswith("SECTION") else
                               "species" if field in {"SPECIES", "SP_CODE"} or alias in {"SPECIES", "SP_CODE"} else None)
            else:
                helper_kind = "species" if field == "SP_CODE" and alias == "SP_CODE" else None
            if helper_kind is None:
                continue
            key = (string_value(original_row.get("_page")), string_value(original_row.get("_table")),
                   string_value(original_row.get("_row")), column)
            cell_info = cells.get(key) or {}
            cell = cell_info.get("cell", {})
            physical_col = cell.get("col")
            grid = cell_info.get("grid")
            raw = string_value(frame.at[index, column])
            before = string_value(out.at[index, column])
            mark = mark_by_key.get((index, column), {"mark_class": "uncertain"})
            links = _loads_json(out.at[index, "_filled_from"]) if "_filled_from" in out.columns else {}
            direct_overwrite = bool(
                helper_kind == "side" and mark.get("mark_class") == "arrow_overwrite"
                and mark.get("action") in {"keep", "correct"} and raw.strip() in {"0", "1"}
                and raw == before and _nonconflicting_same_cell_reads(cell, raw)
            )
            helper_cell = dict(cell)
            helper_mark = mark
            if direct_overwrite:
                helper_cell.pop("filled_by", None)
                helper_cell["unresolved_arrow"] = False
                helper_mark = {**mark, "mark_class": "written"}
            arrow_linked = bool(
                column in links or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")
                or mark.get("mark_class") in {"arrow", "arrow_overwrite"}
            )
            if direct_overwrite:
                arrow_linked = False
                shaft_runs = []
            else:
                shaft_runs = _field_code_shaft_runs(arrow_inputs, key[0], key[1], cell)
            same_cell_reads = {"page": cell.get("text_page", ""), "crop": cell.get("text_cell", "")}
            read_adapter = None
            if helper_kind in {"section", "species"} and not arrow_linked:
                adapted = _read_pair_adapter(frame.loc[index], column, cell, raw)
                if adapted:
                    same_cell_reads, read_adapter = adapted
            if helper_kind == "side":
                decision = classify_cryptic_side_cell(
                    survey=survey, column_alias=column, field=field, physical_column=physical_col,
                    grid=grid, cell=helper_cell, table_image=cell_info.get("table_image"), raw_text=raw,
                    current_text=before, mark_state=helper_mark, same_cell_reads=same_cell_reads,
                    shaft_runs=shaft_runs, arrow_linked=arrow_linked,
                )
            elif helper_kind == "section":
                decision = classify_section_range_cell(
                    survey=survey, column_alias=column, field=field, physical_column=physical_col,
                    grid=grid, cell=helper_cell, raw_text=raw, current_text=before, mark_state=helper_mark,
                    same_cell_reads=same_cell_reads, shaft_runs=shaft_runs, arrow_linked=arrow_linked,
                    single_read_verified=bool(read_adapter),
                )
            else:
                allowed_legend = legend_codes
                if survey == "DETRITUS":
                    allowed_legend = codebook
                page_legend_evidence = _legend_codes(cell_info, allowed_legend)
                page_legend_codes = list(page_legend_evidence)
                decision = classify_species_code_cell(
                    survey=survey, column_alias=column, field=field, physical_column=physical_col,
                    grid=grid, cell=helper_cell, raw_text=raw, current_text=before, mark_state=helper_mark,
                    same_cell_reads=same_cell_reads, page_legend_codes=page_legend_codes,
                    codebook_codes=codebook, shaft_runs=shaft_runs, arrow_linked=arrow_linked,
                    single_read_verified=bool(read_adapter),
                )
                proposed_code = string_value(decision.get("corrected", before)).strip().upper()
                if proposed_code in page_legend_evidence:
                    evidence = dict(decision.get("evidence", {}))
                    evidence["page_legend_evidence"] = {proposed_code: page_legend_evidence[proposed_code]}
                    decision["evidence"] = evidence
            if read_adapter:
                evidence = dict(decision.get("evidence", {}))
                evidence["page_read"] = read_adapter["actual"].get("page", "")
                evidence["crop_read"] = read_adapter["actual"].get("crop", "")
                evidence["same_cell_read_adapter"] = read_adapter
                decision["evidence"] = evidence
            action = decision.get("action", "keep")
            proposed = string_value(decision.get("corrected", before))
            accepted = action == "correct" and proposed != before
            legal = True
            if accepted and helper_kind == "side":
                legal = proposed in {"I", "O"}
            elif accepted and helper_kind == "section":
                legal = proposed in {"0-20", "20-40"}
            elif accepted:
                legal = proposed.casefold() in {value.casefold() for value in survey_master}
                if survey == "DETRITUS":
                    legal = legal and proposed.upper() in codebook
            if accepted and legal:
                out.at[index, column] = proposed
                if direct_overwrite:
                    _write_filled_from(out, index, column)
                    if suppress_reconciliation is not None:
                        suppress_reconciliation.add(key)
            elif accepted and not legal:
                action = "abstain"
            elif action not in {"abstain", "correct"}:
                continue
            trace.append({
                "stage": "W8H",
                "id": {"page": key[0], "table": key[1], "row": key[2],
                       "column": column, "physical_col": physical_col},
                "field": field,
                "raw": raw,
                "before": before,
                "after": proposed if accepted and legal else before,
                "proposed": proposed,
                "action": "correct" if accepted and legal else action,
                "rule": "survey_field_code_" + string_value(decision.get("rule", "decision"))
                        if legal else "survey_field_code_core_grammar_rejection",
                "helper_action": decision.get("action"),
                "evidence": decision.get("evidence", {}),
                "arrow_linked": arrow_linked,
                "shaft_run_count": len(shaft_runs),
                "read_adapter": read_adapter,
                "direct_arrow_overwrite_support": direct_overwrite,
            })


def _weight_scalar(value):
    value = string_value(value).strip()
    return bool(_valid_numeric(value, "decimal", allow_decimal_comma=True)
                or re.fullmatch(r"[,.]\d{2}", value))


def _leading_weight_separator_evidence(image, cell):
    if not isinstance(image, np.ndarray) or image.size == 0 or not _geometry_valid(cell):
        return None
    try:
        x1, y1, x2, y2 = (int(round(float(value))) for value in cell.get("bbox"))
    except (TypeError, ValueError):
        return None
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        return None
    height, width = gray.shape[:2]
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
        return None
    margin = 3
    crop = gray[y1 + margin:y2 - margin, x1 + margin:x2 - margin]
    if crop.size == 0 or crop.shape[0] < 24 or crop.shape[1] < 50:
        return None
    checks = []
    for threshold in (150, 175):
        binary = (crop < threshold).astype("uint8")
        count, _, stats, centers = cv2.connectedComponentsWithStats(binary, 8)
        tall = []
        small = []
        for component in range(1, count):
            x, y, component_width, component_height, area = (int(value) for value in stats[component])
            cx, cy = (float(value) for value in centers[component])
            if component_height >= max(12, crop.shape[0] * 0.42) and area >= 20:
                tall.append({"bbox": [x, y, x + component_width, y + component_height],
                             "center": [round(cx, 2), round(cy, 2)], "area": area})
            elif (2 <= component_width <= 12 and 2 <= component_height <= 15
                  and 3 <= area <= 90):
                small.append({"bbox": [x, y, x + component_width, y + component_height],
                              "center": [round(cx, 2), round(cy, 2)], "area": area})
        first_digit_x = min((item["bbox"][0] for item in tall), default=None)
        candidates = [item for item in small
                      if first_digit_x is not None
                      and item["bbox"][2] <= first_digit_x - 2
                      and item["center"][1] >= crop.shape[0] * 0.65
                      and item["bbox"][3] >= crop.shape[0] * 0.72]
        checks.append({"threshold": threshold, "crop_shape": list(crop.shape),
                       "tall_glyphs": tall, "separator_candidates": candidates,
                       "accepted": len(tall) >= 2 and bool(candidates)})
    if not all(item["accepted"] for item in checks):
        return None
    return {"crop_bbox": [x1 + margin, y1 + margin, x2 - margin, y2 - margin],
            "threshold_checks": checks}


def _apply_detritus_weight_rules(out, frame, field_report, cells, context, marks, trace):
    if _survey(context) != "DETRITUS":
        return set()
    mark_by_key = {(item.get("frame_index"), item.get("id", {}).get("column")): item for item in marks}
    supported = set()
    for index, original_row in frame.iterrows():
        for column, info in field_report.items():
            field = _field(column, info, "DETRITUS")
            role = _physical_role(column, field, context) or info.get("type") or "text"
            if field != "WET_WT" or role != "decimal":
                continue
            key = (string_value(original_row.get("_page")), string_value(original_row.get("_table")),
                   string_value(original_row.get("_row")), column)
            cell_info = cells.get(key) or {}
            cell = cell_info.get("cell", {})
            grid = cell_info.get("grid")
            physical_col = cell.get("col")
            if (_grid_header(grid, physical_col) != "WET_WT"
                    or not _typed_role_verified(column, field, role, info, cell, context)
                    or not _geometry_valid(cell) or cell_info.get("empty")
                    or cell.get("frame_only_blank") or cell.get("split") or cell.get("split_fields")
                    or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")):
                continue
            mark = mark_by_key.get((index, column), {})
            links = _loads_json(out.at[index, "_filled_from"]) if "_filled_from" in out.columns else {}
            if column in links:
                continue
            try:
                ink = float(cell.get("ink", 0) or 0)
            except (TypeError, ValueError):
                ink = 0.0
            if ink <= 0:
                continue
            raw = string_value(original_row.get(column))
            before = string_value(out.at[index, column])
            direct_reads = [string_value(cell.get(name)).strip()
                            for name in ("text_before_arrow", "text_page", "text_cell")
                            if string_value(cell.get(name)).strip()]
            if not raw or raw.strip() != raw or not direct_reads:
                continue
            sources = _sources(original_row, cell, column)
            nonempty_sources = [string_value(source.get("value")).strip() for source in sources
                               if string_value(source.get("value")).strip()]
            if not nonempty_sources or not any(value == raw for value in direct_reads):
                continue
            orphan_arrow_mark = bool(
                mark.get("mark_class") == "arrow" and mark.get("action") == "abstain"
                and mark.get("reason") == "visual_down_arrow_detected_without_a_w6_source_link"
                and cell_info.get("source_arrow_overlap") is False
                and cell.get("filled_by") != "arrow" and not cell.get("unresolved_arrow")
                and any(char in raw for char in "Ss") and re.search(r"[.,]", raw)
                and all(value == raw for value in nonempty_sources)
            )
            written_mark = (mark.get("mark_class") == "written"
                            and mark.get("action") in {"keep", "correct"})
            if not written_mark and not orphan_arrow_mark:
                continue
            if re.fullmatch(r"\d+,\d{2}", raw):
                direct_reads_agree = bool(direct_reads) and all(value == raw for value in direct_reads)
                saved_sources_agree = bool(nonempty_sources) and all(value == raw for value in nonempty_sources)
                normalized = raw.replace(",", ".")
                if (written_mark and direct_reads_agree and saved_sources_agree
                        and before in {raw, normalized, ""}):
                    out.at[index, column] = raw
                    supported.add(key)
                    trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1], "row": key[2],
                                  "column": column, "physical_col": physical_col},
                                  "field": field, "raw": raw, "before": before, "after": raw,
                                  "action": "keep" if before == raw else "correct",
                                  "rule": "detritus_wet_weight_verified_decimal_comma_preserved",
                                  "evidence": {"physical_header": _grid_header(grid, physical_col),
                                               "physical_role": role, "grid_reads": direct_reads,
                                               "same_cell_sources": nonempty_sources,
                                               "mark_class": mark.get("mark_class"),
                                               "ink_fraction": ink,
                                               "punctuation_preserved": True}})
                    continue
            candidate = raw.translate(str.maketrans({"S": "5", "s": "5"}))
            if candidate != raw:
                if not _weight_scalar(candidate):
                    continue
                mapped_sources = [value.translate(str.maketrans({"S": "5", "s": "5"}))
                                  for value in nonempty_sources]
                if any(value != candidate or not _weight_scalar(value) for value in mapped_sources):
                    continue
                if _valid_numeric(before, "decimal", allow_decimal_comma=True) and before != raw:
                    continue
                if before not in {raw, ""}:
                    continue
                out.at[index, column] = candidate
                supported.add(key)
                trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1], "row": key[2],
                              "column": column, "physical_col": physical_col},
                              "field": field, "raw": raw, "before": before, "after": candidate,
                              "action": "correct",
                              "rule": "detritus_wet_weight_same_cell_S_s_to_5_orphan_arrow_read"
                              if orphan_arrow_mark else "detritus_wet_weight_same_cell_S_s_to_5",
                              "evidence": {"physical_header": _grid_header(grid, physical_col),
                                           "physical_role": role, "grid_reads": direct_reads,
                                           "same_cell_sources": nonempty_sources,
                                           "mark_class": mark.get("mark_class"), "ink_fraction": ink,
                                           "mark_reason": mark.get("reason"),
                                           "orphan_arrow_classification_rejected": orphan_arrow_mark,
                                           "source_arrow_overlap": cell_info.get("source_arrow_overlap"),
                                           "punctuation_preserved": re.sub(r"[Ss]", "", raw)
                                           == re.sub(r"5", "", candidate)}})
                continue
            if re.fullmatch(r"[,.]\d{2}", raw) and before in {raw, ""}:
                direct_reads_agree = bool(direct_reads) and all(value == raw for value in direct_reads)
                if (not direct_reads_agree or any(value != raw for value in nonempty_sources)):
                    continue
                separator = _leading_weight_separator_evidence(cell_info.get("table_image"), cell)
                if not separator:
                    continue
                out.at[index, column] = raw
                supported.add(key)
                trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1], "row": key[2],
                              "column": column, "physical_col": physical_col},
                              "field": field, "raw": raw, "before": before, "after": raw,
                              "action": "keep" if before == raw else "correct",
                              "rule": "detritus_wet_weight_visible_leading_comma_preserved",
                              "evidence": {"physical_header": _grid_header(grid, physical_col),
                                           "physical_role": role, "grid_reads": direct_reads,
                                           "same_cell_sources": nonempty_sources,
                                           "mark_class": mark.get("mark_class"), "ink_fraction": ink,
                              "mark_reason": mark.get("reason"),
                                           "separator_shape": separator}})
    return supported


def _exact_no_detritus_note(row, field_report, cells, survey):
    notes_column = next((name for name, info in field_report.items()
                         if _field(name, info, survey) == "NOTES"), None)
    if not notes_column:
        return None
    note = string_value(row.get(notes_column)).strip()
    if re.sub(r"\s+", " ", note.upper()) != "NO DETRITUS":
        return None
    key = (string_value(row.get("_page")), string_value(row.get("_table")),
           string_value(row.get("_row")), notes_column)
    cell = (cells.get(key) or {}).get("cell", {})
    direct = {string_value(cell.get(name)).strip() for name in ("text_page", "text_cell")
              if string_value(cell.get(name)).strip()}
    if not _geometry_valid(cell) or not any(re.sub(r"\s+", " ", value.upper()) == "NO DETRITUS" for value in direct):
        return None
    return {"column": notes_column, "value": note, "direct_values": sorted(direct),
            "physical_col": cell.get("col")}


def _detritus_nd_zero_probe(original_row, candidate_row, index, column, field_report, cells,
                            context, arrow_inputs):
    survey = _survey(context)
    if survey != "DETRITUS" or _field(column, field_report.get(column, {}), survey) != "WET_WT":
        return None
    code_column = next((name for name, info in field_report.items()
                        if _field(name, info, survey) == "SP_CODE"), None)
    if not code_column or string_value(candidate_row.get(code_column)).strip().upper() != "ND":
        return None
    code_key = (string_value(original_row.get("_page")), string_value(original_row.get("_table")),
                string_value(original_row.get("_row")), code_column)
    code_cell = (cells.get(code_key) or {}).get("cell", {})
    code_direct = {string_value(code_cell.get(name)).strip().upper() for name in ("text_page", "text_cell")
                   if string_value(code_cell.get(name)).strip()}
    if not _geometry_valid(code_cell) or not code_direct:
        return None
    note_evidence = _exact_no_detritus_note(original_row, field_report, cells, survey)
    if not note_evidence:
        return None
    key = (string_value(original_row.get("_page")), string_value(original_row.get("_table")),
           string_value(original_row.get("_row")), column)
    cell_info = cells.get(key) or {}
    cell = dict(cell_info.get("cell", {}))
    if (not _geometry_valid(cell) or cell_info.get("empty") or cell.get("frame_only_blank") is True
            or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")):
        return None
    links = _loads_json(original_row.get("_filled_from", ""))
    if column in links:
        return None
    if not _typed_role_verified(column, "WET_WT", "decimal", field_report.get(column, {}), cell, context):
        return None
    original_raw = _loads_json(original_row.get("_raw", "")).get(column)
    original_state = _loads_json(original_row.get("_states", "")).get(column)
    direct_value = string_value(cell.get("text_page")).strip() or string_value(cell.get("text_cell")).strip()
    rejected_zero_with_ink = (string_value(original_raw).strip() == "0" and original_state == "rejected"
                              and direct_value == "0")
    table_key = (key[0], key[1])
    arrow_runs = _arrow_runs(arrow_inputs, table_key)
    cell.update(page=key[0], table=key[1], row=key[2], column=column)
    from .marks import evaluate_mark
    probe = evaluate_mark(raw="", field="WET_WT", role="decimal", cell=cell,
                          table_image=cell_info.get("table_image"), arrow_traces=arrow_runs,
                          context={**context, "survey_family": survey,
                                   "source_key": f"{key[0]}/{key[1]}/col{cell.get('col')}",
                                   "column_cells": []})
    visual_zero = (probe.get("action") == "correct" and probe.get("corrected") == "0"
                   and probe.get("reason") == "visible_zero_loop_with_center_slash")
    rejected_zero_visible_ink = (rejected_zero_with_ink and probe.get("mark_class") == "uncertain"
                                 and probe.get("reason") == "blank_reading_has_visible_ink")
    if not visual_zero and not rejected_zero_visible_ink:
        return None
    return {"value": "0", "reason": "detritus_nd_visible_slashed_zero" if visual_zero
            else "detritus_nd_rejected_same_cell_zero_with_ink",
            "evidence_ids": list(probe.get("evidence_ids", [])),
            "probe": probe, "species_code": string_value(candidate_row.get(code_column)),
            "species_code_direct": sorted(code_direct), "note": note_evidence,
            "original_weight_raw": string_value(original_raw), "original_weight_state": original_state,
            "weight_direct": direct_value, "physical_col": cell.get("col")}


def _identifier_profile(field, context, catalog_rules):
    explicit = (context.get("identifier_patterns") or {}).get(field)
    if explicit:
        return explicit
    profile = catalog_rules.get("PLANT", {})
    if field in ("PLANT", "PLANT_TAG", "OLD_TAG", "NEW_TAG") and profile.get("identifier_prefixes"):
        return {"prefixes": profile.get("identifier_prefixes", []), "suffix_lengths": profile.get("identifier_digits", [])}
    if _survey(context) == "FROND_LOSS" and field in ("PLANT", "PLANT_TAG"):
        return {"prefixes": ["MK"], "suffix_lengths": [3]}
    return None


def _identifier_suffix(value, profile):
    if not profile:
        return None
    prefixes = [string_value(item).upper() for item in profile.get("prefixes", [])]
    lengths = {int(item) for item in profile.get("suffix_lengths", [])}
    candidates = set()
    for prefix in prefixes:
        match = re.fullmatch(re.escape(prefix) + r"(\s*)([0-9A-Za-z]+)", value, re.I)
        if not match or len(match[2]) not in lengths:
            continue
        suffix = match[2].upper().replace("S", "5")
        if suffix != match[2].upper() and suffix.isdigit():
            candidates.add(prefix + match[1] + suffix)
    return next(iter(candidates)) if len(candidates) == 1 else None


def _location_correction(value, field, context):
    layout = (context.get("layout_rules") or {}).get(field, {})
    if not layout and _survey(context) == "FROND_LOSS" and field == "LOCATION":
        layout = {"verified": True, "slots": ["compass", "measurement", "side"], "side_vocab": ["N", "S"]}
    if not layout.get("verified") or layout.get("slots") != ["compass", "measurement", "side"]:
        return None
    tokens = value.split()
    if len(tokens) != 3 or tokens[0].upper() not in {"N", "S", "E", "W"}:
        return None
    measurement, side = tokens[1], tokens[2].upper()
    if measurement.upper() == "S":
        measurement = "5"
    elif not re.fullmatch(r"\d+(?:\.\d+)?", measurement):
        return None
    if side == "5" and set(layout.get("side_vocab", [])) == {"N", "S"}:
        side = "S"
    if side not in {string_value(item).upper() for item in layout.get("side_vocab", [])}:
        return None
    return f"{tokens[0].upper()} {measurement} {side}"


def _make_column_context(frame, cells, row_index, column, physical_cell):
    key = (string_value(frame.at[row_index, "_page"]), string_value(frame.at[row_index, "_table"]),
           string_value(frame.at[row_index, "_row"]), column)
    selected = []
    current_col = physical_cell.get("cell", {}).get("col")
    if current_col is None:
        return key, selected
    for index, row in frame.iterrows():
        if string_value(row.get("_page")) != key[0] or string_value(row.get("_table")) != key[1]:
            continue
        candidate_key = (key[0], key[1], string_value(row.get("_row")), column)
        candidate_info = cells.get(candidate_key)
        candidate_cell = (candidate_info or {}).get("cell", {})
        if current_col is not None and candidate_cell.get("col") != current_col:
            continue
        sibling_cell = dict(candidate_cell)
        if "text_before_arrow" not in sibling_cell:
            sibling_cell["text_before_arrow"] = string_value(sibling_cell.get("text_page"))
        selected.append({"_page": key[0], "_table": key[1], "_row": string_value(row.get("_row")),
                         "value": string_value(row.get(column)), "selected_value": string_value(row.get(column)),
                         "raw_value": string_value(row.get(column)),
                         "text_before_arrow": string_value(sibling_cell.get("text_before_arrow")),
                         "raw_alternatives": _loads_json(row.get("_alts", "")).get(column, []),
                         "cell": sibling_cell})
    selected.sort(key=lambda item: (0, int(item["_row"])) if item["_row"].isdigit() else (1, item["_row"]))
    return key, selected


def _cryptic_streak_lines(table_info, image, layout):
    if "_w8_cryptic_streak_lines" not in table_info:
        table_info["_w8_cryptic_streak_lines"] = (
            detect_header_spanning_streaks(image, layout, verified_cryptic_layout=True)
            if image is not None and layout else []
        )
    return table_info["_w8_cryptic_streak_lines"]


def _cryptic_row_contexts(frame, field_report, cells):
    result = {}
    streaks = {}
    table_infos = {}
    for cell_key, info in cells.items():
        if len(cell_key) >= 2 and info.get("grid"):
            table_infos.setdefault(cell_key[:2], info)
    for _, row in frame.iterrows():
        page, table, row_id = (string_value(row.get(name)) for name in ("_page", "_table", "_row"))
        key = (page, table, row_id)
        if key in result:
            continue
        if not row_id.isdigit():
            continue
        table_key = (page, table)
        cell_info = table_infos.get(table_key)
        if not cell_info:
            continue
        grid = cell_info.get("grid")
        if not _verified_cryptic_layout(grid):
            continue
        header_row = int(grid.get("header_row", 0))
        expected_grid_row = int(row_id) + header_row
        links = _loads_json(row.get("_filled_from", ""))
        row_cells = []
        observation_evidence = []
        for column, info in field_report.items():
            sibling_info = cells.get((page, table, row_id, column)) or {}
            source_cell = sibling_info.get("cell", {})
            try:
                physical_col = int(source_cell.get("col"))
                physical_row = int(source_cell.get("row"))
            except (TypeError, ValueError):
                continue
            if physical_col <= 0 or physical_row != expected_grid_row:
                continue
            direct_reads = list(dict.fromkeys(
                string_value(source_cell.get(name)).strip()
                for name in ("text_before_arrow", "text_page", "text_cell")
                if string_value(source_cell.get(name)).strip()
            ))
            direct_value = direct_reads[0] if direct_reads else ""
            field = _field(column, info, "CRYPTIC_FISH")
            unresolved_arrow = bool(source_cell.get(
                "unresolved_arrow", sibling_info.get("source_arrow_overlap") and not source_cell.get("filled_by")
            ))
            arrow_linked = bool(column in links or source_cell.get("filled_by") == "arrow"
                                or unresolved_arrow)
            row_cell = dict(source_cell)
            row_cell.setdefault("unresolved_arrow", unresolved_arrow)
            row_cells.append({
                "field": field,
                "column": column,
                "physical_col": physical_col,
                "value": direct_value,
                "direct_reads": direct_reads,
                "text_before_arrow": string_value(source_cell.get("text_before_arrow")),
                "has_arrow_link": arrow_linked,
                "cell": row_cell,
                "frame_only_blank": bool(source_cell.get("frame_only_blank")
                                         or sibling_info.get("empty") and not direct_value),
            })
            normalized_field = normalize_label(field)
            observation_field = (normalized_field in ("SPECIES", "SP_CODE", "COUNT")
                                 or normalized_field.startswith("SIZE"))
            if (not observation_field or not direct_value or arrow_linked
                    or source_cell.get("frame_only_blank") or not _geometry_valid(source_cell)):
                continue
            if direct_value.strip().upper() in {"V", "∨", "√", "✓", "^", "J", "I"}:
                continue
            if direct_value.strip() in ("1", "11"):
                if table_key not in streaks:
                    streaks[table_key] = _cryptic_streak_lines(
                        cell_info, sibling_info.get("table_image"), sibling_info.get("grid_layout")
                    )
                lines = streaks[table_key]
                if lines:
                    layout = sibling_info.get("grid_layout")
                    image = sibling_info.get("table_image")
                    reading = evaluate_streak_cell(
                        image, layout, lines, row=physical_row - header_row,
                        physical_col=physical_col, raw=direct_value,
                        arrow_linked=False, verified_cryptic_layout=True,
                    )
                    if reading.get("action") == "abstain_blank":
                        continue
            observation_evidence.append({
                "field": field,
                "physical_col": physical_col,
                "value": direct_value,
                "cell_bbox": source_cell.get("bbox"),
            })
        row_cells.sort(key=lambda item: item["physical_col"])
        result[key] = {
            "row_cells": row_cells,
            "row_has_independent_observation": bool(observation_evidence),
            "row_observation_evidence": observation_evidence,
        }
    return result


def mark_decisions(frame, field_report, cells, context, arrow_inputs, reuse_decisions=None):
    from .marks import evaluate_mark

    survey = _survey(context)
    trace_context = {**context, "survey_family": survey}
    arrow_payloads = {tuple(key): value for key, value in (arrow_inputs or {}).items() if isinstance(key, tuple)}
    reusable = {(item.get("frame_index"), item.get("id", {}).get("column")): item
                for item in (reuse_decisions or [])}
    cryptic_rows = _cryptic_row_contexts(frame, field_report, cells) if survey == "CRYPTIC_FISH" else {}
    cryptic_table_contexts = {}
    if survey == "CRYPTIC_FISH":
        for cell_key, info in cells.items():
            if len(cell_key) < 2 or cell_key[:2] in cryptic_table_contexts:
                continue
            grid = info.get("grid")
            layout = info.get("grid_layout")
            if not _verified_cryptic_layout(grid) or not layout:
                continue
            cryptic_table_contexts[cell_key[:2]] = {
                "cryptic_streak_lines": _cryptic_streak_lines(info, info.get("table_image"), layout),
                "cryptic_grid_layout": layout,
                "cryptic_layout_verified": True,
            }
    combined_layouts = {}
    decisions = []
    for index, row in frame.iterrows():
        for column, info in field_report.items():
            cached = reusable.get((index, column))
            if cached is not None and string_value(cached.get("raw")) == string_value(frame.at[index, column]):
                decisions.append(dict(cached))
                continue
            key = (string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row")), column)
            cell_info = cells.get(key) or {}
            cell = dict(cell_info.get("cell", {}))
            grid_col = cell.get("col")
            source_key = f"{key[0]}/{key[1]}/col{grid_col}"
            cell.update(page=key[0], table=key[1], row=key[2], column=column)
            cell.setdefault("text_before_arrow", string_value(cell.get("text_page")))
            cell.setdefault("filled_from_row", cell.get("filled_from"))
            cell.setdefault("unresolved_arrow", bool(cell_info.get("source_arrow_overlap") and not cell.get("filled_by")))
            cell.setdefault("frame_only_blank", bool(cell_info.get("empty") and not cell.get("text_page") and not cell.get("text_cell")))
            _, column_cells = _make_column_context(frame, cells, index, column, cell_info)
            if survey == "CRYPTIC_FISH":
                for sibling in column_cells:
                    sibling_context = cryptic_rows.get((sibling["_page"], sibling["_table"], sibling["_row"]))
                    if sibling_context:
                        sibling["row_has_independent_observation"] = sibling_context[
                            "row_has_independent_observation"
                        ]
                        sibling["row_observation_evidence"] = sibling_context["row_observation_evidence"]
            arrow_data = arrow_payloads.get((key[0], key[1]), {})
            runs = arrow_data.get("runs", []) if isinstance(arrow_data, dict) else arrow_data
            field = _field(column, info, survey)
            role = _physical_role(column, field, trace_context) or info.get("type") or "text"
            mark_context = {**trace_context, "source_key": source_key, "column_cells": column_cells}
            if survey == "CRYPTIC_FISH":
                row_context = cryptic_rows.get(key[:3])
                if row_context:
                    mark_context.update(row_context)
                mark_context.update(cryptic_table_contexts.get(key[:2], {}))
            if survey == "FROND_DENSITY":
                table_key = key[:2]
                if table_key not in combined_layouts:
                    grid = cell_info.get("grid")
                    combined_layouts[table_key] = bool(grid and identify_layout(grid, column=0))
                mark_context["combined_transect_side_layout_verified"] = combined_layouts[table_key]
            decision = evaluate_mark(raw=string_value(frame.at[index, column]), field=field, role=role, cell=cell,
                                     table_image=cell_info.get("table_image"), arrow_traces=runs, context=mark_context)
            decisions.append({"frame_index": index,
                              "id": {"page": key[0], "table": key[1], "row": key[2], "column": column,
                                     "physical_col": grid_col},
                              "field": field, **decision})
    return decisions


def _veto_cryptic_head_by_isolated_side_glyph(out, frame, field_report, cells, context,
                                               arrow_inputs, marks, trace):
    if _survey(context) != "CRYPTIC_FISH":
        return
    for decision in marks:
        if decision.get("mark_class") != "arrow" or decision.get("action") != "correct":
            continue
        arrow_path = decision.get("arrow_path")
        target_row = string_value(decision.get("id", {}).get("row"))
        if (not isinstance(arrow_path, list) or len(arrow_path) != 1
                or string_value(arrow_path[0].get("row")) != target_row
                or string_value(arrow_path[0].get("kind")).casefold() != "head"):
            continue
        index = decision.get("frame_index")
        column = string_value(decision.get("id", {}).get("column"))
        if index not in frame.index or column not in field_report:
            continue
        info = field_report.get(column, {})
        if _field(column, info, "CRYPTIC_FISH") != "SIDE_IO":
            continue
        key = (string_value(frame.at[index, "_page"]), string_value(frame.at[index, "_table"]),
               string_value(frame.at[index, "_row"]), column)
        cell_info = cells.get(key) or {}
        cell = cell_info.get("cell", {})
        if not _geometry_valid(cell) or cell_info.get("empty") or cell.get("frame_only_blank") is True:
            continue
        raw = string_value(frame.at[index, column])
        before = string_value(out.at[index, column])
        if (raw.strip() != "0" or before != raw
                or string_value(cell.get("text_page")).strip() != raw.strip()
                or string_value(cell.get("text_cell")).strip() != raw.strip()):
            continue
        links = _loads_json(out.at[index, "_filled_from"]) if "_filled_from" in out.columns else {}
        shaft_runs = _field_code_shaft_runs(arrow_inputs, key[0], key[1], cell)
        if (column in links or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")
                or cell_info.get("source_arrow_overlap") or shaft_runs):
            continue
        source_id = decision.get("source_id") or {}
        if (not isinstance(source_id, dict)
                or string_value(source_id.get("column", "SIDE_IO")) != "SIDE_IO"
                or source_id.get("physical_col") not in (None, cell.get("col"))):
            continue
        same_cell_reads = {"page": cell.get("text_page", ""), "crop": cell.get("text_cell", "")}
        glyph = classify_cryptic_side_cell(
            survey="CRYPTIC_FISH", column_alias=column, field="SIDE_IO",
            physical_column=cell.get("col"), grid=cell_info.get("grid"), cell=dict(cell),
            table_image=cell_info.get("table_image"), raw_text=raw, current_text=before,
            mark_state="written", same_cell_reads=same_cell_reads,
            shaft_runs=(), arrow_linked=False,
        )
        corrected = string_value(glyph.get("corrected", before)).strip().upper()
        if glyph.get("action") != "correct" or corrected != "O":
            near_closed = _near_closed_cryptic_side_oval(cell_info.get("table_image"), cell)
            if not near_closed.get("accepted"):
                continue
            glyph = {
                "raw": raw,
                "corrected": "O",
                "action": "correct",
                "rule": "near_closed_two_flank_cryptic_side_oval",
                "reason": "same_cell_zero_reads_and_near_closed_opposed_oval_flanks",
                "evidence": {"field_code_decision": glyph, **near_closed.get("evidence", {})},
            }
            corrected = "O"
        decision["original_callback_proposal"] = {
            "mark_class": decision.get("mark_class"), "action": decision.get("action"),
            "corrected": decision.get("corrected"), "source_id": decision.get("source_id"),
            "arrow_path": arrow_path, "stop_row": decision.get("stop_row"),
            "reason": decision.get("reason"), "evidence_ids": decision.get("evidence_ids", []),
        }
        decision["physical_glyph_veto"] = glyph
        decision.update(mark_class="written", action="correct", corrected="O",
                        reason=glyph.get("reason", "head_only_arrow_vetoed_by_isolated_side_glyph"),
                        applied=False, source_id=None,
                        arrow_path=[], stop_row=None,
                        evidence_ids=[f"cell:{key[0]}/{key[1]}/r{key[2]}c{cell.get('col')}/SIDE_IO",
                                      f"cryptic-near-closed-side-oval:{key[0]}/{key[1]}/r{key[2]}c{cell.get('col')}"],
                        application_reason="head_only_arrow_reclassified_as_direct_side_glyph")
        trace.append({
            "stage": "W8H",
            "id": {"page": key[0], "table": key[1], "row": key[2], "column": column,
                   "physical_col": cell.get("col")},
            "field": "SIDE_IO",
            "raw": raw,
            "before": before,
            "after": "O",
            "proposed": corrected,
            "action": "correct",
            "rule": "cryptic_head_only_arrow_reclassified_as_direct_side_glyph",
            "evidence": {"glyph_decision": glyph,
                         "arrow_proposal": decision["original_callback_proposal"],
                         "saved_w6_shaft_runs": 0,
                         "source_arrow_overlap": bool(cell_info.get("source_arrow_overlap"))},
        })


def _near_closed_cryptic_side_oval(table_image, cell):
    evidence = {"method": "full_cell_opposed_flanks_with_bounded_near_closure"}
    if not isinstance(table_image, np.ndarray) or table_image.size == 0 or not _geometry_valid(cell):
        return {"accepted": False, "reason": "missing_image_or_cell_geometry", "evidence": evidence}
    gray = _gray(table_image)
    if gray is None:
        return {"accepted": False, "reason": "invalid_table_image", "evidence": evidence}
    try:
        cell_x1, cell_y1, cell_x2, cell_y2 = (int(round(float(value))) for value in cell.get("bbox"))
    except (TypeError, ValueError):
        return {"accepted": False, "reason": "invalid_cell_geometry", "evidence": evidence}
    image_height, image_width = gray.shape[:2]
    if (cell_x1 < 0 or cell_y1 < 0 or cell_x2 > image_width or cell_y2 > image_height
            or cell_x2 <= cell_x1 or cell_y2 <= cell_y1):
        return {"accepted": False, "reason": "invalid_cell_geometry", "evidence": evidence}
    margin_x = min(5, max(0, (cell_x2 - cell_x1 - 8) // 2))
    crop_x1 = max(0, cell_x1 - margin_x)
    crop_x2 = min(image_width, cell_x2 + margin_x)
    crop = gray[cell_y1:cell_y2, crop_x1:crop_x2]
    if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
        return {"accepted": False, "reason": "cell_crop_too_small", "evidence": evidence}
    ink = cv2.morphologyEx(_clean_cell_crop(crop), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    components = [index for index in range(1, component_count) if stats[index, cv2.CC_STAT_AREA] >= 40]
    if len(components) != 2:
        evidence.update(component_count=len(components), component_areas=sorted(
            (int(stats[index, cv2.CC_STAT_AREA]) for index in components), reverse=True))
        return {"accepted": False, "reason": "not_two_opposed_flanks", "evidence": evidence}
    components.sort(key=lambda index: int(stats[index, cv2.CC_STAT_LEFT]))
    left, right = components
    boxes = []
    masks = []
    for index in components:
        x, y, width, height, area = (int(value) for value in stats[index])
        boxes.append([x, y, x + width, y + height])
        masks.append(labels == index)
    left_box, right_box = boxes
    glyph_left = left_box[0]
    glyph_right = right_box[2]
    glyph_width = glyph_right - glyph_left
    glyph_height = min(left_box[3] - left_box[1], right_box[3] - right_box[1])
    crop_height = crop.shape[0]
    left_center = (left_box[0] + left_box[2]) / 2
    right_center = (right_box[0] + right_box[2]) / 2
    pair_center = (glyph_left + glyph_right) / 2
    height_overlap = max(0, min(left_box[3], right_box[3]) - max(left_box[1], right_box[1]))
    gap = right_box[0] - left_box[2]
    shape_guards = {
        "flanks_span_cell_height": glyph_height >= crop_height * 0.68,
        "flanks_have_vertical_overlap": height_overlap >= glyph_height * 0.82,
        "flanks_are_opposite": left_center < pair_center < right_center,
        "flanks_are_balanced": abs((pair_center - left_center) - (right_center - pair_center))
        <= max(4.0, glyph_width * 0.18),
        "flanks_have_similar_width": min(left_box[2] - left_box[0], right_box[2] - right_box[0])
        / max(1, max(left_box[2] - left_box[0], right_box[2] - right_box[0])) >= 0.62,
        "central_gap_is_bounded": 0 <= gap <= glyph_width * 0.38,
    }
    component_centers = []
    for index, box in zip(components, boxes):
        x, y, x2, y2 = box
        height = y2 - y
        centers = []
        for low, high in ((0.08, 0.24), (0.40, 0.60), (0.76, 0.92)):
            row_start = max(y, int(round(y + height * low)))
            row_stop = min(y2, max(row_start + 1, int(round(y + height * high))))
            ys, xs = np.where(labels[row_start:row_stop, :] == index)
            if not len(xs):
                centers.append(None)
            else:
                centers.append(float(np.mean(xs)))
        component_centers.append(centers)
    if all(all(value is not None for value in centers) for centers in component_centers):
        top_gap = component_centers[1][0] - component_centers[0][0]
        middle_gap = component_centers[1][1] - component_centers[0][1]
        bottom_gap = component_centers[1][2] - component_centers[0][2]
        curvature = middle_gap - max(top_gap, bottom_gap)
        shape_guards["flanks_curve_away_from_center"] = curvature >= max(2.5, glyph_width * 0.055)
        shape_guards["ends_approach_each_other"] = abs(top_gap - bottom_gap) <= max(
            middle_gap * 0.38, glyph_width * 0.16)
    else:
        top_gap = middle_gap = bottom_gap = curvature = None
        shape_guards["flanks_curve_away_from_center"] = False
        shape_guards["ends_approach_each_other"] = False
    kernel_width = max(9, int(round(glyph_height * 0.56)) | 1)
    kernel_width = min(kernel_width, max(3, crop.shape[1] - 2))
    if kernel_width % 2 == 0:
        kernel_width -= 1
    kernel_height = max(3, int(round(glyph_height * 0.13)) | 1)
    closed = cv2.morphologyEx(
        ink, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_width, kernel_height)),
    )
    closed_count, closed_labels, closed_stats, _ = cv2.connectedComponentsWithStats(
        (closed > 0).astype(np.uint8), 8
    )
    closed_components = [index for index in range(1, closed_count)
                         if closed_stats[index, cv2.CC_STAT_AREA] >= 80]
    loop_evidence = {"component_count": len(closed_components), "kernel": [kernel_width, kernel_height]}
    if len(closed_components) == 1:
        index = closed_components[0]
        mask = (closed_labels == index).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = [contour for contour_index, contour in enumerate(contours)
                 if hierarchy is not None and hierarchy[0][contour_index][3] >= 0]
        external_area = max((cv2.contourArea(contour) for contour_index, contour in enumerate(contours)
                             if hierarchy is None or hierarchy[0][contour_index][3] < 0), default=0.0)
        hole_area = max((cv2.contourArea(contour) for contour in holes), default=0.0)
        hole_ratio = hole_area / external_area if external_area else 0.0
        if holes:
            hole_moments = cv2.moments(max(holes, key=cv2.contourArea))
            hole_center = [hole_moments["m10"] / hole_moments["m00"],
                           hole_moments["m01"] / hole_moments["m00"]] if hole_moments["m00"] else None
        else:
            hole_center = None
        box = closed_stats[index]
        closed_center = [float(box[cv2.CC_STAT_LEFT] + box[cv2.CC_STAT_WIDTH] / 2),
                         float(box[cv2.CC_STAT_TOP] + box[cv2.CC_STAT_HEIGHT] / 2)]
        hole_centered = bool(hole_center and
                             abs(hole_center[0] - closed_center[0]) <= box[cv2.CC_STAT_WIDTH] * 0.20 and
                             abs(hole_center[1] - closed_center[1]) <= box[cv2.CC_STAT_HEIGHT] * 0.20)
        loop_evidence.update({"hole_count": len(holes), "hole_area_ratio": round(hole_ratio, 4),
                              "hole_center": [round(value, 2) for value in hole_center] if hole_center else None,
                              "hole_centered": hole_centered})
        shape_guards["bounded_closure_encloses_central_whitespace"] = (
            len(holes) == 1 and 0.22 <= hole_ratio <= 0.82 and hole_centered
        )
    else:
        shape_guards["bounded_closure_encloses_central_whitespace"] = False
    evidence.update({
        "cell_bbox": [cell_x1, cell_y1, cell_x2, cell_y2],
        "crop_bbox": [crop_x1, cell_y1, crop_x2, cell_y2],
        "crop_shape": [int(crop.shape[1]), int(crop.shape[0])],
        "component_boxes": boxes,
        "component_areas": [int(stats[index, cv2.CC_STAT_AREA]) for index in components],
        "glyph_bbox": [glyph_left, min(left_box[1], right_box[1]), glyph_right,
                       max(left_box[3], right_box[3])],
        "flank_center_gaps": {"top": round(top_gap, 2) if top_gap is not None else None,
                              "middle": round(middle_gap, 2) if middle_gap is not None else None,
                              "bottom": round(bottom_gap, 2) if bottom_gap is not None else None,
                              "curvature": round(curvature, 2) if curvature is not None else None},
        "bounded_closure": loop_evidence,
        "shape_guards": shape_guards,
    })
    accepted = all(shape_guards.values())
    return {"accepted": accepted,
            "reason": "near_closed_opposed_oval_flanks" if accepted else "opposed_flank_shape_not_specific",
            "evidence": evidence}


def _apply_short_dash_candidates(out, frame, field_report, cells, context, arrow_inputs,
                                 mark_decisions_for_w7, trace):
    from .short_dashes import detect_short_dash

    survey = _survey(context)
    if survey not in {"FROND_LOSS", "CRYPTIC_FISH"}:
        return {}
    marks_by_key = {
        (item.get("frame_index"), string_value(item.get("id", {}).get("column"))): item
        for item in (mark_decisions_for_w7 or [])
    }
    accepted = {}
    for index, row in frame.iterrows():
        for column, info in field_report.items():
            field = _field(column, info, survey)
            if (survey == "FROND_LOSS" and field != "OLD") or (
                    survey == "CRYPTIC_FISH" and field != "SIZE_CM"):
                continue
            key = (string_value(row.get("_page")), string_value(row.get("_table")),
                   string_value(row.get("_row")), column)
            cell_info = cells.get(key) or {}
            cell = cell_info.get("cell", {})
            mark = marks_by_key.get((index, column), {})
            arrow_data = (arrow_inputs or {}).get(key[:2], {})
            arrow_traces = arrow_data.get("runs", []) if isinstance(arrow_data, dict) else arrow_data
            raw = string_value(row.get(column))
            before = string_value(out.at[index, column])
            result = detect_short_dash(
                table_image=cell_info.get("table_image"), grid=cell_info.get("grid"), cell=cell,
                raw=raw, field=field, survey_family=survey, mark_decision=mark,
                arrow_traces=arrow_traces,
            )
            if result.get("accepted") is True and result.get("value") == "-":
                out.at[index, column] = "-"
                accepted[key] = {"raw": raw, "before": before, "decision": result,
                                 "mark_decision": mark}
                trace.append({
                    "stage": "W8H",
                    "id": {"page": key[0], "table": key[1], "row": key[2],
                           "column": column, "physical_col": cell.get("col")},
                    "field": field, "raw": raw, "before": before, "after": "-",
                    "action": "correct" if before != "-" else "keep",
                    "rule": "verified_short_dash_component_before_typed_substitutions",
                    "evidence": result.get("evidence", {}),
                    "reason": result.get("reason"),
                    "source_raw_preserved": True,
                })
            elif raw.strip() in {"", "D", "d"}:
                trace.append({
                    "stage": "W8H",
                    "id": {"page": key[0], "table": key[1], "row": key[2],
                           "column": column, "physical_col": cell.get("col")},
                    "field": field, "raw": raw, "before": before, "after": before,
                    "action": "abstain", "rule": "short_dash_candidate_rejected",
                    "reason": result.get("reason"),
                    "evidence": result.get("evidence", {}),
                    "source_raw_preserved": True,
                })
    return accepted


def _protect_short_dash_marks(marks, accepted):
    if not accepted:
        return
    for decision in marks:
        key = (decision.get("id", {}).get("page"), decision.get("id", {}).get("table"),
               decision.get("id", {}).get("row"), decision.get("id", {}).get("column"))
        event = accepted.get(key)
        if event is None:
            continue
        decision["pre_short_dash_mark_decision"] = {
            "raw": decision.get("raw"), "corrected": decision.get("corrected"),
            "mark_class": decision.get("mark_class"), "action": decision.get("action"),
            "reason": decision.get("reason"), "evidence_ids": decision.get("evidence_ids", []),
        }
        decision.update({
            "raw": event["raw"], "corrected": "-", "mark_class": "dash", "action": "keep",
            "reason": "verified_short_dash_component", "applied": True,
            "application_reason": "accepted_before_typed_substitutions",
            "short_dash_evidence": event["decision"].get("evidence", {}),
        })


def _apply_frond_loss_location_slots(out, frame, field_report, cells, context, marks, trace):
    from .location_slots import detect_location_layout, evaluate_location_slot

    survey = _survey(context)
    if survey != "FROND_LOSS":
        return
    layout_by_table = {}
    mark_by_key = {
        (item.get("frame_index"), string_value(item.get("id", {}).get("column"))): item
        for item in marks
    }
    for index, original_row in frame.iterrows():
        for column, info in field_report.items():
            key = (string_value(original_row.get("_page")), string_value(original_row.get("_table")),
                   string_value(original_row.get("_row")), column)
            cell_info = cells.get(key) or {}
            cell = cell_info.get("cell", {})
            if not cell:
                continue
            table_key = key[:2]
            if table_key not in layout_by_table:
                layout_by_table[table_key] = detect_location_layout(
                    grid=cell_info.get("grid"), table_image=cell_info.get("table_image"), survey=survey)
            layout = layout_by_table[table_key]
            mark = mark_by_key.get((index, column), {})
            links = _loads_json(out.at[index, "_filled_from"]) if "_filled_from" in out.columns else {}
            arrow_linked = bool(
                column in links or column in _loads_json(original_row.get("_filled_from", ""))
                or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")
                or cell_info.get("source_arrow_overlap")
                or mark.get("mark_class") in {"arrow", "arrow_overwrite"}
            )
            raw = string_value(original_row.get(column))
            before = string_value(out.at[index, column])
            result = evaluate_location_slot(
                raw=raw, field=_field(column, info, survey), physical_column=cell.get("col"),
                cell=cell, table_image=cell_info.get("table_image"), layout=layout,
                row_record=original_row.to_dict() if hasattr(original_row, "to_dict") else dict(original_row),
                mark_state=mark.get("mark_class", ""), arrow_linked=arrow_linked, survey=survey,
            )
            action = result.get("action", "keep")
            proposed = string_value(result.get("corrected", raw))
            if action == "correct" and proposed != before and before == raw:
                out.at[index, column] = proposed
                trace.append({
                    "stage": "W8H",
                    "id": {"page": key[0], "table": key[1], "row": key[2],
                           "column": column, "physical_col": cell.get("col")},
                    "field": _field(column, info, survey), "raw": raw, "before": before,
                    "after": proposed, "action": "correct",
                    "rule": "verified_frond_loss_physical_location_slot",
                    "reason": result.get("reason"), "evidence": result.get("evidence", {}),
                    "evidence_ids": result.get("evidence_ids", []),
                    "layout": layout,
                })
            elif action == "correct" and before != raw:
                trace.append({
                    "stage": "W8H",
                    "id": {"page": key[0], "table": key[1], "row": key[2],
                           "column": column, "physical_col": cell.get("col")},
                    "field": _field(column, info, survey), "raw": raw, "before": before,
                    "after": before, "proposed": proposed, "action": "abstain",
                    "rule": "location_slot_candidate_differs_from_original_w7_value",
                    "reason": "candidate no longer equals original W7 raw; helper proposal withheld",
                    "evidence": result.get("evidence", {}), "layout": layout,
                })
            elif action == "abstain":
                trace.append({
                    "stage": "W8H",
                    "id": {"page": key[0], "table": key[1], "row": key[2],
                           "column": column, "physical_col": cell.get("col")},
                    "field": _field(column, info, survey), "raw": raw, "before": before,
                    "after": before, "action": "abstain",
                    "rule": "frond_loss_location_slot_abstention",
                    "reason": result.get("reason"), "evidence": result.get("evidence", {}),
                    "layout": layout,
                })


def _path_row_index(frame, value):
    if value in frame.index:
        return value
    wanted = string_value(value)
    return next((index for index in frame.index if string_value(index) == wanted), None)


def _path_compact(value):
    return re.sub(r"[^A-Z0-9]", "", string_value(value).upper())


def _path_grid_cell_evidence(cell_info, cell, row_id, column, field, info, survey):
    grid = cell_info.get("grid")
    try:
        physical_col = int(cell.get("col"))
    except (TypeError, ValueError):
        return None
    if survey == "FROND_DENSITY":
        layout = resolve_frond_layout(grid)
        field_name = normalize_label(column)
        if layout is None or field_name not in {"TRANSECT", "SIDE_N_OR_S"}:
            return None
        expected_col = layout["transect_column"] if field_name == "TRANSECT" else layout["side_column"]
        header = layout["transect_header"] if field_name == "TRANSECT" else layout["side_header"]
        try:
            physical_row = int(cell.get("row"))
            logical_row = int(row_id)
        except (TypeError, ValueError):
            return None
        if physical_col != expected_col:
            return None
        if physical_row != logical_row + layout["header_row"]:
            return None
        header_ok = True
    else:
        try:
            physical_row = int(row_id)
        except (TypeError, ValueError):
            return None
        header = _grid_header(grid, physical_col)
        aliases = {column, field, info.get("history_column"), info.get("hard_field")}
        header_ok = _path_compact(header) in {_path_compact(value) for value in aliases if value}
    if not header_ok or not isinstance(grid, dict):
        return None
    matches = []
    for item in grid.get("cells", []):
        try:
            same_cell = int(item.get("row", -1)) == physical_row and int(item.get("col", -1)) == physical_col
        except (AttributeError, TypeError, ValueError):
            continue
        if same_cell:
            matches.append(item)
    if len(matches) != 1:
        return None
    cell_bbox = cell.get("bbox")
    grid_bbox = matches[0].get("bbox")
    try:
        cell_box = [float(value) for value in cell_bbox]
        grid_box = [float(value) for value in grid_bbox]
    except (TypeError, ValueError):
        return None
    if (len(cell_box) != 4 or len(grid_box) != 4
            or not all(math.isfinite(value) for value in cell_box + grid_box)
            or any(abs(left - right) > 2.0 for left, right in zip(cell_box, grid_box))):
        return None
    return {"physical_row": physical_row, "physical_column": physical_col,
            "physical_header": header, "cell_bbox": cell_box, "grid_bbox": grid_box}


def _path_value_valid(value, field, role, row, context, column, supported_weight_keys, key):
    text = string_value(value).strip()
    if not text or text in DASHES or text == ".":
        return False
    survey = _survey(context)
    if survey == "DETRITUS" and field == "SITE":
        allowed = _row_constraints(row, field, context)
        if allowed is None:
            allowed = _allowed(context, field)
        if not allowed:
            return False
        return all(part.strip().upper() in allowed for part in text.split("/"))
    if survey == "DETRITUS" and field == "WET_WT" and key in supported_weight_keys:
        return _weight_scalar(text)
    if survey == "DETRITUS" and field == "SORTED_BY":
        return bool(re.fullmatch(r"[A-Za-z]{2,5}", text))
    if field not in {"TRANSECT", "SIDE", "DATE", "SITE", "QUAD", "WET_WT", "SORTED_BY"}:
        return False
    return _hard_value_valid(text, field, role, row, context, allow_dash=False, column=column)


def _direct_cell_reads(cell):
    return list(dict.fromkeys(
        string_value(cell.get(name)).strip()
        for name in ("text_before_arrow", "text_page", "text_cell")
        if string_value(cell.get(name)).strip()
    ))


def _mark_lookup(marks):
    return {
        (string_value(item.get("frame_index")), string_value(item.get("id", {}).get("column"))): item
        for item in marks or [] if isinstance(item, dict)
    }


def _direct_written_mark(mark):
    return (string_value(mark.get("mark_class")).casefold() in {"written", "accepted"}
            and string_value(mark.get("action")).casefold() in {"keep", "correct"})


def _cell_has_arrow_link(frame, out, index, column, cell_info):
    cell = cell_info.get("cell", {})
    original_links = _loads_json(frame.at[index, "_filled_from"]) if "_filled_from" in frame else {}
    current_links = _loads_json(out.at[index, "_filled_from"]) if "_filled_from" in out else {}
    return bool(
        column in original_links or column in current_links
        or cell.get("filled_by") == "arrow" or cell.get("unresolved_arrow")
        or cell_info.get("source_arrow_overlap")
    )


def _quad_qualifier_decision(frame, out, field_report, cells, context, marks_by_cell,
                             row_index, original_row, column, current_value):
    survey = _survey(context)
    field = _field(column, field_report.get(column, {}), survey)
    if survey != "DETRITUS" or field != "QUAD":
        return None
    key = (string_value(original_row.get("_page")), string_value(original_row.get("_table")),
           string_value(original_row.get("_row")), column)
    cell_info = cells.get(key) or {}
    cell = cell_info.get("cell", {})
    physical_col = cell.get("col")
    physical_header = _grid_header(cell_info.get("grid"), physical_col)
    raw = string_value(current_value).strip()
    if not raw or raw in DASHES or _valid_numeric(raw, "int_expression"):
        return None
    from .quad_qualifiers import correct_quad_qualifier

    mark = marks_by_cell.get((string_value(row_index), column), {})
    mark_state = string_value(mark.get("mark_class"))
    direct_reads = _direct_cell_reads(cell)
    if not _direct_written_mark(mark):
        mark_state = "uncertain"
    linked = _cell_has_arrow_link(frame, out, row_index, column, cell_info)
    cell_text = direct_reads[0] if direct_reads else ""
    if raw in direct_reads and len(direct_reads) > 1:
        cell_text = next((value for value in direct_reads if value != raw), cell_text)
    alternatives = _loads_json(original_row.get("_alts", "")).get(column, [])
    examples = []
    page, table = key[:2]
    needs_same_table_support = any(
        re.search(r"(?:0N|0FF)$", token.strip().upper()) for token in raw.split(",")
    )
    if needs_same_table_support:
        for sibling_index, sibling_row in frame.iterrows():
            sibling_row_id = string_value(sibling_row.get("_row"))
            if (string_value(sibling_row.get("_page")) != page
                    or string_value(sibling_row.get("_table")) != table
                    or sibling_row_id == key[2]):
                continue
            sibling_key = (page, table, sibling_row_id, column)
            sibling_info = cells.get(sibling_key) or {}
            sibling_cell = sibling_info.get("cell", {})
            if sibling_cell.get("col") != physical_col:
                continue
            sibling_mark = marks_by_cell.get((string_value(sibling_index), column), {})
            sibling_value = string_value(sibling_row.get(column)).strip()
            sibling_reads = _direct_cell_reads(sibling_cell)
            sibling_geometry = _path_grid_cell_evidence(
                sibling_info, sibling_cell, sibling_row_id, column, field,
                field_report.get(column, {}), survey,
            )
            sibling_linked = _cell_has_arrow_link(frame, out, sibling_index, column, sibling_info)
            sibling_direct = (
                _direct_written_mark(sibling_mark) and sibling_geometry is not None
                and sibling_reads == [sibling_value] and bool(sibling_value) and not sibling_linked
            )
            examples.append({
                "row_id": sibling_row_id,
                "value": sibling_value,
                "cell_text": sibling_reads[0] if sibling_reads else "",
                "geometry_valid": sibling_geometry is not None,
                "mark_state": string_value(sibling_mark.get("mark_class")) if sibling_direct else "uncertain",
                "arrow_linked": sibling_linked,
                "direct": sibling_direct,
                "field": field,
                "physical_header": _grid_header(sibling_info.get("grid"), sibling_cell.get("col")),
                "alternatives": _loads_json(sibling_row.get("_alts", "")).get(column, []),
            })
    geometry = _path_grid_cell_evidence(
        cell_info, cell, key[2], column, field, field_report.get(column, {}), survey,
    )

    return correct_quad_qualifier(
        raw,
        survey=survey,
        field=field,
        physical_header=physical_header,
        cell_text=cell_text,
        same_cell_alternatives=alternatives,
        same_table_examples=examples,
        geometry_valid=geometry is not None,
        mark_state=mark_state,
        arrow_linked=linked,
        row_id=key[2],
        minimum_alternative_confidence=float(context.get("alternative_min_confidence", .25)),
    )


def _frond_transect_index_prefix_decision(frame, out, field_report, cells, context,
                                          marks_by_cell, row_index, original_row, column,
                                          current_value):
    survey = _survey(context)
    field = _field(column, field_report.get(column, {}), survey)
    if survey != "FROND_DENSITY" or field != "TRANSECT":
        return None
    key = (string_value(original_row.get("_page")), string_value(original_row.get("_table")),
           string_value(original_row.get("_row")), column)
    cell_info = cells.get(key) or {}
    cell = cell_info.get("cell", {})
    raw = string_value(original_row.get(column)).strip()
    original_links = _loads_json(frame.at[row_index, "_filled_from"]) if "_filled_from" in frame else {}
    current_links = _loads_json(out.at[row_index, "_filled_from"]) if "_filled_from" in out else {}
    copied = (column in original_links or column in current_links or cell.get("filled_by") == "arrow")
    if string_value(current_value).strip() != raw or not _geometry_valid(cell) or copied:
        return None
    row_id = key[2]
    if not row_id or not raw.startswith(row_id) or len(raw) <= len(row_id):
        return None
    mark = marks_by_cell.get((string_value(row_index), column), {})
    direct_mark = (_direct_written_mark(mark)
                   or string_value(mark.get("mark_class")).casefold() == "arrow_overwrite"
                   and string_value(mark.get("action")).casefold() in {"keep", "correct"})
    if not direct_mark:
        return None
    direct_reads = _direct_cell_reads(cell)
    suffix = raw[len(key[2]):]
    allowed_direct_reads = {raw, suffix}
    if (not raw or any(value not in allowed_direct_reads for value in direct_reads)
            or raw not in direct_reads
            and not any(string_value(box.get("text")).strip() == raw
                        for box in cell_info.get("page_ocr_boxes", []))):
        return None
    alternatives = _loads_json(original_row.get("_alts", "")).get(column, [])
    minimum_confidence = float(context.get("alternative_min_confidence", .25))
    for item in alternatives if isinstance(alternatives, list) else []:
        if not isinstance(item, (list, tuple)) or not item:
            continue
        try:
            confidence = float(item[1]) if len(item) > 1 else 0.0
        except (TypeError, ValueError):
            confidence = 0.0
        if (confidence >= minimum_confidence
                and string_value(item[0]).strip() not in allowed_direct_reads):
            return None
    from .frond_paths import recover_frond_transect_index_prefix

    return recover_frond_transect_index_prefix(
        raw=raw,
        row=row_id,
        field=field,
        grid=cell_info.get("grid"),
        target_cell=cell,
        table_image=cell_info.get("table_image"),
        page_ocr_boxes=cell_info.get("page_ocr_boxes", []),
    )


def _detritus_arrow_mark_source_evidence(out, frame, cells, evidence, source_index,
                                        source_cell, source_grid,
                                        source_mark, source_raw, source_value,
                                        source_row_text, target_row_text, column,
                                        field, survey):
    if survey != "DETRITUS" or field != "TRANSECT":
        return None
    if string_value(source_mark.get("mark_class")).lower() != "arrow":
        return None
    source_original_link = _loads_json(frame.at[source_index, "_filled_from"]).get(column) \
        if "_filled_from" in frame.columns else None
    source_effective_link = _loads_json(out.at[source_index, "_filled_from"]).get(column) \
        if "_filled_from" in out.columns else None
    if source_original_link is not None or source_effective_link is not None:
        return None
    if source_cell.get("filled_by") == "arrow" or source_cell.get("unresolved_arrow"):
        return None
    source_direct_reads = {string_value(source_cell.get(name)).strip()
                           for name in ("text_before_arrow", "text_page", "text_cell")
                           if string_value(source_cell.get(name)).strip()}
    if not source_raw.strip() or source_raw.strip() != source_value.strip() \
            or source_direct_reads != {source_raw.strip()}:
        return None
    source_evidence = evidence.get("source") if isinstance(evidence.get("source"), dict) else {}
    if (source_evidence.get("raw") != source_raw
            or source_evidence.get("candidate") != source_value
            or source_evidence.get("separable") is not True
            or source_evidence.get("schema_shape") is not True
            or source_evidence.get("separability_reason") != "source_text_separate_from_arrow_run"):
        return None
    geometry = evidence.get("geometry") if isinstance(evidence.get("geometry"), dict) else {}
    source_bbox = geometry.get("source_bbox")
    run = geometry.get("arrow_run")
    try:
        source_bottom = float(source_bbox[3])
        run_top, run_bottom = float(run["y1"]), float(run["y2"])
        run_col = int(run["col"])
        physical_col = int(source_grid["physical_column"])
        source_number, target_number = int(source_row_text), int(target_row_text)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if (run_col != physical_col or run_top < source_bottom or run_bottom <= run_top
            or source_number >= target_number):
        return None
    path = evidence.get("path") if isinstance(evidence.get("path"), dict) else {}
    path_rows = {string_value(value) for value in path.get("rows", [])}
    if (path.get("continuous_same_column") is not True
            or string_value(path.get("source_row")) != source_row_text
            or string_value(path.get("target_row")) != target_row_text):
        return None
    support_rows = []
    for index, row in frame.iterrows():
        if index == source_index:
            continue
        if (string_value(row.get("_page")) != string_value(frame.at[source_index, "_page"])
                or string_value(row.get("_table")) != string_value(frame.at[source_index, "_table"])):
            continue
        row_text = string_value(row.get("_row"))
        if row_text not in path_rows:
            continue
        try:
            row_number = int(row_text)
        except ValueError:
            continue
        if not source_number < row_number < target_number:
            continue
        current_link = _loads_json(out.at[index, "_filled_from"]).get(column) \
            if "_filled_from" in out.columns else None
        if (string_value(current_link) != source_row_text
                or string_value(out.at[index, column]).strip() != source_value.strip()):
            continue
        key = (string_value(row.get("_page")), string_value(row.get("_table")), row_text, column)
        repeated_info = cells.get(key) or {}
        repeated_cell = repeated_info.get("cell", {})
        repeated_grid = _path_grid_cell_evidence(
            repeated_info, repeated_cell, row_text, column, field,
            {"history_column": "TRANSECT"}, survey)
        if (not repeated_grid or repeated_grid["physical_column"] != physical_col
                or repeated_info.get("table_image") is None):
            continue
        support_rows.append(row_text)
    if len(support_rows) < 2:
        return None
    return {"verified": True, "source_row": source_row_text,
            "direct_reads": sorted(source_direct_reads),
            "source_bbox": [float(value) for value in source_bbox],
            "arrow_run": {"col": run_col, "y1": run_top, "y2": run_bottom},
            "supporting_repeat_rows": sorted(support_rows, key=int),
            "physical_column": physical_col}


def _printed_index_link_replacement(frame, cells, field_report, evidence,
                                   target_link, source_row_text, target_row,
                                   target_grid, column, field, survey):
    if survey != "DETRITUS" or field != "DATE" or target_link is None:
        return None
    old_source = string_value(target_link)
    path = evidence.get("path") if isinstance(evidence.get("path"), dict) else {}
    masked_rows = {string_value(value) for value in path.get("printed_index_rows_masked", [])}
    path_rows = {string_value(value) for value in path.get("rows", [])}
    if (old_source not in masked_rows or old_source not in path_rows
            or string_value(path.get("source_row")) != source_row_text
            or string_value(path.get("target_row")) != string_value(target_row.get("_row"))
            or path.get("continuous_same_column") is not True):
        return None
    try:
        source_number = int(source_row_text)
        old_number = int(old_source)
        target_number = int(string_value(target_row.get("_row")))
    except (TypeError, ValueError):
        return None
    if not source_number < old_number < target_number:
        return None
    page, table = string_value(target_row.get("_page")), string_value(target_row.get("_table"))
    matches = [index for index, row in frame.iterrows()
               if string_value(row.get("_page")) == page
               and string_value(row.get("_table")) == table
               and string_value(row.get("_row")) == old_source]
    if len(matches) != 1:
        return None
    old_index = matches[0]
    old_row = frame.loc[old_index]
    old_cell_info = cells.get((page, table, old_source, column)) or {}
    old_cell = old_cell_info.get("cell", {})
    old_direct_reads = {string_value(old_cell.get(name)).strip()
                        for name in ("text_before_arrow", "text_page", "text_cell")
                        if string_value(old_cell.get(name)).strip()}
    old_raw = string_value(old_row.get(column)).strip()
    if (old_raw != old_source or old_direct_reads != {old_source}
            or any(strict_date(value) is not None for value in old_direct_reads)):
        return None
    old_info = field_report.get(column, {})
    old_grid = _path_grid_cell_evidence(old_cell_info, old_cell, old_source, column,
                                        field, old_info, survey)
    if (not old_grid or old_grid["physical_column"] != target_grid.get("physical_column")):
        return None
    return {"page": page, "table": table, "row": old_source,
            "physical_col": old_grid["physical_column"], "source_raw": old_raw,
            "direct_reads": sorted(old_direct_reads)}


def _apply_field_path_events(out, frame, field_report, cells, context, marks,
                             events, supported_weight_keys, trace):
    survey = _survey(context)
    if not events or "_filled_from" not in out.columns:
        return
    marks_by_cell = {
        (string_value(item.get("frame_index")), string_value(item.get("id", {}).get("column"))): item
        for item in marks if isinstance(item, dict)
    }
    handled = set()
    for event in events:
        if not isinstance(event, dict):
            continue
        target_index = _path_row_index(out, event.get("frame_index"))
        source_index = _path_row_index(out, event.get("source_index"))
        column = string_value(event.get("column"))
        reason = string_value(event.get("reason"))
        evidence = event.get("evidence") if isinstance(event.get("evidence"), dict) else {}
        target_key = None
        if target_index is not None and column:
            target_row = out.loc[target_index]
            target_key = (string_value(target_row.get("_page")), string_value(target_row.get("_table")),
                          string_value(target_row.get("_row")), column)
        if target_key in handled:
            continue
        if target_key is not None:
            handled.add(target_key)
        before = string_value(out.at[target_index, column]) if target_index is not None and column in out else ""
        raw = string_value(frame.at[target_index, column]) if target_index is not None and column in frame else ""
        previous_link = (_loads_json(out.at[target_index, "_filled_from"]).get(column)
                         if target_index is not None else None)
        source_link = None
        source_raw = ""
        source_value = ""
        target_cell_info = {}
        source_cell_info = {}
        target_mark = {}
        source_mark = {}
        source_row_text = (string_value(frame.at[source_index, "_row"])
                           if source_index is not None and source_index in frame.index else "")
        rejection = None
        if (target_index is None or source_index is None or column not in out.columns
                or column not in field_report or target_index not in frame.index or source_index not in frame.index):
            rejection = "path_event_row_or_column_missing"
        else:
            target_row = frame.loc[target_index]
            source_row = frame.loc[source_index]
            target_meta = (string_value(target_row.get("_page")), string_value(target_row.get("_table")),
                           string_value(target_row.get("_row")))
            source_meta = (string_value(source_row.get("_page")), string_value(source_row.get("_table")),
                           string_value(source_row.get("_row")))
            target_key = (*target_meta, column)
            source_key = (*source_meta, column)
            target_cell_info = cells.get(target_key) or {}
            source_cell_info = cells.get(source_key) or {}
            target_cell = target_cell_info.get("cell", {})
            source_cell = source_cell_info.get("cell", {})
            target_mark = marks_by_cell.get((string_value(target_index), column), {})
            source_mark = marks_by_cell.get((string_value(source_index), column), {})
            target_link = _loads_json(out.at[target_index, "_filled_from"]).get(column)
            source_link = _loads_json(out.at[source_index, "_filled_from"]).get(column)
            source_original_link = (_loads_json(frame.at[source_index, "_filled_from"]).get(column)
                                    if "_filled_from" in frame.columns else None)
            source_row_text = string_value(source_row.get("_row"))
            field_info = field_report.get(column, {})
            field = _field(column, field_info, survey)
            role = _physical_role(column, field, context) or field_info.get("type") or "text"
            target_grid = _path_grid_cell_evidence(target_cell_info, target_cell, target_meta[2],
                                                   column, field, field_info, survey)
            source_grid = _path_grid_cell_evidence(source_cell_info, source_cell, source_meta[2],
                                                   column, field, field_info, survey)
            index_link_replacement = _printed_index_link_replacement(
                frame, cells, field_report, evidence, target_link,
                source_row_text, target_row, target_grid, column, field, survey)
            source_value = string_value(out.at[source_index, column])
            source_raw = string_value(frame.at[source_index, column])
            source_arrow_mark_evidence = _detritus_arrow_mark_source_evidence(
                out, frame, cells, evidence, source_index, source_cell,
                source_grid, source_mark, source_raw, source_value, source_meta[2],
                target_meta[2], column, field, survey)
            direct_target = string_value(target_mark.get("mark_class", "")).lower() in {"written", "dash", "arrow_overwrite"}
            source_direct_values = {string_value(source_cell.get(name)).strip()
                                    for name in ("text_before_arrow", "text_page", "text_cell")
                                    if string_value(source_cell.get(name)).strip()}
            date_source_is_printed_index_only = (
                survey == "DETRITUS" and field == "DATE"
                and not any(strict_date(value) is not None for value in source_direct_values)
                and any(value == source_row_text for value in source_direct_values | {source_raw, source_value})
            )
            target_direct_values = {string_value(target_cell.get(name)).strip()
                                    for name in ("text_before_arrow", "text_page", "text_cell")
                                    if string_value(target_cell.get(name)).strip()}
            target_has_valid_direct = any(_path_value_valid(value, field, role, target_row, context,
                                                            column, supported_weight_keys, target_key)
                                          for value in target_direct_values)
            target_evidence = evidence.get("target", {})
            has_target_ink_evidence = (isinstance(target_evidence, dict)
                                       and "independent_ink" in target_evidence)
            target_geometry_separates = (has_target_ink_evidence
                                         and target_evidence.get("independent_ink") is False)
            target_has_independent_writing = (
                target_evidence.get("independent_ink") is True if has_target_ink_evidence else
                string_value(target_mark.get("mark_class", "")).lower()
                in {"written", "dash", "zero", "arrow_overwrite"}
                or isinstance(target_evidence, dict) and target_evidence.get("direct_mark") is True
            )
            if (target_meta[0:2] != source_meta[0:2] or target_meta[2] == source_meta[2]
                    or not target_meta[2].isdigit() or not source_meta[2].isdigit()
                    or int(source_meta[2]) >= int(target_meta[2])):
                rejection = "path_event_source_target_identity_mismatch"
            elif not target_grid or not source_grid or target_grid["physical_column"] != source_grid["physical_column"]:
                rejection = "path_event_physical_header_or_cell_geometry_unverified"
            elif target_cell_info.get("table_image") is None or source_cell_info.get("table_image") is None:
                rejection = "path_event_saved_table_image_missing"
            elif (not isinstance(evidence.get("path"), (list, dict)) or not evidence.get("path")
                  or not isinstance(evidence.get("stop"), dict)):
                rejection = "path_event_geometry_trace_incomplete"
            elif date_source_is_printed_index_only:
                rejection = "path_event_date_source_is_printed_row_index_only"
            elif target_has_independent_writing:
                rejection = "path_event_target_has_independent_writing"
            elif (not target_geometry_separates and not target_has_independent_writing
                  and string_value(target_mark.get("mark_class", "")).lower()
                  not in {"arrow", "uncertain", "blank"}):
                rejection = "path_event_target_mark_not_arrow_or_uncertain"
            elif (target_has_valid_direct and not target_geometry_separates
                  and not target_has_independent_writing):
                rejection = "path_event_target_has_independent_valid_direct_reading"
            elif (source_link is not None or source_original_link is not None
                  or source_cell.get("filled_by") == "arrow" or source_cell.get("unresolved_arrow")):
                rejection = "path_event_source_is_not_a_direct_anchor"
            elif (string_value(source_mark.get("mark_class", "")).lower() not in {
                    "written", "arrow_overwrite", "zero", "dash"}
                  and source_arrow_mark_evidence is None):
                rejection = "path_event_source_not_classified_as_direct_writing"
            elif not any(string_value(source_cell.get(name)).strip()
                         for name in ("text_before_arrow", "text_page", "text_cell")):
                rejection = "path_event_source_has_no_direct_cell_read"
            elif (target_link is not None and string_value(target_link) != source_row_text
                  and index_link_replacement is None):
                rejection = "path_event_conflicts_with_existing_arrow_source"
            else:
                if (source_mark.get("action") not in {"keep", "correct"}
                        and source_arrow_mark_evidence is None):
                    rejection = "path_event_source_direct_mark_not_confirmed"
                elif not _path_grid_cell_evidence(target_cell_info, target_cell, target_meta[2],
                                                  column, field, field_info, survey):
                    rejection = "path_event_target_geometry_failed_second_check"
                elif not _path_grid_cell_evidence(source_cell_info, source_cell, source_meta[2],
                                                  column, field, field_info, survey):
                    rejection = "path_event_source_geometry_failed_second_check"
            helper_repeat = event.get("allow_repeat") is True
            source_evidence = evidence.get("source", {})
            geometry_resolves_mark_conflict = (
                not helper_repeat and target_geometry_separates
                and reason == "physical_arrow_link_target_has_separate_writing"
                and isinstance(source_evidence, dict)
                and source_evidence.get("separable") is True
                and source_evidence.get("schema_shape") is True
            )
            repeat_value = helper_repeat or geometry_resolves_mark_conflict
            value_withheld_reason = ""
            if not rejection and repeat_value:
                if not _path_value_valid(source_value, field, role, source_row, context,
                                         column, supported_weight_keys, source_key):
                    repeat_value = False
                    value_withheld_reason = "path_source_value_fails_field_or_source_row_grammar"
                elif not _path_value_valid(source_value, field, role, target_row, context,
                                           column, supported_weight_keys, target_key):
                    repeat_value = False
                    value_withheld_reason = "path_source_value_disallowed_by_target_row_or_field_grammar"
            if not rejection:
                if repeat_value:
                    after = source_value
                    if after != before:
                        out.at[target_index, column] = after
                else:
                    after = before
                    if before:
                        after = ""
                        out.at[target_index, column] = ""
                _write_filled_from(out, target_index, column, source_row_text)
                current_link = _loads_json(out.at[target_index, "_filled_from"]).get(column)
                trace.append({"stage": "W8H", "id": {"page": target_meta[0], "table": target_meta[1],
                              "row": target_meta[2], "column": column,
                              "physical_col": target_grid["physical_column"]},
                              "field": field, "raw": raw, "before": before, "after": after,
                              "action": "correct" if after != before else "keep",
                              "rule": "verified_field_path_repeat_applied" if repeat_value
                              else "verified_field_path_link_preserved_value_withheld",
                              "reason": value_withheld_reason or reason, "helper_reason": reason,
                              "source_row": source_row_text, "source_raw": source_raw,
                              "source_candidate": source_value, "allow_repeat": repeat_value,
                              "helper_allow_repeat": helper_repeat,
                              "geometry_resolved_target_mark": geometry_resolves_mark_conflict,
                              "source_arrow_mark_direct_anchor": source_arrow_mark_evidence,
                              "replaced_printed_index_link": index_link_replacement,
                              "link_before": previous_link, "link_after": current_link,
                              "evidence": evidence,
                              "physical_checks": {"target": target_grid, "source": source_grid,
                                                  "source_mark": source_mark.get("mark_class"),
                                                  "target_mark": target_mark.get("mark_class")}})
                continue
        trace.append({"stage": "W8H", "id": {"page": target_key[0] if target_key else "",
                      "table": target_key[1] if target_key else "",
                      "row": target_key[2] if target_key else "", "column": column,
                      "physical_col": ((cells.get(target_key) or {}).get("cell", {}).get("col")
                                       if target_key else None)},
                      "field": _field(column, field_report.get(column, {}), survey) if column else "",
                      "raw": raw, "before": before, "after": before, "action": "abstain",
                      "rule": "field_path_event_withheld_by_core_guard", "reason": rejection,
                      "helper_reason": reason, "source_raw": source_raw,
                      "source_candidate": source_value, "source_row": source_row_text,
                      "source_index": event.get("source_index"),
                      "source_arrow_mark_direct_anchor": source_arrow_mark_evidence,
                      "allow_repeat": bool(event.get("allow_repeat")),
                      "link_before": previous_link, "evidence": evidence})


def apply_hard_rules(frame, control, field_report, cells, context, rules, arrow_inputs, reuse_marks=None):
    survey = _survey(context)
    out = control.copy()
    trace = []
    suppressed_reconciliation = set()
    pending_frond_index_prefixes = {}
    profile = PHYSICAL_ROLES.get(survey, {})
    site_vocab = _allowed(context, "SITE")
    side_vocab = _allowed(context, "SIDE")
    if survey == "FROND_DENSITY":
        side_vocab = {"N", "S"}
    elif not side_vocab and survey != "CRYPTIC_FISH":
        side_rule = rules.get("SIDE", {})
        side_vocab = {string_value(value).upper() for value in side_rule.get("valid_values", [])}
    side_allowed = survey == "FROND_DENSITY" and side_vocab == {"N", "S"}
    quad_allowed = {0, 8, 16, 24, 32, 40} if survey == "DETRITUS" else set()
    catalog_rules = rules
    trace_context = {**context}
    trace_context.setdefault("survey_family", survey)
    cell_lookup = cells
    if reuse_marks is None:
        raw_mark_decisions = mark_decisions(frame, field_report, cell_lookup, trace_context, arrow_inputs)
    else:
        raw_mark_decisions = reuse_marks
    raw_marks_by_cell = _mark_lookup(raw_mark_decisions)
    short_dash_candidates = _apply_short_dash_candidates(
        out, frame, field_report, cell_lookup, trace_context, arrow_inputs, raw_mark_decisions, trace
    )
    for index, original_row in frame.iterrows():
        for column, info in field_report.items():
            key = (string_value(original_row.get("_page")), string_value(original_row.get("_table")),
                   string_value(original_row.get("_row")), column)
            if key in short_dash_candidates:
                continue
            cell_info = cell_lookup.get(key, {})
            cell = cell_info.get("cell", {})
            geometry_ok = _geometry_valid(cell)
            raw = string_value(original_row.get(column))
            before = string_value(out.at[index, column])
            after = before
            field = _field(column, info, survey)
            role = _physical_role(column, field, trace_context) or info.get("type") or "text"
            evidence_ids = [f"grid:{key[0]}/{key[1]}:row{key[2]}:col{cell.get('col', '')}"] if cell else [f"w7:{key[0]}/{key[1]}:row{key[2]}:{column}"]
            sources = [] if cell_info.get("empty") or cell.get("frame_only_blank") is True else _sources(original_row, cell, column)
            transect = None
            transect_col = next((name for name, column_info in field_report.items()
                                 if _field(name, column_info, survey) == "TRANSECT"), None)
            if transect_col and transect_col in original_row:
                transect = string_value(original_row.get(transect_col))
            if cell.get("filled_by") == "arrow":
                continue
            if survey == "FROND_DENSITY" and field == "TRANSECT":
                index_prefix = _frond_transect_index_prefix_decision(
                    frame, out, field_report, cell_lookup, trace_context, raw_marks_by_cell,
                    index, original_row, column, before,
                )
                if index_prefix:
                    proposal = string_value(index_prefix.get("value")).strip()
                    if (index_prefix.get("action") == "correct" and proposal != before
                            and _valid_numeric(proposal, "int")):
                        pending_frond_index_prefixes[key] = {
                            "frame_index": index, "field": field, "raw": raw, "before": before,
                            "proposal": proposal, "decision": index_prefix,
                            "id": {"page": key[0], "table": key[1], "row": key[2],
                                   "column": column, "physical_col": cell.get("col")},
                        }
                        continue
                    if index_prefix.get("action") == "abstain":
                        index_evidence = index_prefix.get("evidence", {})
                        if index_evidence.get("raw") and index_evidence.get("row_index"):
                            trace.append({
                                "stage": "W8H",
                                "id": {"page": key[0], "table": key[1], "row": key[2],
                                       "column": column, "physical_col": cell.get("col")},
                                "field": field, "raw": raw, "before": before, "after": before,
                                "action": "abstain", "rule": "frond_density_printed_index_prefix_not_recovered",
                                "reason": index_prefix.get("reason"),
                                "evidence": index_evidence,
                                "source_raw_preserved": True,
                            })
            if survey == "DETRITUS" and field == "QUAD":
                qualifier = _quad_qualifier_decision(
                    frame, out, field_report, cell_lookup, trace_context, raw_marks_by_cell,
                    index, original_row, column, before,
                )
                qualified_success = qualifier and qualifier.get("reason") in {
                    "qualified_value_already_valid",
                    "explicit_qualified_pair_format_normalization",
                    "unique_schema_and_same_table_supported_split",
                }
                if qualified_success or qualifier and qualifier.get("action") == "abstain":
                    after = string_value(qualifier.get("corrected", before))
                    if qualifier.get("action") == "correct":
                        out.at[index, column] = after
                    trace.append({
                        "stage": "W8H",
                        "id": {"page": key[0], "table": key[1], "row": key[2],
                               "column": column, "physical_col": cell.get("col")},
                        "field": field, "raw": raw, "before": before, "after": after,
                        "action": qualifier.get("action"), "rule": qualifier.get("rule"),
                        "reason": qualifier.get("reason"),
                        "evidence": qualifier.get("evidence", {}),
                        "source_raw_preserved": True,
                    })
                if qualified_success:
                    continue
            if role == "cryptic_side" or (survey == "CRYPTIC_FISH" and normalize_label(column) == "SIDE_1_0"):
                allowed = {"I", "O", "1", "0"}
                if before.strip().upper() not in allowed and before.strip() not in ("", ".", "-", "—", "–"):
                    alternatives = {source["value"].strip().upper() for source in sources
                                    if source["confidence"] >= float(trace_context.get("alternative_min_confidence", .25))
                                    and source["value"].strip().upper() in allowed}
                    if len(alternatives) == 1:
                        after = next(iter(alternatives))
                        out.at[index, column] = after
                        _add_trace(trace, original_row, column, raw, before, after, "correct", "cryptic_side_unique_original_alternative",
                                   evidence_ids, field="SIDE_IO", allowed=sorted(allowed), alternatives=sorted(alternatives))
                    else:
                        out.at[index, column] = ""
                        _add_review_trace(trace, {"page": key[0], "table": key[1], "row": key[2], "column": column,
                                                  "physical_col": cell.get("col")}, "SIDE_IO", raw, before,
                                          "cryptic_side_outside_I_O_literals", evidence_ids,
                                          allowed=sorted(allowed), alternatives=sorted(alternatives))
                continue
            if field == "SITE":
                row_allowed = _row_constraints(original_row, field, trace_context)
                allowed = row_allowed if row_allowed is not None else site_vocab
                if row_allowed is not None or site_vocab:
                    if not before.strip() or before.strip() in DASHES or before.strip() == ".":
                        continue
                    canonical = before.strip().upper()
                    site_parts = [part.strip().upper() for part in canonical.split("/")]
                    if site_parts and all(part in allowed for part in site_parts):
                        if before != canonical:
                            after = canonical
                            out.at[index, column] = after
                            _add_trace(trace, original_row, column, raw, before, after, "correct", "site_authority_case_normalization",
                                       evidence_ids, field=field, allowed=sorted(allowed))
                        continue
                    alternatives = {source["value"].strip().upper() for source in sources
                                    if source["confidence"] >= float(trace_context.get("alternative_min_confidence", .25))
                                    and source["value"].strip().upper() in allowed}
                    if len(alternatives) == 1:
                        after = next(iter(alternatives))
                        out.at[index, column] = after
                        _add_trace(trace, original_row, column, raw, before, after, "correct", "closed_site_authority_observed_alternative",
                                   evidence_ids, field=field, allowed=sorted(allowed), alternatives=sorted(alternatives))
                    else:
                        after = ""
                        out.at[index, column] = after
                        _add_review_trace(trace, {"page": key[0], "table": key[1], "row": key[2], "column": column,
                                                  "physical_col": cell.get("col")}, field, raw, before,
                                          "closed_site_authority_no_unique_observed_value", evidence_ids,
                                          allowed=sorted(allowed), alternatives=sorted(alternatives),
                                          row_constraint=bool(row_allowed))
                    continue
            if survey == "QUAD" and field == "SP_CODE" and before.strip():
                allowed_codes = _allowed(trace_context, "SP_CODE")
                canonical = before.strip().upper()
                if allowed_codes and canonical in allowed_codes:
                    if before != canonical and geometry_ok:
                        out.at[index, column] = canonical
                        _add_trace(trace, original_row, column, raw, before, canonical, "correct",
                                   "quad_species_code_case_normalization", evidence_ids,
                                   field=field, allowed=sorted(allowed_codes))
                    continue
                if allowed_codes:
                    legends = _legend_codes(cell_info, allowed_codes)
                    candidates = {code for code in legends if one_edit(canonical.casefold(), code.casefold())}
                    if geometry_ok and not cell_info.get("empty") and cell.get("frame_only_blank") is not True and len(candidates) == 1:
                        after = next(iter(candidates))
                        out.at[index, column] = after
                        legend = legends[after]
                        _add_trace(trace, original_row, column, raw, before, after, "correct",
                                   "quad_species_code_unique_legend_match", evidence_ids,
                                   field=field, allowed=sorted(allowed_codes), candidate=after,
                                   legend_text=legend["text"], legend_confidence=legend["confidence"])
                    else:
                        _add_trace(trace, original_row, column, raw, before, before, "abstain",
                                   "quad_species_code_legend_match_not_unique", evidence_ids,
                                   field=field, allowed=sorted(allowed_codes),
                                   candidates=sorted(candidates), geometry_valid=geometry_ok,
                                   source_unreliable=True)
                continue
            if field == "SIDE" and side_allowed:
                if (normalize_label(column) == "SIDE_N_OR_S" and raw.strip() == "2"
                        and cell.get("col") == 2 and geometry_ok and not cell_info.get("empty")
                        and cell.get("frame_only_blank") is not True
                        and cell.get("filled_by") != "arrow" and not cell.get("unresolved_arrow")
                        and raw.strip() in {string_value(cell.get("text_page")).strip(),
                                            string_value(cell.get("text_cell")).strip()}):
                    from .marks import evaluate_mark
                    mark_context = {**trace_context, "survey_family": survey,
                                    "source_key": f"{key[0]}/{key[1]}/col{cell.get('col')}"}
                    mark_evidence = evaluate_mark(raw=raw, field="SIDE", role=role, cell=dict(cell),
                                                  table_image=cell_info.get("table_image"),
                                                  arrow_traces=_arrow_runs(arrow_inputs, (key[0], key[1])),
                                                  context=mark_context)
                    direction = classify_side_n_from_cell(
                        table_image=cell_info.get("table_image"), cell_bbox=tuple(cell.get("bbox")),
                        raw_text=raw, survey=survey, field=normalize_label(column),
                        physical_column=cell.get("col"), mark_state=mark_evidence.get("mark_class", "uncertain"),
                        single_cell=(len(raw.strip()) == 1 and raw.strip() == "2"),
                    )
                    if direction.get("action") == "correct" and direction.get("corrected") == "N":
                        after = "N"
                        out.at[index, column] = after
                        trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1],
                                      "row": key[2], "column": column, "physical_col": cell.get("col")},
                                      "field": field, "raw": raw, "before": before, "after": after,
                                      "action": "correct", "rule": "frond_density_local_N_glyph_shape",
                                      "evidence": direction.get("evidence", {}),
                                      "mark_evidence": {"mark_class": mark_evidence.get("mark_class"),
                                                        "reason": mark_evidence.get("reason"),
                                                        "evidence_ids": mark_evidence.get("evidence_ids", [])}})
                        continue
                if not before.strip() or before.strip() in DASHES or before.strip() == ".":
                    continue
                canonical = before.strip().upper()
                if canonical in side_vocab:
                    if before != canonical:
                        after = canonical
                        out.at[index, column] = after
                        _add_trace(trace, original_row, column, raw, before, after, "correct", "closed_NS_case_normalization",
                                   evidence_ids, field=field, allowed=sorted(side_vocab))
                    continue
                alternatives = {source["value"].strip().upper() for source in sources
                                if source["confidence"] >= float(trace_context.get("alternative_min_confidence", .25))
                                and source["value"].strip().upper() in side_vocab}
                if len(alternatives) == 1:
                    after = next(iter(alternatives))
                    rule = "closed_NS_unique_original_alternative"
                elif before.strip() == "5" and "S" in side_vocab and geometry_ok:
                    after = "S"
                    rule = "closed_NS_5_to_S"
                else:
                    after = ""
                    out.at[index, column] = after
                    _add_review_trace(trace, {"page": key[0], "table": key[1], "row": key[2], "column": column,
                                              "physical_col": cell.get("col")}, field, raw, before,
                                      "closed_NS_no_unique_valid_evidence", evidence_ids,
                                      allowed=sorted(side_vocab), alternatives=sorted(alternatives))
                    continue
                out.at[index, column] = after
                _add_trace(trace, original_row, column, raw, before, after, "correct", rule, evidence_ids,
                           field=field, allowed=sorted(side_vocab), alternatives=sorted(alternatives))
                continue
            if role == "date":
                prefix_date = _printed_prefix_date_candidate(
                    raw, original_row, column, frame, cell_lookup, cell_info, cell
                )
                if prefix_date:
                    proposed = prefix_date.get("candidate")
                    if proposed:
                        current_date = strict_date(before)
                        if current_date and proposed != before and not _date_control_is_index_month(before, prefix_date["prefix"]):
                            separator_decision = None
                            separator_inputs = None
                            if survey == "DETRITUS" and field == "DATE":
                                separator_decision, separator_inputs = _date_separator_override(
                                    raw, proposed, before, original_row, cell_info, cell, prefix_date
                                )
                                verified_date = separator_decision.get("candidate")
                                if verified_date:
                                    out.at[index, column] = verified_date
                                    trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1],
                                                  "row": key[2], "column": column,
                                                  "physical_col": cell.get("col")},
                                                  "field": field, "raw": raw, "before": before,
                                                  "after": verified_date, "proposed": proposed,
                                                  "action": "correct",
                                                  "rule": "detritus_date_two_separator_strokes_override_conflicting_w8",
                                                  "evidence": {"layout": prefix_date["layout"],
                                                               "stock_box": prefix_date["stock_box"],
                                                               "prefix": prefix_date["prefix"],
                                                               "suffix": prefix_date["suffix"],
                                                               "typed_candidates": prefix_date["candidates"],
                                                               "method": prefix_date["method"],
                                                               "separator_decision": separator_decision,
                                                               "separator_inputs": separator_inputs}})
                                    continue
                            trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1],
                                          "row": key[2], "column": column, "physical_col": cell.get("col")},
                                          "field": field, "raw": raw, "before": before, "after": before,
                                          "proposed": proposed, "action": "abstain",
                                          "rule": "inline_date_prefix_conflicts_with_valid_w8_date",
                                          "evidence": {"layout": prefix_date["layout"],
                                                       "stock_box": prefix_date["stock_box"],
                                                       "prefix": prefix_date["prefix"],
                                                       "suffix": prefix_date["suffix"],
                                                       "candidates": prefix_date["candidates"],
                                                       "method": prefix_date["method"],
                                                       "separator_decision": separator_decision,
                                                       "separator_inputs": separator_inputs}})
                            continue
                        out.at[index, column] = proposed
                        trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1],
                                      "row": key[2], "column": column, "physical_col": cell.get("col")},
                                      "field": field, "raw": raw, "before": before, "after": proposed,
                                      "action": "correct" if proposed != before else "keep",
                                      "rule": "verified_inline_row_index_unique_calendar_date",
                                      "evidence": {"layout": prefix_date["layout"],
                                                   "stock_box": prefix_date["stock_box"],
                                                   "prefix": prefix_date["prefix"],
                                                   "suffix": prefix_date["suffix"],
                                                   "candidates": prefix_date["candidates"],
                                                   "method": prefix_date["method"]}})
                        continue
                    trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1],
                                  "row": key[2], "column": column, "physical_col": cell.get("col")},
                                  "field": field, "raw": raw, "before": before, "after": before,
                                  "action": "abstain", "rule": "inline_row_prefix_date_not_unique",
                                  "evidence": {"layout": prefix_date["layout"],
                                               "stock_box": prefix_date["stock_box"],
                                               "prefix": prefix_date["prefix"],
                                               "suffix": prefix_date["suffix"],
                                               "candidates": prefix_date["candidates"],
                                               "method": prefix_date["method"]}})
                    continue
                layout_info = (trace_context.get("date_index_layout") or {}).get(column)
                if not geometry_ok:
                    layout_info = None
                if not layout_info:
                    layout_info = _verified_index_layout(frame, cell_lookup, field_report, original_row, column, survey)
                if not layout_info:
                    layout_info = _verified_inline_date_index_layout(frame, cell_lookup, field_report, original_row, column)
                date_context = dict(trace_context)
                if layout_info:
                    date_context["date_index_layout"] = {**(trace_context.get("date_index_layout") or {}), column: layout_info}
                repaired = _date_with_index(before, original_row, column, date_context)
                if repaired and repaired != before:
                    after = repaired
                    out.at[index, column] = after
                    _add_trace(trace, original_row, column, raw, before, after, "correct", "verified_row_index_prefix_before_calendar_date",
                               evidence_ids, field=field, verified_layout=True,
                               index_column=(layout_info or {}).get("index_column"),
                               supporting_index_rows=(layout_info or {}).get("supporting_index_rows"))
                elif before.strip() and not strict_date(before) and layout_info:
                    _add_trace(trace, original_row, column, raw, before, before, "abstain", "date_index_prefix_not_unambiguous",
                               evidence_ids, field=field, verified_layout=layout_info.get("verified", False),
                               index_column=layout_info.get("index_column"),
                               supporting_index_rows=layout_info.get("supporting_index_rows"))
                continue
            if survey == "DETRITUS" and field == "WET_WT" and geometry_ok and re.fullmatch(r"\d+,\d{2}", before.strip()):
                after = before.strip().replace(",", ".")
                out.at[index, column] = after
                _add_trace(trace, original_row, column, raw, before, after, "correct", "detritus_wet_weight_decimal_comma",
                           evidence_ids, field=field, grammar="single scalar weight; two decimal digits")
                continue
            if survey == "DETRITUS" and field == "QUAD" and geometry_ok and re.fullmatch(r"\d+[Gg]", before.strip()):
                proposal = before.strip().upper().replace("G", "6")
                if proposal.isdigit() and int(proposal) in quad_allowed:
                    after = proposal
                    out.at[index, column] = after
                    _add_trace(trace, original_row, column, raw, before, after, "correct", "detritus_quad_G_to_6_closed_series",
                               evidence_ids, field=field, allowed=sorted(quad_allowed))
                else:
                    _add_trace(trace, original_row, column, raw, before, before, "abstain", "detritus_quad_not_unique_in_closed_series",
                               evidence_ids, field=field, allowed=sorted(quad_allowed))
                continue
            if role in ("int", "decimal", "int_expression"):
                if not _typed_role_verified(column, field, role, info, cell, trace_context):
                    _add_trace(trace, original_row, column, raw, before, before, "abstain",
                               "typed_rule_requires_verified_physical_column", evidence_ids,
                               field=field, role=role)
                    continue
                value = before.strip()
                if not value and raw.strip() and not cell_info.get("empty") and raw.strip() not in DASHES and raw.strip() != ".":
                    value = raw.strip()
                if not geometry_ok or cell_info.get("empty") or cell.get("frame_only_blank") is True:
                    if value and value not in DASHES and value != "." and not _value_valid_for_cell(value, role, column, survey):
                        _add_trace(trace, original_row, column, raw, before, before, "abstain", "typed_correction_requires_nonblank_cell_geometry",
                                   evidence_ids, field=field, role=role)
                    continue
                if value and value not in DASHES and value != "." and not _value_valid_for_cell(value, role, column, survey):
                    if (survey == "QUAD" and normalize_label(column).startswith("SIZE")
                            and raw.strip().casefold() == "b"):
                        min_confidence = float(trace_context.get("alternative_min_confidence", .25))
                        saved_alternatives = [source for source in sources
                                              if source.get("source") == "saved_alternative"
                                              and source["confidence"] >= min_confidence]
                        explicit_six = bool(saved_alternatives) and all(
                            source["value"].strip() == "6" for source in saved_alternatives
                        )
                        if not explicit_six:
                            _add_trace(trace, original_row, column, raw, before, before, "abstain",
                                       "quad_size_b_to_6_requires_unique_same_field_six_alternative", evidence_ids,
                                       field=field, role=role,
                                       physical_header=_grid_header(cell_info.get("grid"), cell.get("col")),
                                       saved_alternatives=[{"value": source["value"],
                                                            "confidence": source["confidence"]}
                                                           for source in saved_alternatives],
                                       minimum_confidence=min_confidence)
                            continue
                    alternatives = []
                    maps = (trace_context.get("field_ocr_maps") or {}).get(field) or (trace_context.get("field_ocr_maps") or {}).get(column) or {}
                    family_maps = {
                        "FROND_DENSITY": {"DISTANCE_M": {"O": "0", "o": "0", "S": "5"},
                                           "DISTANCE": {"O": "0", "o": "0", "S": "5"},
                                           "SFC_LONG": {"O": "0", "o": "0", "S": "5"},
                                           "MEAN_F": {"O": "0", "o": "0", "S": "5"},
                                           "DEPTH": {"O": "0", "o": "0", "S": "5"}},
                        "FROND_LOSS": {"NEW": {"S": "5", "O": "0", "o": "0"},
                                       "F_1M": {"S": "5", "O": "0", "o": "0"}},
                    }
                    maps = maps or family_maps.get(survey, {}).get(normalize_label(column), {}) or family_maps.get(survey, {}).get(field, {})
                    for source in sources:
                        if source["confidence"] < float(trace_context.get("alternative_min_confidence", .25)):
                            continue
                        candidate = source["value"].strip()
                        if _value_valid_for_cell(candidate, role, column, survey):
                            alternatives.append(candidate)
                        elif maps and (candidate := _typed_candidate(candidate, role, maps)) is not None:
                            alternatives.append(candidate)
                    if len(set(alternatives)) == 1:
                        after = alternatives[0]
                        out.at[index, column] = after
                        _add_trace(trace, original_row, column, raw, before, after, "correct", "typed_unique_original_alternative",
                                   evidence_ids, field=field, role=role, alternatives=sorted(set(alternatives)))
                        continue
                    if maps:
                        proposal = value
                        for old_char, new_char in maps.items():
                            proposal = proposal.replace(old_char, new_char)
                        if proposal != value and _value_valid_for_cell(proposal, role, column, survey):
                            after = proposal
                            out.at[index, column] = after
                            _add_trace(trace, original_row, column, raw, before, after, "correct", "typed_survey_optical_map",
                                       evidence_ids, field=field, role=role, character_map=maps)
                            continue
                    _add_trace(trace, original_row, column, raw, before, before, "abstain", "typed_value_unresolved_preserve_raw",
                               evidence_ids, field=field, role=role, alternatives=sorted(set(alternatives)))
                elif not value and not cell_info.get("empty"):
                    maps = (trace_context.get("field_ocr_maps") or {}).get(field) or (trace_context.get("field_ocr_maps") or {}).get(column) or {}
                    family_maps = {
                        "FROND_DENSITY": {"DISTANCE_M": {"O": "0", "o": "0", "S": "5"},
                                           "DISTANCE": {"O": "0", "o": "0", "S": "5"},
                                           "SFC_LONG": {"O": "0", "o": "0", "S": "5"},
                                           "MEAN_F": {"O": "0", "o": "0", "S": "5"},
                                           "DEPTH": {"O": "0", "o": "0", "S": "5"}},
                        "FROND_LOSS": {"NEW": {"S": "5", "O": "0", "o": "0"},
                                       "F_1M": {"S": "5", "O": "0", "o": "0"}},
                    }
                    maps = maps or family_maps.get(survey, {}).get(normalize_label(column), {}) or family_maps.get(survey, {}).get(field, {})
                    candidates = set()
                    for source in sources:
                        if source["confidence"] < float(trace_context.get("alternative_min_confidence", .25)):
                            continue
                        candidate = source["value"].strip()
                        if _value_valid_for_cell(candidate, role, column, survey):
                            candidates.add(candidate)
                        elif maps and (candidate := _typed_candidate(candidate, role, maps)) is not None:
                            candidates.add(candidate)
                    if len(candidates) == 1:
                        after = next(iter(candidates))
                        out.at[index, column] = after
                        _add_trace(trace, original_row, column, raw, before, after, "correct", "typed_unique_original_alternative_from_blank",
                                   evidence_ids, field=field, role=role, alternatives=sorted(candidates))
                    elif candidates:
                        _add_trace(trace, original_row, column, raw, before, before, "abstain", "typed_blank_alternatives_ambiguous",
                                   evidence_ids, field=field, role=role, alternatives=sorted(candidates))
                continue
            if role == "identifier" or field in ("PLANT", "PLANT_TAG", "OLD_TAG", "NEW_TAG"):
                if not geometry_ok or cell_info.get("empty") or cell.get("frame_only_blank") is True:
                    continue
                if re.fullmatch(r"[A-Za-z]{2,5}\s*\d{2,5}", before.strip()):
                    continue
                pattern = _identifier_profile(field, trace_context, catalog_rules)
                proposal = _identifier_suffix(before, pattern)
                if proposal and proposal != before:
                    after = proposal
                    out.at[index, column] = after
                    _add_trace(trace, original_row, column, raw, before, after, "correct", "open_identifier_numeric_suffix_S_to_5",
                               evidence_ids, field=field, suffix_length=len(re.sub(r"\D", "", proposal)))
                elif before.strip():
                    _add_trace(trace, original_row, column, raw, before, before, "abstain", "open_identifier_pattern_unresolved",
                               evidence_ids, field=field)
                continue
            if field == "LOCATION":
                if not geometry_ok or cell_info.get("empty") or cell.get("frame_only_blank") is True:
                    continue
                proposal = _location_correction(before, field, trace_context)
                if proposal and proposal != before:
                    after = proposal
                    out.at[index, column] = after
                    _add_trace(trace, original_row, column, raw, before, after, "correct", "verified_location_three_slot_grammar",
                               evidence_ids, field=field)
                elif before.strip() and (trace_context.get("layout_rules") or {}).get(field):
                    _add_trace(trace, original_row, column, raw, before, before, "abstain", "location_layout_not_unambiguous",
                               evidence_ids, field=field)
    marks = mark_decisions(out, field_report, cells, trace_context, arrow_inputs, reuse_marks)
    _protect_short_dash_marks(marks, short_dash_candidates)
    _apply_frond_loss_location_slots(out, frame, field_report, cell_lookup, trace_context, marks, trace)
    _veto_cryptic_head_by_isolated_side_glyph(
        out, frame, field_report, cell_lookup, trace_context, arrow_inputs, marks, trace
    )
    suppress_marks = set()
    for decision in marks:
        index = decision["frame_index"]
        key = (decision["id"]["page"], decision["id"]["table"], decision["id"]["row"], decision["id"]["column"])
        action = decision.get("action", "keep")
        before = string_value(out.at[index, key[3]])
        raw = string_value(frame.at[index, key[3]])
        pending_index = pending_frond_index_prefixes.get(key)
        if pending_index:
            decision["applied"] = False
            decision["application_reason"] = "frond_density_index_prefix_recovery_precedes_image_mark"
            decision["overridden_by"] = "frond_density_printed_index_prefix_recovered"
            pending_index["mark_decision"] = {
                "mark_class": decision.get("mark_class"),
                "action": action,
                "corrected": decision.get("corrected"),
                "reason": decision.get("reason"),
                "evidence_ids": decision.get("evidence_ids", []),
            }
            continue
        cell_info = cell_lookup.get(key, {})
        cell = cell_info.get("cell", {})
        links_before = _loads_json(out.at[index, "_filled_from"]) if "_filled_from" in out.columns else {}
        link_before = links_before.get(key[3])
        direct_reads = {string_value(cell.get(name)).strip()
                        for name in ("text_before_arrow", "text_page", "text_cell")
                        if string_value(cell.get(name)).strip()}
        semantic_field = decision.get("field", _field(key[3], field_report.get(key[3], {}), survey))
        arrow_proposal = string_value(decision.get("corrected", ""))
        direct_species_arrow_conflict = bool(
            survey == "CRYPTIC_FISH" and semantic_field in {"SPECIES", "SP_CODE"}
            and decision.get("mark_class") == "arrow" and action == "correct"
            and len(raw.strip()) >= 3 and len(re.findall(r"[A-Za-z]", raw)) >= 2
            and raw.strip() in direct_reads and _geometry_valid(cell)
            and not cell_info.get("empty") and not cell.get("frame_only_blank")
        )
        if direct_species_arrow_conflict:
            out.at[index, key[3]] = raw
            if link_before is not None:
                _write_filled_from(out, index, key[3])
                suppress_marks.add(key)
            decision.update(corrected=raw, action="abstain", applied=False,
                            application_reason="direct_species_inscription_blocks_arrow_copy",
                            reason="direct_multicharacter_species_text_is_supported_in_this_cell")
            trace.append({"stage": "W8H", "id": decision["id"], "field": semantic_field,
                          "raw": raw, "before": before, "after": raw,
                          "proposed": arrow_proposal,
                          "action": "abstain", "rule": "cryptic_direct_species_text_blocks_arrow_copy",
                          "evidence": {"direct_reads": sorted(direct_reads),
                                       "mark_reason": decision.get("reason", ""),
                                       "evidence_ids": decision.get("evidence_ids", []),
                                       "source_id": decision.get("source_id"),
                                       "removed_link": link_before}})
            continue
        direct_arrow_overwrite = bool(
            decision.get("mark_class") == "arrow_overwrite" and action in {"keep", "correct"}
            and string_value(cell.get("text_before_arrow")).strip()
            and string_value(decision.get("corrected", "")).strip()
                == string_value(cell.get("text_before_arrow")).strip()
            and _geometry_valid(cell)
            and not cell_info.get("empty") and not cell.get("frame_only_blank")
        )
        if direct_arrow_overwrite:
            suppress_marks.add(key)
            if link_before is not None:
                _write_filled_from(out, index, key[3])
            trace.append({"stage": "W8H", "id": decision["id"], "field": semantic_field,
                          "raw": raw, "before": before, "after": before,
                          "action": "keep", "rule": "image_supported_direct_ink_suppresses_arrow_link",
                          "evidence": {"direct_reads": sorted(direct_reads),
                                       "mark_reason": decision.get("reason", ""),
                                       "evidence_ids": decision.get("evidence_ids", []),
                                       "removed_link": link_before}})
        nd_zero = _detritus_nd_zero_probe(frame.loc[index], out.loc[index], index, key[3],
                                          field_report, cell_lookup, trace_context, arrow_inputs)
        if nd_zero:
            decision.update(raw=string_value(frame.at[index, key[3]]), corrected="0", action="correct",
                            mark_class="written", reason=nd_zero["reason"],
                            evidence_ids=list(dict.fromkeys(decision.get("evidence_ids", [])
                                                            + nd_zero["evidence_ids"])),
                            nd_zero_evidence=nd_zero)
            action = "correct"
        after = string_value(decision.get("corrected", before))
        if action == "correct" and (after != before or decision.get("mark_class") == "arrow"):
            arrow_source_row = (_mark_source_row(decision, out, key[3])
                                if decision.get("mark_class") == "arrow" else None)
            if decision.get("mark_class") == "arrow" and arrow_source_row is None:
                decision["applied"] = False
                decision["application_reason"] = "arrow_correction_missing_source_row"
                trace.append({"stage": "W8H", "id": decision["id"], "field": semantic_field,
                              "raw": raw, "before": before, "after": before,
                              "proposed": after, "action": "abstain",
                              "rule": "image_arrow_correction_requires_source_row",
                              "evidence": {"evidence_ids": decision.get("evidence_ids", []),
                                           "arrow_path": decision.get("arrow_path", [])}})
                continue
            field_info = field_report.get(key[3], {})
            cell_info = cell_lookup.get(key, {})
            semantic_field = decision.get("field", _field(key[3], field_info, survey))
            role = _physical_role(key[3], _field(key[3], field_info, survey), trace_context)
            role = role or cell_info.get("role_override") or field_info.get("type", "text")
            if role in ("int", "decimal", "int_expression") and not _typed_role_verified(
                    key[3], semantic_field, role, field_info, cell_info.get("cell", {}), trace_context):
                decision["applied"] = False
                decision["application_reason"] = "physical_numeric_column_not_verified"
                trace.append({"stage": "W8H", "id": decision["id"], "field": semantic_field,
                              "raw": decision.get("raw", ""), "before": before, "after": before,
                              "proposed": after, "action": "abstain",
                              "rule": "image_mark_requires_verified_physical_column",
                              "evidence": decision.get("evidence_ids", []), "role": role})
                continue
            if not _mark_value_valid(after, semantic_field, role,
                                     decision.get("mark_class", ""), out.loc[index], trace_context, key[3]):
                decision["applied"] = False
                decision["application_reason"] = "proposed_mark_value_failed_field_grammar"
                trace.append({"stage": "W8H", "id": decision["id"], "field": decision["field"],
                              "raw": decision.get("raw", ""), "before": before, "after": before,
                              "proposed": after, "action": "abstain", "rule": "image_mark_rejected_by_field_grammar",
                              "evidence": decision.get("evidence_ids", []),
                              "reason": "visually proposed value is not legal for this field"})
                continue
            out.at[index, key[3]] = after
            decision["applied"] = True
            decision["application_reason"] = (
                "arrow_source_link_applied_without_value_change"
                if after == before and decision.get("mark_class") == "arrow"
                else "field_grammar_accepted"
            )
            if decision.get("mark_class") == "arrow_overwrite":
                suppress_marks.add(key)
                _write_filled_from(out, index, key[3])
            elif decision.get("mark_class") == "arrow":
                _write_filled_from(out, index, key[3], arrow_source_row)
                decision["effective_source_row"] = arrow_source_row
        else:
            decision["applied"] = False
            decision.setdefault("application_reason", "no_effective_value_change")
        if action == "correct" and (after != before or decision.get("effective_source_row") is not None):
            trace.append({"stage": "W8_marks", "id": decision["id"], "field": decision["field"],
                          "raw": decision.get("raw", ""), "before": before, "after": after, "action": action,
                          "rule": "image_supported_arrow_link"
                          if after == before and decision.get("effective_source_row") is not None
                          else "image_supported_" + string_value(decision.get("mark_class", "mark")),
                          "evidence": decision.get("evidence_ids", []), "reason": decision.get("reason", ""),
                          "mark_class": decision.get("mark_class"), "source_id": decision.get("source_id"),
                          "arrow_path": decision.get("arrow_path"), "stop_row": decision.get("stop_row"),
                          "effective_source_row": decision.get("effective_source_row"),
                          "link_before": link_before,
                          "link_after": _loads_json(out.at[index, "_filled_from"]).get(key[3])
                          if "_filled_from" in out.columns else None,
                          "arrow_reconciliation_suppressed": key in suppress_marks})
    for key, pending in pending_frond_index_prefixes.items():
        index = pending["frame_index"]
        column = key[3]
        before = string_value(out.at[index, column])
        if before != pending["before"]:
            trace.append({
                "stage": "W8H", "id": pending["id"], "field": pending["field"],
                "raw": pending["raw"], "before": before, "after": before,
                "action": "abstain", "rule": "frond_density_printed_index_prefix_not_recovered",
                "reason": "candidate_changed_before_index_prefix_application",
                "evidence": pending["decision"].get("evidence", {}),
                "mark_decision": pending.get("mark_decision"), "source_raw_preserved": True,
            })
            continue
        proposal = pending["proposal"]
        out.at[index, column] = proposal
        trace.append({
            "stage": "W8H", "id": pending["id"], "field": pending["field"],
            "raw": pending["raw"], "before": before, "after": proposal,
            "action": "correct", "rule": "frond_density_printed_index_prefix_recovered",
            "reason": pending["decision"].get("reason"),
            "evidence": pending["decision"].get("evidence", {}),
            "mark_decision": pending.get("mark_decision"), "source_raw_preserved": True,
        })
    _apply_field_code_helpers(out, frame, field_report, cell_lookup, trace_context, arrow_inputs, marks, trace,
                              suppress_reconciliation=suppress_marks)
    supported_weight_keys = _apply_detritus_weight_rules(
        out, frame, field_report, cell_lookup, trace_context, marks, trace
    )
    _apply_combined_transect_side(out, frame, field_report, cell_lookup, survey, trace)
    suppressed_reconciliation.update(suppress_marks)
    lookup = {(string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row"))): index
              for index, row in out.iterrows()}
    for index, row in out.iterrows():
        filled_from = _loads_json(row.get("_filled_from", ""))
        for column, source in filled_from.items():
            key = (string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row")), column)
            if key in suppressed_reconciliation:
                trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1], "row": key[2], "column": column},
                              "action": "suppressed", "rule": "image_supported_arrow_overwrite",
                              "evidence": [f"source-row:{source}"], "reason": "direct cell ink was positively distinguished from the arrow shaft"})
                continue
            source_index = lookup.get((string_value(row.get("_page")), string_value(row.get("_table")), string_value(source)))
            if source_index is None or column not in out:
                continue
            before = string_value(out.at[index, column])
            after = string_value(out.at[source_index, column])
            field_info = field_report.get(column, {})
            field = _field(column, field_info, survey)
            role = _physical_role(column, field, trace_context) or field_info.get("type") or "text"
            source_key = (key[0], key[1], string_value(source), column)
            source_cell = (cell_lookup.get(source_key) or {}).get("cell", {})
            target_cell = (cell_lookup.get(key) or {}).get("cell", {})
            physical_verified = (_geometry_valid(source_cell) and _geometry_valid(target_cell)
                                 and source_cell.get("col") is not None
                                 and source_cell.get("col") == target_cell.get("col"))
            if role in ("int", "decimal", "int_expression"):
                physical_verified = physical_verified and _typed_role_verified(
                    column, field, role, field_info, source_cell, trace_context
                ) and _typed_role_verified(column, field, role, field_info, target_cell, trace_context)
            if not physical_verified:
                trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1], "row": key[2],
                              "column": column, "physical_col": target_cell.get("col")},
                              "field": field, "raw": string_value(frame.at[index, column]), "before": before,
                              "after": before, "action": "abstain",
                              "rule": "arrow_validation_requires_verified_physical_column",
                              "evidence": [f"source-row:{source}"], "arrow_link_preserved": True,
                              "source_physical_col": source_cell.get("col"),
                              "target_physical_col": target_cell.get("col")})
                continue
            source_original = string_value(frame.at[source_index, column])
            source_valid = (_hard_value_valid(after, field, role, row, trace_context,
                                              allow_dash=True, column=column)
                            or source_key in supported_weight_keys)
            source_unreliable = bool(source_original.strip() and (
                not source_valid
                or not after.strip() and not _hard_value_valid(
                    source_original, field, role, frame.loc[source_index], trace_context,
                    allow_dash=True, column=column)))
            if source_unreliable:
                child_valid = bool(before.strip()) and (
                    _hard_value_valid(before, field, role, row, trace_context,
                                      allow_dash=True, column=column)
                    or key in supported_weight_keys
                )
                direct_readings = {string_value(target_cell.get(name)).strip()
                                   for name in ("text_page", "text_cell", "text_before_arrow")
                                   if string_value(target_cell.get(name)).strip()}
                child_directly_supported = target_cell.get("filled_by") != "arrow" and before in direct_readings
                keep_child = child_valid and child_directly_supported and before != source_original
                if not keep_child:
                    out.at[index, column] = ""
                trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1], "row": key[2],
                              "column": column, "physical_col": (cell_lookup.get(key) or {}).get("cell", {}).get("col")},
                              "field": field, "raw": string_value(frame.at[index, column]), "before": before,
                              "after": string_value(out.at[index, column]), "action": "abstain",
                              "rule": "unreliable_arrow_source_preserve_link_keep_valid_child" if keep_child
                              else "withheld_unreliable_arrow_source_preserve_link",
                              "evidence": [f"source-row:{source}"], "source_raw": source_original,
                              "source_candidate": after, "source_unreliable": True,
                              "arrow_link_preserved": True, "child_value_valid": child_valid,
                              "child_value_direct_support": child_directly_supported,
                              "proposed": after, "role": role})
                continue
            out.at[index, column] = after
            if before != after:
                trace.append({"stage": "W8H", "id": {"page": key[0], "table": key[1], "row": key[2], "column": column},
                              "field": column, "raw": string_value(frame.at[index, column]), "before": before, "after": after,
                              "action": "correct", "rule": "reconcile_hard_corrected_arrow_source",
                              "evidence": [f"source-row:{source}"]})
    if survey == "FROND_DENSITY":
        from .frond_paths import detect_frond_paths
        path_events = detect_frond_paths(frame=frame, candidate=out, field_report=field_report,
                                         cells=cell_lookup, context=trace_context,
                                         arrow_inputs=arrow_inputs, marks=marks)
        _apply_field_path_events(out, frame, field_report, cell_lookup, trace_context,
                                 marks, path_events, supported_weight_keys, trace)
    elif survey == "DETRITUS":
        from .detritus_paths import detect_detritus_paths
        path_events = detect_detritus_paths(frame=frame, candidate=out, field_report=field_report,
                                            cells=cell_lookup, context=trace_context,
                                            arrow_inputs=arrow_inputs, marks=marks)
        _apply_field_path_events(out, frame, field_report, cell_lookup, trace_context,
                                 marks, path_events, supported_weight_keys, trace)
    _apply_cryptic_streaks(out, field_report, cell_lookup, trace_context, marks, trace)
    arrow_sources = set()
    for _, child in out.iterrows():
        page = string_value(child.get("_page"))
        table = string_value(child.get("_table"))
        for column, source in _loads_json(child.get("_filled_from", "")).items():
            arrow_sources.add((page, table, string_value(source), column))
    for index, row in out.iterrows():
        for column, info in field_report.items():
            key = (string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row")), column)
            cell = (cell_lookup.get(key) or {}).get("cell", {})
            field = _field(column, info, survey)
            value = string_value(out.at[index, column])
            if not value.strip() or value.strip() in DASHES or value.strip() == ".":
                continue
            role = _physical_role(column, field, trace_context) or info.get("type") or "text"
            verified_numeric = _typed_role_verified(column, field, role, info, cell, trace_context)
            invalid_numeric = (verified_numeric and role in ("int", "decimal", "int_expression")
                               and not _value_valid_for_cell(value, role, column, survey)
                               and key not in supported_weight_keys)
            invalid_date = role == "date" and _geometry_valid(cell) and strict_date(value) is None
            if invalid_numeric or invalid_date:
                out.at[index, column] = ""
                if invalid_date:
                    rule = "post_date_field_grammar_abstention"
                else:
                    rule = "post_arrow_typed_field_grammar_abstention"
                _add_review_trace(trace, {"page": key[0], "table": key[1], "row": key[2],
                                          "column": column, "physical_col": cell.get("col")},
                                  field, string_value(frame.at[index, column]), value, rule,
                                  [f"grid:{key[0]}/{key[1]}:row{key[2]}:col{cell.get('col', '')}"],
                                  role=role, source_unreliable=True, arrow_source_anchor=key in arrow_sources)
                continue
            allowed = None
            if field == "SITE":
                row_allowed = _row_constraints(row, field, trace_context)
                allowed = row_allowed if row_allowed is not None else site_vocab
                if row_allowed is None and not site_vocab:
                    continue
                pieces = [item.strip().upper() for item in value.split("/")]
                valid = bool(pieces) and all(item in allowed for item in pieces)
                rule = "post_arrow_row_site_authority_abstention"
            elif field == "SIDE" and side_allowed:
                allowed = side_vocab
                valid = value.strip().upper() in allowed
                rule = "post_arrow_closed_NS_abstention"
            elif survey == "CRYPTIC_FISH" and normalize_label(column) == "SIDE_1_0":
                allowed = {"I", "O", "1", "0"}
                valid = value.strip().upper() in allowed
                rule = "post_arrow_cryptic_I_O_literal_abstention"
            else:
                continue
            if not valid:
                out.at[index, column] = ""
                _add_review_trace(trace, {"page": key[0], "table": key[1], "row": key[2],
                                          "column": column, "physical_col": cell.get("col")},
                                  field, string_value(frame.at[index, column]), value, rule,
                                  [f"grid:{key[0]}/{key[1]}:row{key[2]}", f"allowed:{sorted(allowed)}"])
    _restore_review_values(out, frame, cell_lookup, marks, trace)
    _sync_filled_fields(out)
    return out, trace, marks

