import difflib

import json

import re

from collections import defaultdict

from pathlib import Path

import cv2

import numpy as np

import yaml

from . import current_recognition_policies as recognition_policies

from . import current_survey_policies as survey_policies

from .current_ink import ink_evidence

PACKAGE = Path(__file__).resolve().parent


ALIASES = {"F_1M": "Fronds_1m", "F_SFC": "Fronds_SFC", "SFC_LONG": "SFC_LENGTH",
           "MEAN_F": "MEAN_FROND", "DIST": "DISTANCE"}


def string_value(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def norm_label(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text).upper()).strip("_")


def profile_for(column, profiles):
    if column in profiles:
        return profiles[column], column
    matches = difflib.get_close_matches(column, list(profiles), n=1, cutoff=0.8)
    return (profiles[matches[0]], matches[0]) if matches else (None, None)


def field_role(field, profile):
    normalized = norm_label(field)
    if normalized == "DATE":
        return "date"
    if normalized in ("PLANT", "PLANT_TAG", "TAG", "OLD_TAG", "NEW_TAG"):
        return "identifier"
    if normalized in ("SITE", "SIDE", "SP_CODE", "C_P_T", "DIR1", "DIR2"):
        return "code"
    if normalized == "COUNT" or normalized.endswith("_COUNT"):
        return "int"
    if normalized == "SIZE" or normalized.endswith("_SIZE"):
        return "decimal"
    role = (profile or {}).get("type", "text")
    return role if role in ("int", "decimal", "code", "date") else "text"


def missing_mark(image, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    crop = image[max(0, y1):y2, max(0, x1):x2]
    if not crop.size or min(crop.shape[:2]) < 7:
        return False
    evidence = survey_policies.strokes(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop)
    shape = evidence["shape"]
    height, width = crop.shape[:2]
    if not evidence["isolated_horizontal_mark"] or not shape:
        return False
    sx = x1 + shape["x_center_fraction"] * width
    sy = y1 + shape["y_center_fraction"] * height
    left = max(0, int(x1 - width * .8))
    top = max(0, int(sy - height * .18))
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    strip = gray[top:min(gray.shape[0], int(sy + height * .18) + 1), left:min(gray.shape[1], int(x2 + width * .8))]
    mask = cv2.adaptiveThreshold(strip, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5)
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, max(12, int(width * .3)), minLineLength=int(width * .9), maxLineGap=8)
    crossing = False
    if lines is not None:
        for ax, ay, bx, by in lines.reshape(-1, 4):
            if abs(bx - ax) < width * .9 or abs(by - ay) > abs(bx - ax) * .25:
                continue
            if min(ax, bx) <= sx - left <= max(ax, bx):
                y_at = ay + (by - ay) * (sx - left - ax) / (bx - ax)
                if abs(y_at - (sy - top)) <= max(4, height * .1):
                    crossing = True
    evidence.update(continuation_checked=True, continues_across_cell=crossing)
    return survey_policies.confirmed_dash(evidence)


def _payload_key(key):
    if isinstance(key, tuple) and len(key) == 2:
        return str(key[0]), str(key[1])
    parts = str(key).replace("\\", "/").split("/")
    if len(parts) < 2:
        raise ValueError(f"Grid key must identify page and table: {key!r}")
    return parts[-2], parts[-1]


def _table_image(payload):
    image = payload.get("table_image")
    if image is not None:
        return image
    path = payload.get("table_path")
    return cv2.imread(str(path)) if path else None


def _profiles(context):
    profiles = context.get("profiles")
    if isinstance(profiles, dict):
        return profiles
    result = {}
    for field, values in (context.get("codebook") or {}).items():
        if isinstance(values, dict):
            vocabulary = {str(value): count for value, count in values.items()}
        else:
            vocabulary = {str(value): 1 for value in values}
        result[field] = {"vocab": vocabulary}
    return result


def _field_report(frame, context, profiles, config):
    saved_report = context.get("column_inference") or context.get("field_report")
    if saved_report:
        return {column: {"history_column": saved_report.get(column, {}).get("history_column"),
                         "type": saved_report.get(column, {}).get("type", "text"),
                         "type_source": saved_report.get(column, {}).get("type_source", "safe_frozen_context")}
                for column in frame.columns if not str(column).startswith("_")}
    headers = {norm_label(key): key for key in profiles}
    report = {}
    for column in [name for name in frame if not str(name).startswith("_")]:
        canonical = headers.get(norm_label(ALIASES.get(column, column) if config.get("evidence_routing") else column))
        if config.get("evidence_routing"):
            if re.fullmatch(r"COUNT(?:_\d+)?", column):
                canonical = "COUNT"
            if re.fullmatch(r"SIZE(?:_\d+)?", column):
                canonical = "SIZE"
        if not canonical:
            _, canonical = profile_for(column, profiles)
        profile = profiles.get(canonical, {})
        semantic = canonical or column
        report[column] = {"history_column": canonical, "type": field_role(semantic, profile),
                          "type_source": "same-survey source schema / recognized column name"}
    return report


def _policy_inputs(survey):
    frozen = json.loads((PACKAGE / "current_column_policy_catalog.json").read_text(encoding="utf-8"))

    def in_survey(rule):
        family = rule.get("survey_family") or re.sub(r"_\d{2}_20\d{2}$|_20\d{4}$", "", rule.get("document", "")).upper().replace("SBS_", "")
        return family == survey

    numeric_maps = [mapping for rule in frozen["numeric_rules"] if in_survey(rule) and rule["kind"] in ("integer", "decimal")
                    for mapping in rule["character_map"] if len(mapping["to"]) == 1 and mapping["to"][0].isdigit()]
    rules = {rule["field"]: rule for rule in frozen["column_rules"] if in_survey(rule)}
    return numeric_maps, rules


def prepare_cells(frame, grid_inputs, arrow_inputs, survey_codes):
    payloads = {_payload_key(key): value for key, value in grid_inputs.items()}
    arrows = {_payload_key(key): value for key, value in (arrow_inputs or {}).items()}
    cells = {}
    for (page, table), payload in payloads.items():
        grid = payload.get("grid", payload)
        header = grid.get("header_row", 0)
        names = {}
        fish_code_support = defaultdict(int)
        if survey_codes:
            for item in grid.get("cells", []):
                if item["row"] > header and item.get("text", "").upper() in survey_codes:
                    fish_code_support[item["col"]] += 1
        fish_code_col = max(fish_code_support, key=fish_code_support.get) if fish_code_support and max(fish_code_support.values()) >= 2 else None
        for cell in grid.get("cells", []):
            if cell["row"] == header:
                names[cell["col"]] = norm_label(cell.get("text", "")) or f"COL_{cell['col']}"
        seen = {}
        for column, name in names.items():
            seen[name] = seen.get(name, 0) + 1
            names[column] = name if seen[name] == 1 else name + "_" + str(seen[name])
        image = _table_image(payload)
        page_ocr = payload.get("ocr") or {}
        page_ocr_boxes = page_ocr.get("boxes", []) if isinstance(page_ocr, dict) else []
        page_legend_ocr = payload.get("page_ocr") or {}
        page_legend_ocr_boxes = page_legend_ocr.get("boxes", []) if isinstance(page_legend_ocr, dict) else []
        grid_layout = {"row_bounds": grid.get("row_bounds", []), "col_bounds": grid.get("col_bounds", []),
                       "header_row": header}
        arrow_data = arrows.get((page, table), payload.get("arrow_data", {}))
        arrow_runs = arrow_data.get("runs", []) if isinstance(arrow_data, dict) else arrow_data
        for cell in grid.get("cells", []):
            if cell["row"] <= header:
                continue
            column = names[cell["col"]]
            key = (page, table, str(cell["row"]), column)
            info = {"cell": cell, "table_image": image, "table_path": payload.get("table_path"), "field": column,
                    "page_ocr_boxes": page_ocr_boxes,
                    "page_legend_ocr_boxes": page_legend_ocr_boxes,
                    "page_legend_source": str(payload.get("page_ocr_path") or ""),
                    "grid_layout": grid_layout,
                    "grid": grid,
                    "source_arrow_overlap": any(run["col"] == cell["col"] and
                        min(cell["bbox"][3], run["y2"]) > max(cell["bbox"][1], run["y1"]) for run in arrow_runs)}
            if fish_code_col is not None:
                if cell["col"] == fish_code_col:
                    info.update(role_override="code", field_override="SP_CODE")
                elif cell["col"] > fish_code_col:
                    info.update(role_override="fish_entry")
            bbox = cell["bbox"]
            x1, y1, x2, y2 = map(int, bbox)
            crop = image[max(0, y1):y2, max(0, x1):x2] if image is not None else np.empty((0, 0), dtype=np.uint8)
            usable = bool(crop.size and min(crop.shape[:2]) >= 7)
            if usable:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                info["empty"] = bool(ink_evidence(gray)["empty_candidate"])
                info["dash"] = missing_mark(image, bbox)
            else:
                info["empty"] = False
                info["dash"] = False
            if not usable:
                info["invalid_or_too_narrow"] = True
            cells[key] = info
    return cells


def _json_dict(value):
    try:
        result = json.loads(string_value(value) or "{}")
        return result if isinstance(result, dict) else {}
    except json.JSONDecodeError:
        return {}


def apply_current_w8(frame, grid_inputs, arrow_inputs, context):
    config = yaml.safe_load((PACKAGE / "current_pipeline_config.yaml").read_text(encoding="utf-8"))
    survey = str(context.get("survey_family") or context.get("survey") or "").upper()
    profiles = _profiles(context)
    report = _field_report(frame, context, profiles, config)
    master, by_survey, _ = survey_policies.master_codes()
    catalog_survey = "FISH" if survey == "BENTHIC_FISH" else survey
    catalog_codes = by_survey.get(catalog_survey, set())
    if "SP_CODE" in profiles:
        profiles["SP_CODE"]["vocab"] = {value: 1 for value in set(profiles["SP_CODE"].get("vocab", {})) | catalog_codes}
    survey_codes = by_survey.get(catalog_survey, set())
    numeric_maps, rules = _policy_inputs(survey)
    cells = prepare_cells(frame, grid_inputs, arrow_inputs, catalog_codes if catalog_survey == "FISH" else set())
    out = frame.copy()
    audit = []
    for index, row in out.iterrows():
        confidences = _json_dict(row.get("_confs", ""))
        for column, info in report.items():
            key = (string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row")), column)
            cell_info = cells.get(key)
            cell = (cell_info or {}).get("cell", {})
            before = string_value(row[column])
            field = (cell_info or {}).get("field_override") or info["history_column"] or column
            role = (cell_info or {}).get("role_override") or info["type"]
            profile = profiles.get(field, {})
            if role == "date":
                value, rule, flag = recognition_policies.dates(before)
            elif role in ("int", "decimal"):
                value, rule, flag = recognition_policies.scalar_grammar(before, role, confidences.get(column, 0), config)
            elif role == "code":
                value, rule, flag = recognition_policies.codes(before, field, profile)
            else:
                value, rule, flag = before, "preserve_identifier_or_text", None
            if role in ("code", "int", "decimal"):
                alternatives = [cell.get(key, "") for key in ("text_page", "text_cell")] if cell and config.get("evidence_routing") else []
                value, status = survey_policies.compile_value(
                    {"field": field, "raw": before, "current": value, "role": role}, None, profiles, [], master,
                    survey_codes, False, numeric_maps, alternatives)
                rule += ";" + status
            if cell_info and cell_info["empty"] and not cell.get("filled_by"):
                value = ""
                rule += ";established_empty_gate"
            out.at[index, column] = value
            if before != value or flag:
                audit.append({"W": "W8", "page": key[0], "table": key[1], "row": key[2], "column": column,
                              "before": before, "after": value, "rule": rule, "flag": flag})
    tag_support = defaultdict(lambda: defaultdict(set))
    side_pages = defaultdict(dict)
    for _, row in out.iterrows():
        for column, info in report.items():
            field = info["history_column"] or column
            value = string_value(row[column])
            key = (string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row")), column)
            cell_info = cells.get(key)
            cell = (cell_info or {}).get("cell", {})
            if field == "PLANT" and "PLANT" in rules:
                for prefix in rules["PLANT"]["identifier_prefixes"]:
                    if re.fullmatch(re.escape(prefix) + r"\s*\d+", value, re.I):
                        tag_support[key[0]][prefix].add(value)
            if field == "SIDE":
                transect = next((string_value(row[column_name]) for column_name, column_info in report.items()
                                 if column_info["history_column"] == "TRANSECT"), "")
                side_pages[(key[0], key[1])][key] = {
                    "value": value,
                    "transect": transect,
                    "empty_crop": bool(cell_info and (cell_info["empty"] or (value == "1" and not cell.get("text_page")))),
                    "protected_symbol": bool(cell.get("filled_by") or (cell_info and cell_info["source_arrow_overlap"])),
                }
    side_changes = {}
    if "SIDE" in rules:
        for group_values in side_pages.values():
            side_changes.update(survey_policies.direction(
                {key: value["value"] for key, value in group_values.items()},
                [(key, value) for key, value in group_values.items()], rules["SIDE"]))
    for index, row in out.iterrows():
        for column, info in report.items():
            field = info["history_column"] or column
            before = string_value(row[column])
            value, why = before, "keep"
            key = (string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row")), column)
            cell_info = cells.get(key)
            cell = (cell_info or {}).get("cell", {})
            if field == "PLANT" and "PLANT" in rules:
                value, why = survey_policies.tag(before, rules["PLANT"],
                    {name: items for name, items in tag_support[key[0]].items() if len(items) >= 2})
            if field == "SIDE" and key in side_changes:
                value, why = side_changes[key]
            if field in ("SITE", "SP_CODE") and rules.get("CODE_COLUMNS", {}).get("code_scope") == "survey_authority" and before:
                allowed = catalog_codes | set(profiles.get(field, {}).get("vocab", {})) if field == "SP_CODE" else set(profiles.get(field, {}).get("vocab", {}))
                if before.casefold() not in {item.casefold() for item in allowed}:
                    candidates = {item for item in allowed if survey_policies.one_edit(before.casefold(), item.casefold())}
                    if len(candidates) == 1:
                        value, why = next(iter(candidates)), "unique_same_survey_code_candidate"
            if cell_info and cell_info["dash"] and info["type"] not in ("date", "text", "identifier") and field not in ("SITE", "SP_CODE", "SIDE") and rules.get("DASH_COLUMNS", {}).get("dash_policy") == "horizontal_stroke":
                value, why = "-", "established_visual_missing_mark"
            out.at[index, column] = value
            if value != before:
                audit.append({"W": "W8", "page": key[0], "table": key[1], "row": key[2], "column": column,
                              "before": before, "after": value, "rule": why})
    lookup = {(string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row"))): index
              for index, row in out.iterrows()}
    for index, row in out.iterrows():
        for column, source in _json_dict(row.get("_filled_from", "")).items():
            source_index = lookup.get((string_value(row.get("_page")), string_value(row.get("_table")), string_value(source)))
            if source_index is not None and column in out:
                before = out.at[index, column]
                out.at[index, column] = out.at[source_index, column]
                if before != out.at[index, column]:
                    audit.append({"W": "W8", "page": string_value(row.get("_page")), "table": string_value(row.get("_table")),
                                  "row": string_value(row.get("_row")), "column": column, "before": before,
                                  "after": out.at[index, column], "rule": "reconcile_corrected_arrow_source"})
    return out, audit, report, cells, profiles, rules

