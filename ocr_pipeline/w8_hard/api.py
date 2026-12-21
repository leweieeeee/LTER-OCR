import json

from .engine import apply_current_w8, string_value

from .hard_rules import apply_hard_rules, mark_decisions

ALLOWED_CONTEXT_KEYS = {
    "schema_version", "survey_family", "survey", "schema_header", "field_roles", "codebook", "field_vocab",
    "allowed_values", "column_inference", "field_report", "profiles", "column_aliases", "row_allowed_values",
    "site_by_row", "row_constraints", "date_index_layout", "layout_rules", "identifier_patterns", "field_ocr_maps",
    "decimal_separator_fields", "dash_eligible", "alternative_min_confidence", "verified_layouts",
    "reference_split_status", "safe_prior_source_ids", "context_evidence_ids", "source_hashes",
}


FORBIDDEN_CONTEXT_KEYS = {"ground_truth", "reference_values", "labels", "evaluation_labels", "target_csv", "current_csv",
                          "answers", "manual_truth", "benchmark_truth"}


def _safe_context(context):
    forbidden = FORBIDDEN_CONTEXT_KEYS & set(context)
    unknown = set(context) - ALLOWED_CONTEXT_KEYS
    if forbidden:
        raise ValueError(f"Safe W8 context contains forbidden label keys: {sorted(forbidden)}")
    if unknown:
        raise ValueError(f"Safe W8 context contains unapproved keys: {sorted(unknown)}")
    return context


def _cell_key(row, column):
    return (string_value(row.get("_page")), string_value(row.get("_table")), string_value(row.get("_row")), column)


def _filled_link(row, column):
    try:
        value = json.loads(string_value(row.get("_filled_from", "")) or "{}")
    except json.JSONDecodeError:
        return {"parse_error": True}
    source = value.get(column) if isinstance(value, dict) else None
    if source is None:
        return None
    return {"page": string_value(row.get("_page")), "table": string_value(row.get("_table")),
            "row": string_value(source), "column": column}


def _audit_index(entries, cells):
    indexed = {}
    for entry in entries:
        record_id = entry.get("id") or {}
        key = (string_value(record_id.get("page")), string_value(record_id.get("table")),
               string_value(record_id.get("row")), string_value(record_id.get("column")))
        physical = (cells.get(key) or {}).get("cell", {}).get("col")
        entry = dict(entry)
        entry["id"] = {**record_id, "physical_col": physical}
        indexed.setdefault(key, []).append(entry)
    return indexed


def _review_flag(events, candidate):
    rules = []
    for event in events:
        if (event.get("action") == "review" and event.get("review") is True
                and event.get("raw") == candidate and event.get("after") == candidate):
            rule = event.get("rule")
            if rule and rule not in rules:
                rules.append(rule)
    return {"raw": candidate, "rules": rules} if rules else None


def process(records_df, *, grid_inputs, arrow_inputs, context, mode="hard"):
    if mode not in ("control", "hard"):
        raise ValueError("mode must be 'control' or 'hard'")
    context = _safe_context(dict(context))
    raw = records_df.copy()
    control, control_audit, field_report, cells, profiles, rules = apply_current_w8(raw, grid_inputs, arrow_inputs, context)
    control_marks = mark_decisions(control, field_report, cells, context, arrow_inputs)
    for decision in control_marks:
        decision["applied"] = False
        decision["application_reason"] = "control_w8_mark_proposal_only"
    hard_trace = []
    if mode == "hard":
        candidate, hard_trace, candidate_marks = apply_hard_rules(
            raw, control, field_report, cells, context, rules, arrow_inputs, reuse_marks=control_marks)
    else:
        candidate = control.copy()
        candidate_marks = [dict(item) for item in control_marks]
    control_index = _audit_index(control_audit, cells)
    hard_index = _audit_index(hard_trace, cells)
    control_mark_index = _audit_index(control_marks, cells)
    candidate_mark_index = _audit_index(candidate_marks, cells)
    trace = []
    for index, row in raw.iterrows():
        for column in field_report:
            key = _cell_key(row, column)
            cell = (cells.get(key) or {}).get("cell", {})
            hard_events = hard_index.get(key, [])
            suppressed = any(event.get("action") == "suppressed" and event.get("rule") == "image_supported_arrow_overwrite"
                             for event in hard_events)
            cell_state = {name: cell.get(name) for name in
                          ("text_before_arrow", "unresolved_arrow", "frame_only_blank", "filled_by", "filled_from_row")
                          if name in cell}
            record_id = {"page": key[0], "table": key[1], "row": key[2], "column": column,
                         "physical_col": cell.get("col")}
            entry = {
                "id": record_id,
                "raw": string_value(row.get(column)),
                "control": string_value(control.at[index, column]),
                "candidate": string_value(candidate.at[index, column]),
                "control_w8": control_index.get(key, []),
                "hard_rules": hard_events,
                "marks": {"control": control_mark_index.get(key, []), "candidate": candidate_mark_index.get(key, [])},
                "arrow_link": {"original": _filled_link(row, column),
                               "control_effective": _filled_link(control.loc[index], column),
                               "candidate_effective": _filled_link(candidate.loc[index], column),
                               "reconciliation_suppressed": suppressed, "cell_state": cell_state},
            }
            review = _review_flag(hard_events, entry["candidate"])
            if review:
                entry["w8_review"] = review
            trace.append(entry)
    return {"control": control, "candidate": candidate, "trace": trace,
            "control_audit": control_audit, "hard_audit": hard_trace,
            "mode": mode, "rows": len(raw), "cells": len(trace),
            "ground_truth_csv_read": False, "evaluation_labels_read": False, "model_called": False}

