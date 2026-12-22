import math

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.visual_arrows import _base_field

from . import improved_v1, improved_v2, improved_v3

def source_range(field, value, context):
    base = _base_field(field)
    if base not in {"PLOT", "TRANSECT", "QUAD", "STATION"} or not str(value).isdigit():
        return {"allowed": True, "reason": "no_integer_identifier_range"}
    profiles = context.get("profiles") or {}
    profile = profiles.get(field) or profiles.get(base) or {}
    if profile.get("type") != "int" or int(profile.get("n") or 0) < 20 or profile.get("max") is None:
        return {"allowed": True, "reason": "insufficient_survey_history"}
    maximum = float(profile["max"])
    limit = math.ceil(maximum + max(2, .5 * maximum))
    return {"allowed": int(value) <= limit, "reason": "survey_identifier_range", "value": value,
            "historical_max": maximum, "upper_limit": limit, "observations": int(profile["n"])}


def apply_improved_v4(records, current, grids, context):
    original_v1 = improved_v1._source_value
    original_v2 = improved_v2._direct_source
    original_v3 = improved_v3._direct_source

    def guarded_value(field, value, history):
        return source_range(field, value, history)["allowed"] and original_v1(field, value, history)

    def guarded_direct(field, base, cell, value, image, history):
        return source_range(field, value, history)["allowed"] and original_v2(field, base, cell, value, image, history)

    improved_v1._source_value = guarded_value
    improved_v2._direct_source = guarded_direct
    improved_v3._direct_source = guarded_direct
    try:
        output, trace = improved_v3.apply_improved_v3(records, current, grids, context)
    finally:
        improved_v1._source_value = original_v1
        improved_v2._direct_source = original_v2
        improved_v3._direct_source = original_v3
    for key, payload in grids.items():
        _, names = _column_names(payload["grid"])
        table = current[(current["_page"] == key[0]) & (current["_table"] == key[1])]
        for _, row in table.iterrows():
            for col, field in enumerate(names):
                if field not in row:
                    continue
                evidence = source_range(field, row[field], context)
                if not evidence["allowed"]:
                    trace.append({"page": key[0], "table": key[1], "row": int(row["_row"]), "column": field,
                                  "physical_col": col, "before": row[field], "after": row[field],
                                  "rule": "identifier_source_outside_survey_range", "evidence": evidence})
    return output, trace

