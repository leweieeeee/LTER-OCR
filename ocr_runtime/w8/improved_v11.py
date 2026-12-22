import re

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

from .improved_v10 import apply_improved_v10

from .physical_strokes_v11 import apply_physical_strokes

def retain_unverified_suffixes(frame, trace):
    output, changes = frame.copy(), []
    for item in trace:
        if (item.get("rule") != "supported_header_substrate_code" or
                (item.get("evidence") or {}).get("index") or not re.fullmatch(r"[A-Z]-\d{3,}", item["after"])):
            continue
        rows = output[(output["_page"] == item["page"]) & (output["_table"] == item["table"]) &
                      (output["_row"].astype(int) == int(item["row"]))]
        field = item["column"]
        if len(rows) != 1 or field in _links(rows.iloc[0]) or string_value(rows.iloc[0][field]).strip() != item["after"]:
            continue
        output.at[rows.index[0], field] = item["before"]
        changes.append({"page": item["page"], "table": item["table"], "row": item["row"], "column": field,
                        "physical_col": item["physical_col"], "before": item["after"], "after": item["before"],
                        "rule": "retain_unverified_long_substrate_suffix", "evidence": item["evidence"]})
    _carry_links(frame, output, changes)
    return output, changes


def apply_improved_v11(records, current, grids, context):
    output, trace = apply_improved_v10(records, current, grids, context)
    output, suffixes = retain_unverified_suffixes(output, trace)
    output, strokes = apply_physical_strokes(output, grids, context)
    return output, trace + suffixes + strokes

