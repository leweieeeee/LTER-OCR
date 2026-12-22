import math

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import adaptive_slash

def supported_zero(raw, slash, height):
    if not slash:
        return False
    angle = float(slash.get("slash_angle") or 0)
    width, glyph_height = (float(slash.get(k) or 0) for k in ("component_width", "component_height"))
    if min(width, glyph_height) <= 0 or not 115 <= angle <= 155:
        return False
    if float(slash.get("center_distance") or 0) > .12 * min(width, glyph_height):
        return False
    length_ratio = float(slash.get("slash_length") or 0) / math.hypot(width, glyph_height)
    if slash.get("method") == "core":
        return (float(slash.get("component_area") or 0) >= max(8, round(.004 * height * height)) and
                length_ratio >= .55)
    return (slash.get("method") == "loop" and bool(string_value(raw).strip()) and
            float(slash.get("loop_area_ratio") or 0) >= .10 and length_ratio >= .45)


def recover_supported_zeros(frame, grids, trace):
    from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

    output, changes = frame.copy(), []
    for item in trace:
        if item.get("rule") != "unsupported_zero_abstain":
            continue
        key = item["page"], item["table"]
        payload = grids.get(key)
        if not payload:
            continue
        field, row, col = item["column"], int(item["row"]), int(item["physical_col"])
        rows = output[(output["_page"] == key[0]) & (output["_table"] == key[1]) & (output["_row"].astype(int) == row)]
        if len(rows) != 1 or field not in output:
            continue
        index = rows.index[0]
        if string_value(output.at[index, field]).strip() or field in _links(output.loc[index]):
            continue
        cell = next((c for c in payload["grid"]["cells"] if (c["row"], c["col"]) == (row, col)), None)
        if not cell or not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow"):
            continue
        raw = string_value(cell.get("text")).strip()
        slash = adaptive_slash(payload["table_image"], cell["bbox"], True)
        height = float(cell["bbox"][3]) - float(cell["bbox"][1])
        if supported_zero(raw, slash, height):
            output.at[index, field] = "0"
            changes.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                            "before": "", "after": "0", "rule": "restore_scan_supported_zero",
                            "evidence": {"raw": raw, "slash": slash}})
    _carry_links(frame, output, changes)
    return output, changes

