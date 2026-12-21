import re

from collections import Counter

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import adaptive_slash, cell_ink

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

from .improved_v1 import column_meaning, species_catalog

from .zero_marks_v6 import zero_rows

def apply_zero_marks(frame, grids):
    output, trace, evidence_by_table = frame.copy(), [], {}
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        counts, meanings = Counter(names), column_meaning(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        _, chosen = zero_rows(grid, image)
        evidence_by_table[key] = chosen
        for index, row in table.iterrows():
            r = int(row["_row"])
            for col, info in meanings.items():
                field = info["field"]
                if field not in output or counts[field] != 1 or field in _links(output.loc[index]):
                    continue
                cell = cells.get((r, col), {})
                if not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow"):
                    continue
                raw = string_value(cell.get("text")).strip()
                before = string_value(output.at[index, field]).strip()
                evidence = chosen.get((r, col))
                if not evidence and info["meaning"] in {"number", "size_count"} and raw == "0" and not before:
                    slash = adaptive_slash(image, cell["bbox"], True)
                    if slash and (slash.get("method") == "core" or slash.get("loop_area_ratio", 0) >= .10):
                        evidence = {"raw": raw, "loop": slash, "single_read_zero": True}
                if evidence and before in {"", raw, "0"} and before != "0":
                    output.at[index, field] = "0"
                    trace.append({"page": key[0], "table": key[1], "row": r, "column": field, "physical_col": col,
                                  "before": before, "after": "0", "rule": "slashed_zero_from_marks", "evidence": evidence})
    _carry_links(frame, output, trace)
    return output, trace, evidence_by_table


def direct_repeat_source(info, cell, value, image, zero_evidence):
    if not value or not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow"):
        return False
    if cell_ink(image, cell["bbox"]) is None:
        return False
    raw = string_value(cell.get("text")).strip()
    if value == "0" and zero_evidence:
        return True
    if raw.casefold() != value.casefold() or float(cell.get("conf") or 0) < .70:
        return False
    meaning = info["meaning"]
    if meaning in {"number", "size_count"}:
        return bool(re.fullmatch(r"\d+(?:\.\d+)?(?:[-–]\d+(?:\.\d+)?)?(?:\(\d+(?:\.\d+)?\))?", value))
    if meaning == "species_code":
        return value.casefold() in species_catalog()
    return False

