import re

from collections import Counter

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import cell_ink

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

def size_dash(cell):
    return any(string_value(cell.get("text_" + reader)).strip() in {"-", "–", "—"} and
               float(cell.get("conf_" + reader) or 0) >= .70 for reader in ("page", "cell", "row"))


def apply_literal_counts(frame, grids):
    output, trace = frame.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows, counts = {int(row["_row"]): index for index, row in table.iterrows()}, Counter(names)
        candidates, anchors = [], []
        for col, field in enumerate(names[:-1]):
            if (not re.fullmatch(r"COUNT(?:_\d+)*", field) or counts[field] != 1 or field not in output or
                    not re.fullmatch(r"SIZE(?:_\d+)*", names[col + 1])):
                continue
            for row, index in rows.items():
                cell = cells.get((row, col), {})
                if (cell.get("filled_by") or cell.get("unresolved_arrow") or not cell.get("bbox") or
                        field in _links(output.loc[index]) or
                        string_value(cell.get("text")).strip() != "ND" or float(cell.get("conf") or 0) < .80 or
                        cell_ink(image, cell["bbox"]) is None):
                    continue
                adjacent = cells.get((row, col + 1), {})
                if size_dash(adjacent):
                    anchors.append((row, col))
                candidates.append((row, col, index, field, cell, adjacent))
        if len(anchors) < 2:
            continue
        for row, col, index, field, cell, adjacent in candidates:
            before = string_value(output.at[index, field]).strip()
            if before:
                continue
            adjacent_raw = string_value(adjacent.get("text")).strip()
            if adjacent_raw not in {"", "-", "–", "—"} and not size_dash(adjacent):
                continue
            output.at[index, field] = "ND"
            trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                          "before": before, "after": "ND", "rule": "restore_literal_unknown_count",
                          "value_status": "written_unknown", "evidence": {"raw": "ND", "confidence": cell["conf"],
                          "count_size_dash_anchors": anchors, "adjacent_size": adjacent_raw}})
    _carry_links(frame, output, trace)
    return output, trace

