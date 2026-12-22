from collections import Counter

from ocr_pipeline.common import norm_label

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import cell_ink

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

from .source_codes_v9 import substrate_proposals

def substrate_headers(grid):
    cells = {(c["row"], c["col"]): c for c in grid["cells"]}
    found = {}
    for row in range(min(grid["header_row"] + 3, 4)):
        labels = {col: norm_label(cells.get((row, col), {}).get("text") or "") for col in range(grid["n_cols"])}
        for col, label in labels.items():
            if label == "SUBSTRATE" and labels.get(col - 1) in {"INSHORE", "OFFSHORE"}:
                found[col] = row
    return found


def apply_header_sources(frame, grids):
    output, trace = frame.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        counts = Counter(names)
        for col, header in substrate_headers(grid).items():
            field = names[col]
            if not field.startswith("COL_") or counts[field] != 1 or field not in output:
                continue
            raw_values = {}
            for row, index in rows.items():
                cell = cells.get((row, col), {})
                raw = string_value(cell.get("text")).strip()
                before = string_value(output.at[index, field]).strip()
                if (row <= header or not cell.get("bbox") or cell.get("split") or cell.get("filled_by") or
                        cell.get("unresolved_arrow") or field in _links(output.loc[index]) or not raw or before != raw or
                        float(cell.get("conf") or 0) < .70 or cell_ink(image, cell["bbox"]) is None):
                    continue
                raw_values[row] = raw
            proposals = substrate_proposals(raw_values, cells, col, rows, header, payload["ocr"].get("boxes", []))
            for row, (value, evidence) in proposals.items():
                index, before = rows[row], raw_values[row]
                if value != before:
                    output.at[index, field] = value
                    trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                                  "before": before, "after": value, "rule": "supported_header_substrate_code",
                                  "evidence": {"header_row": header, **evidence}})
    _carry_links(frame, output, trace)
    return output, trace

