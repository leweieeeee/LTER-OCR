from collections import Counter

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

from .improved_v1 import column_meaning

from .improved_v5 import apply_improved_v5, write_link

from .improved_v6 import apply_zero_marks, direct_repeat_source

from .panel_numbers_v6 import apply_panel_numbers

from .stroke_marks_v7 import guarded_stroke_path

def apply_guarded_strokes(frame, grids, zero_evidence):
    output, trace = frame.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        counts, meanings = Counter(names), column_meaning(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        for col, info in meanings.items():
            field = info["field"]
            if info["meaning"] not in {"number", "size_count", "species_code"} or field not in output or counts[field] != 1:
                continue
            for source, index in sorted(rows.items()):
                cell = cells.get((source, col), {})
                value = string_value(output.at[index, field]).strip()
                evidence = zero_evidence.get(key, {}).get((source, col))
                if field in _links(output.loc[index]) or not direct_repeat_source(info, cell, value, image, evidence):
                    continue
                path, bridges = guarded_stroke_path(source, col, rows, cells, image, payload["ocr"].get("boxes", []))
                allowed = {str(source)}
                for segment in path:
                    row, target = segment["row"], rows[segment["row"]]
                    old_link = _links(output.loc[target]).get(field)
                    if old_link is not None and str(old_link) not in allowed:
                        break
                    before = string_value(output.at[target, field]).strip()
                    if before != value or str(old_link) != str(source):
                        write_link(output, target, field, source, value)
                        trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                                      "before": before, "after": value, "source_row": source,
                                      "rule": "guarded_connected_stroke_typed_source", "evidence": {"path": path, "bridges": bridges}})
                    allowed.add(str(row))
    _carry_links(frame, output, trace)
    return output, trace


def apply_improved_v7(records, current, grids, context):
    output, trace = apply_improved_v5(records, current, grids, context)
    output, zeros, evidence = apply_zero_marks(output, grids)
    output, numbers = apply_panel_numbers(output, grids)
    output, strokes = apply_guarded_strokes(output, grids, evidence)
    return output, trace + zeros + numbers + strokes

