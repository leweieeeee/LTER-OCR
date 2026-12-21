from collections import Counter

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

from ocr_pipeline.w8_rows.transfer_candidate_v13.visual_arrows import _base_field

from .improved_v3 import direct_source_v3

from .improved_v4 import source_range

from .improved_v5 import write_link

from .stroke_marks_v6 import stroke_path_v6

from .stroke_marks_v7 import direct_page_write

_FIELDS = {"TRANSECT", "SECTION", "PLOT", "QUAD", "STATION", "DATE", "SITE"}


_MARKS = {"", "1", "I", "l", "L", "|", "/", "\\", "-", "*", "V", "v", "↓"}


def strong_bridges(path, bridges, cells, col):
    if len(path) < 3 or len(bridges) != len(path) - 1 or any(p["kind"] != "shaft" for p in path):
        return False
    for i, bridge in enumerate(bridges):
        bbox = cells[path[i]["row"], col]["bbox"]
        height = bbox[3] - bbox[1]
        if bridge["coverage"] < .90 or bridge["longest_gap"] > max(2, .04 * height):
            return False
    return True


def apply_connected_sources(frame, grids, context):
    output, trace = frame.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        counts = Counter(names)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        boxes = payload["ocr"].get("boxes", [])
        for col, field in enumerate(names):
            base = _base_field(field)
            if base not in _FIELDS or field not in output or counts[field] != 1:
                continue
            for source, index in sorted(rows.items()):
                source_cell = cells.get((source, col), {})
                value = string_value(output.at[index, field]).strip()
                if (field in _links(output.loc[index]) or not source_range(field, value, context)["allowed"] or
                        not direct_source_v3(field, base, source_cell, value, image, context)):
                    continue
                path, bridges = stroke_path_v6(source, col, rows, cells, image)
                if not strong_bridges(path, bridges, cells, col):
                    continue
                blocked = [p["row"] for p in path if direct_page_write(cells[p["row"], col], boxes)]
                if not blocked:
                    continue
                allowed = {str(source)}
                for segment in path:
                    row, target = segment["row"], rows[segment["row"]]
                    cell = cells[row, col]
                    raw = string_value(cell.get("text_before_arrow") if cell.get("filled_by") or cell.get("unresolved_arrow")
                                       else cell.get("text")).strip()
                    old_source = _links(output.loc[target]).get(field)
                    before = string_value(output.at[target, field]).strip()
                    if (raw not in _MARKS or old_source is not None and str(old_source) not in allowed or
                            old_source is None and before not in _MARKS):
                        break
                    if before != value or str(old_source) != str(source):
                        write_link(output, target, field, source, value)
                        trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                      "physical_col": col, "before": before, "after": value, "source_row": source,
                                      "rule": "connected_structural_source", "evidence": {"path": path,
                                      "bridges": bridges, "previously_protected_rows": blocked}})
                    allowed.add(str(row))
    _carry_links(frame, output, trace)
    return output, trace

