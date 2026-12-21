from collections import Counter

import numpy as np

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import cell_ink

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

from ocr_pipeline.w8_rows.transfer_candidate_v13.tilted_arrows import _tilted_segment

from ocr_pipeline.w8_rows.transfer_candidate_v13.visual_arrows import _base_field

from .improved_v3 import direct_source_v3

from .improved_v4 import source_range

from .improved_v5 import write_link

from .stroke_marks_v6 import SINGLE_READS, stroke_path_v6

from .improved_v2 import _MARKS

FIELDS = {"TRANSECT", "SECTION", "PLOT", "QUAD", "STATION"}


MARKS = _MARKS | SINGLE_READS | {")", "D", "U", "Q"}


def source_anchor(image, cell, first):
    bbox = cell.get("bbox")
    ink = cell_ink(image, bbox)
    if ink is None:
        return None
    height, _ = ink.shape
    segment = _tilted_segment(image, bbox)
    if segment and segment["kind"] == "shaft" and segment["top"] <= .20 and segment["bottom"] >= .80:
        return None
    x0, y0, x1, y1 = map(float, bbox)
    if abs(first["top_y"] - y1) > .60 * height or first["top_x"] < x0 or first["top_x"] > x1:
        return None
    ys, xs = np.nonzero(ink)
    near = (abs(xs + x0 - first["top_x"]) <= max(5, .22 * height)) & (ys >= .45 * height)
    if not np.any(near):
        return None
    lowest = float(ys[near].max() + y0)
    distance = first["top_y"] - lowest
    if distance < 0 or distance > .65 * height:
        return None
    return {"nearest_lower_ink_y": lowest, "first_shaft_x": first["top_x"], "gap": round(distance, 2)}


def physical_path(source, col, rows, cells, image):
    normalized = dict(cells)
    for row in range(source + 1, max(rows, default=source) + 1):
        cell = cells.get((row, col), {})
        raw = string_value(cell.get("text_before_arrow") if cell.get("filled_by") or cell.get("unresolved_arrow")
                           else cell.get("text")).strip()
        if raw not in MARKS:
            break
        normalized[row, col] = {**cell, "text": "", "text_before_arrow": ""}
    path, bridges = stroke_path_v6(source, col, rows, normalized, image)
    if len(path) < 3 or len(bridges) != len(path) - 1:
        return [], []
    for index, bridge in enumerate(bridges):
        box = cells[path[index]["row"], col]["bbox"]
        height = box[3] - box[1]
        if bridge["coverage"] < .75 or bridge["longest_gap"] > max(5, .12 * height):
            return [], []
    return path, bridges


def apply_physical_strokes(frame, grids, context):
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
        for col, field in enumerate(names):
            base = _base_field(field)
            if base not in FIELDS or field not in output or counts[field] != 1:
                continue
            for source, index in sorted(rows.items()):
                source_cell = cells.get((source, col), {})
                value = string_value(output.at[index, field]).strip()
                if (field in _links(output.loc[index]) or not source_range(field, value, context)["allowed"] or
                        not direct_source_v3(field, base, source_cell, value, image, context)):
                    continue
                path, bridges = physical_path(source, col, rows, cells, image)
                anchor = source_anchor(image, source_cell, path[0]) if path else None
                if not anchor:
                    continue
                allowed = {str(source)}
                for segment in path:
                    row, target = segment["row"], rows[segment["row"]]
                    cell = cells[row, col]
                    raw = string_value(cell.get("text_before_arrow") if cell.get("filled_by") or cell.get("unresolved_arrow")
                                       else cell.get("text")).strip()
                    old_source = _links(output.loc[target]).get(field)
                    before = string_value(output.at[target, field]).strip()
                    if (raw not in MARKS or old_source is not None and str(old_source) not in allowed or
                            old_source is None and before not in MARKS):
                        break
                    if before != value or str(old_source) != str(source):
                        write_link(output, target, field, source, value)
                        trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                                      "before": before, "after": value, "source_row": source,
                                      "rule": "physically_connected_structural_source",
                                      "evidence": {"anchor": anchor, "path": path, "bridges": bridges}})
                    allowed.add(str(row))
    _carry_links(frame, output, trace)
    return output, trace

