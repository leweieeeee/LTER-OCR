import re

from collections import defaultdict

from ocr_pipeline.common import norm_label

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

def panel_headers(grid):
    cells = {(c["row"], c["col"]): c for c in grid["cells"]}
    for row in range(min(4, max(grid["header_row"] + 1, 2) + 1)):
        panels = []
        for col in sorted(c for r, c in cells if r == row):
            name = norm_label(cells[row, col].get("text") or "")
            neighbor = norm_label(cells.get((row, col + 1), {}).get("text") or "")
            if name in {"INSHORE", "OFFSHORE"} and neighbor == "SUBSTRATE":
                panels.append((col, name))
        if {name for _, name in panels} == {"INSHORE", "OFFSHORE"}:
            return row, [col for col, _ in panels]
    return None, []


def printed_numbers(grid, boxes):
    header, panels = panel_headers(grid)
    if header is None:
        return {}
    cells = {(c["row"], c["col"]): c for c in grid["cells"]}
    matched = defaultdict(dict)
    for (row, col), cell in cells.items():
        if col not in panels or row <= header or not cell.get("bbox"):
            continue
        x0, y0, x1, y1 = cell["bbox"]
        height = y1 - y0
        options = []
        for box in boxes:
            raw, bounds = string_value(box.get("text")).strip(), box.get("bbox")
            if not bounds or raw != str(row - header) or float(box.get("conf") or 0) < .70:
                continue
            a, b, c, d = bounds
            cx, cy = (a + c) / 2, (b + d) / 2
            if (abs(cx - x0) <= max(8, .25 * height) and y0 <= cy <= y1 and
                    0 < c - a <= .70 * height and 0 < d - b <= .75 * height):
                options.append((box, cx, height))
        if len(options) == 1:
            matched[col][row] = options[0]
    selected = {}
    for col, rows in matched.items():
        runs = []
        for row in sorted(rows):
            if runs and row == runs[-1][-1] + 1:
                runs[-1].append(row)
            else:
                runs.append([row])
        for run in runs:
            positions = [rows[r][1] for r in run]
            if len(run) >= 3 and max(positions) - min(positions) <= max(4, .20 * min(rows[r][2] for r in run)):
                for row in run:
                    selected[row, col] = {"number": row - header, "box": rows[row][0], "run": run}
    return selected


def code_box_evidence(cell, printed, boxes):
    raw = string_value(cell.get("text")).strip()
    match = re.fullmatch(r"(\d+)\s+([A-Za-z]{1,8}(?:\s+[A-Za-z]{1,8})*)", raw)
    if not match or int(match[1]) != printed["number"] or cell.get("filled_by") or cell.get("unresolved_arrow"):
        return None
    x0, y0, x1, y1 = cell["bbox"]
    height = y1 - y0
    tail = " ".join(match[2].split())
    matches = []
    for box in boxes:
        bounds = box.get("bbox")
        if not bounds or " ".join(string_value(box.get("text")).split()).casefold() != tail.casefold():
            continue
        a, b, c, d = bounds
        if (x0 + max(2 * height, .10 * (x1 - x0)) < a < c <= x1 and
                y0 <= (b + d) / 2 <= y1 and float(box.get("conf") or 0) >= .70):
            matches.append(box)
    if len(matches) != 1:
        return None
    return {"value": tail.upper(), "printed": printed, "code_box": matches[0]}


def apply_panel_numbers(frame, grids):
    output, trace = frame.copy(), []
    for key, payload in grids.items():
        grid, boxes = payload["grid"], payload["ocr"].get("boxes", [])
        _, fields = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(r["_row"]): i for i, r in table.iterrows()}
        for (row, col), printed in printed_numbers(grid, boxes).items():
            field, index = fields[col], rows.get(row)
            if index is None or field not in output or field in _links(output.loc[index]):
                continue
            cell = cells[row, col]
            evidence = code_box_evidence(cell, printed, boxes)
            before = string_value(output.at[index, field]).strip()
            if not evidence or before.casefold() != string_value(cell.get("text")).strip().casefold():
                continue
            output.at[index, field] = evidence["value"]
            trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                          "before": before, "after": evidence["value"], "rule": "separate_printed_panel_number",
                          "evidence": evidence})
    _carry_links(frame, output, trace)
    return output, trace

