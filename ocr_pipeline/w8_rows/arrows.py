import json

import re

import cv2

import numpy as np

from ..w8_hard.api import _filled_link

from ..w8_hard.engine import string_value

from ..w8_hard.frond_paths import resolve_frond_layout

from ..w8_hard.marks import _cell_crop, _gray

from .columns import _column_names, _combined_header

def _interior(gray, cell, grid):
    if not cell or cell.get("frame_only_blank") or cell.get("filled_by") or cell.get("filled_from_row") is not None:
        return None
    crop, bounds = _cell_crop(gray, cell)
    if crop is None:
        return None
    x1, y1, x2, y2 = bounds
    left, right = grid["col_bounds"][cell["col"]]
    top, bottom = grid["row_bounds"][cell["row"]]
    if x1 < left - 1 or x2 > right + 1 or abs(top - y1) > 1 or abs(bottom - y2) > 1:
        return None
    h, w = crop.shape
    mx, my = max(3, round(w * .10)), max(3, round(h * .10))
    return (crop[my:-my, mx:-mx] < 210).astype(np.uint8), x1 + mx, y1 + my


def _segment(interior):
    ink, left, top = interior
    height, width = ink.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    components = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= max(5, ink.size * .002)]
    if len(components) != 1:
        return None
    component = components[0]
    x, y, w, h, area = map(int, stats[component])
    if y > height * .2 or h < height * .55 or x == 0 or x + w == width:
        return None
    mark = (labels[y:y+h, x:x+w] == component).astype(np.uint8)
    radius = max(1, round(h * .06))
    coverage = cv2.dilate(mark, np.ones((1, 2 * radius + 1), np.uint8)).sum(axis=0)
    if coverage.max() < .9 * h:
        return None
    shaft = int(np.median(np.flatnonzero(coverage == coverage.max())))
    tip = int(round(np.mean(np.flatnonzero(mark[-1]))))
    first = np.flatnonzero(mark[0] & (np.abs(np.arange(w) - shaft) <= 2 * radius))
    if not len(first):
        return None
    start = int(round(np.mean(first)))
    if abs(tip - shaft) > max(3, h * .14):
        return None
    evidence = {"shaft_top": [left + x + start, top + y], "shaft_bottom": [left + x + tip, top + y + h - 1],
                "ink_pixels": area}
    if w <= max(5, h * .25) and y + h >= height * .90:
        return {**evidence, "kind": "shaft"}
    if min(tip, w - 1 - tip) < max(4, h * .16):
        return None
    mask = np.zeros_like(mark)
    thickness = max(4, min(round(h * .30), 2 * len(first)))
    cv2.line(mask, (start, 0), (tip, h - 1), 1, thickness)
    arms = []
    for edge in (0, w - 1):
        arm_y = int(np.flatnonzero(mark[:, edge])[0])
        rise = h - 1 - arm_y
        if rise < .16 * h or not .35 <= rise / abs(tip - edge) <= 3:
            return None
        cv2.line(mask, (edge, arm_y), (tip, h - 1), 1, thickness)
        arms.append([left + x + edge, top + y + arm_y])
    if np.count_nonzero(mark & (1 - mask)) > max(3, .025 * area):
        return None
    if cv2.connectedComponents(np.pad(1 - mark, 1, constant_values=1))[0] > 2:
        return None
    return {**evidence, "kind": "head", "arms": arms}


def _written_source(cell, entry, combined, ink):
    value = entry["value"]
    raw = re.sub(r"\s+", "", string_value(cell.get("text_page")).upper())
    if not raw or raw != re.sub(r"\s+", "", entry["raw"].upper()) or cell.get("unresolved_arrow"):
        return False
    if not float(cell.get("conf_page") or 0) >= .8 or ink.sum() < 8:
        return False
    if combined:
        return bool(re.fullmatch(r"\d{1,2}[NS]", value) and raw.replace("O", "0") == value)
    return value in ("N", "S") and (raw == value or raw == "5" and value == "S")


def _target_path(source, rows, column, cells, grid, gray):
    path = []
    for row in range(source + 1, len(grid["row_bounds"])):
        cell = cells.get((row, column))
        if row not in rows or not cell or rows[row]["blocked"] or rows[row]["value"] or rows[row]["raw"]:
            break
        if any(string_value(cell.get(k)).strip() for k in ("text", "text_page", "text_cell", "text_before_arrow")):
            break
        interior = _interior(gray, cell, grid)
        segment = _segment(interior) if interior is not None else None
        if not segment:
            break
        if path:
            x, y = path[-1]["shaft_bottom"]
            dx, dy = segment["shaft_top"][0] - x, segment["shaft_top"][1] - y
            if abs(dx) > max(4, .15 * len(interior[0])) or not 0 < dy <= .6 * len(interior[0]):
                break
        path.append({"row": row, **segment})
        if segment["kind"] == "head":
            return path
    return []


def apply_row_arrows(records, candidate, grids, context):
    output, changes = candidate.copy(), []
    survey = str(context.get("survey_family") or context.get("survey") or "").upper().removeprefix("SBS_")
    if survey != "FROND_DENSITY" or "_filled_from" not in output:
        return output, changes
    for key, payload in grids.items():
        grid, gray = payload["grid"], _gray(payload["table_image"])
        if gray is None or not grid.get("row_bounds") or not grid.get("col_bounds"):
            continue
        headers, names = _column_names(grid)
        columns = {col: True for col, name in headers.items() if _combined_header(name)}
        layout = resolve_frond_layout(grid)
        if layout:
            columns[layout["side_column"]] = False
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        for col, combined in columns.items():
            field = names[col]
            if field not in output or field not in records:
                continue
            rows = {int(rec["_row"]): {"index": index, "value": string_value(rec.get(field)),
                                       "raw": string_value(records.at[index, field]),
                                       "blocked": bool(_filled_link(rec, field) or _filled_link(records.loc[index], field))}
                    for index, rec in table.iterrows()}
            for source, entry in rows.items():
                if entry["blocked"] or not entry["value"]:
                    continue
                cell = cells.get((source, col))
                interior = _interior(gray, cell, grid)
                if interior is None or not _written_source(cell, entry, combined, interior[0]):
                    continue
                path = _target_path(source, rows, col, cells, grid, gray)
                for segment in path:
                    row = segment["row"]
                    index = rows[row]["index"]
                    links = json.loads(string_value(output.at[index, "_filled_from"]) or "{}")
                    links[field] = source
                    output.at[index, field] = entry["value"]
                    output.at[index, "_filled_from"] = json.dumps(links, sort_keys=True, ensure_ascii=False)
                    if "_filled" in output:
                        output.at[index, "_filled"] = ",".join(k for k in output if k in links)
                    changes.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                                    "before": "", "after": entry["value"], "source_row": source,
                                    "rule": "frond_density_down_arrow", "evidence": {"source_raw": cell["text_page"],
                                    "source_confidence": cell["conf_page"], "path": path}})
    return output, changes

