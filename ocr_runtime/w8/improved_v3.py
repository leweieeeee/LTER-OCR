import json

import re

import cv2

import numpy as np

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.mark_candidate_v14.marks import mark_ink

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links, _measurement_kind

from ocr_pipeline.w8_rows.transfer_candidate_v13.tilted_arrows import _bridge, _tilted_segment

from ocr_pipeline.w8_rows.transfer_candidate_v13.visual_arrows import _base_field, _source_value

from .improved_v2 import _MARKS, _STRUCTURAL, _corridor_shaft, _direct_source, _first_shaft, apply_improved_v2

def orientation_evidence(image, bbox):
    if mark_ink(image, bbox) is None:
        return {"accepted": False, "reason": "no_ink", "thresholds": []}
    x0, y0, x1, y1 = (int(round(float(v))) for v in bbox)
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    height, width = gray.shape
    my, mx = max(5, round(.13 * height)), max(6, round(.07 * width), round(.14 * height))
    votes = []
    for threshold in (115, 135, 155, 175, 195):
        ink = (gray < threshold).astype(np.uint8)
        ink[:my] = ink[-my:] = 0
        ink[:, :mx] = ink[:, -mx:] = 0
        lines = cv2.HoughLinesP(ink * 255, 1, np.pi / 180, max(5, round(.14 * height)),
                                minLineLength=max(6, round(.23 * height)), maxLineGap=max(2, round(.05 * height)))
        horizontal, vertical = [], []
        for ax, ay, bx, by in (() if lines is None else lines.reshape(-1, 4)):
            dx, dy = abs(int(bx - ax)), abs(int(by - ay))
            cx, cy = (ax + bx) / 2, (ay + by) / 2
            if not .12 <= cx / width <= .88 or not .20 <= cy / height <= .80:
                continue
            xs = np.rint(np.linspace(ax, bx, max(dx, dy) + 1)).astype(int)
            ys = np.rint(np.linspace(ay, by, max(dx, dy) + 1)).astype(int)
            strength = float(np.mean(255 - gray[ys, xs].astype(float)))
            line = {"span": max(dx, dy), "strength": round(strength, 2), "score": round(max(dx, dy) * strength, 2)}
            if dx and dy <= .28 * dx:
                horizontal.append(line)
            if dy and dx <= .40 * dy:
                vertical.append(line)
        h = max(horizontal, key=lambda v: v["score"], default={"span": 0, "score": 0})
        v = max(vertical, key=lambda v: v["score"], default={"span": 0, "score": 0})
        votes.append({"threshold": threshold, "horizontal": h, "vertical": v,
                      "horizontal_dominant": h["span"] >= max(8, .30 * height) and h["score"] >= 1.20 * max(1, v["score"])})
    accepted = sum(v["horizontal_dominant"] for v in votes) >= 2
    return {"accepted": accepted, "reason": "horizontal_dominant" if accepted else "horizontal_not_dominant",
            "cell_height": height, "thresholds": votes}


def stroke_path_v3(source, col, rows, cells, image):
    path, bridges = [], []
    for row in range(source + 1, max(rows, default=source) + 1):
        cell = cells.get((row, col), {})
        if row not in rows or not cell.get("bbox") or cell.get("split"):
            break
        if string_value(cell.get("text")).strip() not in _MARKS:
            break
        segment = _tilted_segment(image, cell["bbox"])
        bridge = None
        if not path:
            if not segment or segment["top"] > .60:
                segment = _first_shaft(image, cell["bbox"])
        else:
            previous_bbox = cells[(row - 1, col)]["bbox"]
            if segment and segment["top"] <= .28 and path[-1]["bottom"] >= .75:
                bridge = _bridge(image, path[-1], segment, previous_bbox, cell["bbox"])
            if not bridge and path[-1]["bottom"] >= .75:
                segment = _corridor_shaft(image, cell["bbox"], path[-1], previous_bbox)
                if segment:
                    bridge = _bridge(image, path[-1], segment, previous_bbox, cell["bbox"])
            if not bridge:
                break
        if not segment:
            break
        if bridge:
            bridges.append(bridge)
        path.append({"row": row, **segment})
        if segment["kind"] == "head":
            return (path, bridges) if len(path) >= 2 or segment["top"] <= .20 else ([], [])
    return (path, bridges) if len(path) >= 3 and all(p["kind"] == "shaft" for p in path) else ([], [])


def direct_source_v3(field, base, cell, value, image, context):
    if _direct_source(field, base, cell, value, image, context):
        return True
    if (base != "SIDE" or not re.fullmatch(r"SIDE_1_0(?:_\d+)?", field) or value not in {"I", "O"} or
            not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow") or
            not _source_value(base, value, context) or mark_ink(image, cell["bbox"]) is None):
        return False
    raw = string_value(cell.get("text")).strip().upper()
    page, reread = (string_value(cell.get("text_" + r)).strip().upper() for r in ("page", "cell"))
    return (raw == page == reread == value and float(cell.get("conf_page") or 0) >= .40 and
            float(cell.get("conf_cell") or 0) >= .15)


def apply_improved_v3(records, current, grids, context):
    output, trace = apply_improved_v2(records, current, grids, context)
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        for col, field in enumerate(names):
            if field not in output:
                continue
            if _measurement_kind(field, context) or re.search(r"(?:^|_)(?:DIAM|DIAMETER)(?:_|$)", field):
                for row, index in rows.items():
                    cell = cells.get((row, col), {})
                    raw, before = string_value(cell.get("text")).strip(), string_value(output.at[index, field]).strip()
                    if (not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow") or
                            field in _links(output.loc[index]) or raw not in {"1", "I", "l", "|", "T", "0", "O", "o"} or
                            before not in {"1", "I", "l", "|", "T", "0", "O", "o"}):
                        continue
                    evidence = orientation_evidence(image, cell["bbox"])
                    if evidence["accepted"]:
                        output.at[index, field] = ""
                    trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                                  "before": before, "after": "" if evidence["accepted"] else before,
                                  "rule": "horizontal_stroke_to_blank" if evidence["accepted"] else "mark_orientation_retained",
                                  "evidence": {"raw": raw, **evidence}})
            base = _base_field(field)
            if base not in _STRUCTURAL:
                continue
            for source, index in sorted(rows.items()):
                cell = cells.get((source, col), {})
                value = string_value(output.at[index, field]).strip()
                if field in _links(output.loc[index]) or not direct_source_v3(field, base, cell, value, image, context):
                    continue
                path, bridges = stroke_path_v3(source, col, rows, cells, image)
                allowed_sources = {source}
                for segment in path:
                    row, target = segment["row"], rows[segment["row"]]
                    links = _links(output.loc[target])
                    old_source = links.get(field)
                    if old_source is not None and str(old_source) not in {str(s) for s in allowed_sources}:
                        break
                    before = string_value(output.at[target, field]).strip()
                    if before != value or str(old_source) != str(source):
                        links[field] = source
                        output.at[target, field] = value
                        output.at[target, "_filled_from"] = json.dumps(links, ensure_ascii=False, sort_keys=True)
                        if "_filled" in output:
                            output.at[target, "_filled"] = ",".join(k for k in output if k in links)
                        trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                                      "before": before, "after": value, "source_row": source, "rule": "connected_stroke_source_v3",
                                      "evidence": {"path": path, "bridges": bridges}})
                    allowed_sources.add(row)
    _carry_links(current, output, trace)
    return output, trace

