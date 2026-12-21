import json

import re

import cv2

import numpy as np

from ...w8_hard.engine import string_value

from ...w8_hard.marks import _down_arrow_geometry

from ..columns import _column_names

from .marks import cell_ink

from .rules import _carry_links, _links, _valid_date

_STRUCTURAL_FIELDS = {"DATE", "SITE", "TRANSECT", "SECTION", "SIDE", "SUBSTRATE", "QUAD", "PLOT", "STATION"}


_MARK_TEXT = {"", "1", "I", "l", "L", "|", "V", "v", "/", "\\", "-", "*"}


def _segment(image, bbox):
    ink = cell_ink(image, bbox)
    if ink is None:
        return None
    height, width = ink.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    components = sorted((i for i in range(1, count)), key=lambda i: -int(stats[i, cv2.CC_STAT_AREA]))
    if not components:
        return None
    main = components[0]
    x, y, w, h, area = map(int, stats[main])
    if h < .45 * height or not .12 <= (x + w / 2) / width <= .88:
        return None
    retained = [main]
    for i in components[1:]:
        cx, cy, cw, ch, ca = map(int, stats[i])
        border_fragment = (cy + ch <= .25 * height or cy >= .80 * height) and ch <= .25 * height
        near_tip = cy >= y + .35 * h and cx + cw >= x - .45 * h and cx <= x + w + .45 * h
        if not border_fragment or near_tip:
            retained.append(i)
    other = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in retained[1:])
    part = (labels[y:y+h, x:x+w] == main).astype(np.uint8)
    x0, y0, x1, y1 = (int(round(float(v))) for v in bbox)
    if w <= max(7, .24 * h) and other <= max(8, .08 * area):
        top_x = np.nonzero(part[:max(2, h // 5)])[1]
        bottom_x = np.nonzero(part[-max(2, h // 5):])[1]
        if not len(top_x) or not len(bottom_x):
            return None
        top, bottom = float(np.median(top_x)), float(np.median(bottom_x))
        if abs(top - bottom) > max(5, .18 * h):
            return None
        return {"kind": "shaft", "top_x": round(x0 + x + top, 2), "bottom_x": round(x0 + x + bottom, 2),
                "top": y / height, "bottom": (y + h) / height, "top_y": y0 + y, "bottom_y": y0 + y + h - 1,
                "height": h, "area": area}
    head = _head_shape(np.isin(labels, retained).astype(np.uint8))
    if head:
        shaft, tip, top, bottom, arms = head
        return {"kind": "head", "top_x": x0 + shaft, "bottom_x": x0 + tip,
                "top": top / height, "bottom": bottom / height, "top_y": y0 + top, "bottom_y": y0 + bottom,
                "height": h, "area": area, "arms": arms}
    if other > max(8, .08 * area):
        return None
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    head = _down_arrow_geometry(gray)
    if not head:
        return None
    shaft_x, shaft_top, shaft_bottom = head["shaft"]
    if shaft_bottom - shaft_top < .35 * height:
        return None
    return {"kind": "head", "top_x": x0 + shaft_x, "bottom_x": x0 + shaft_x,
            "top": shaft_top / height, "bottom": shaft_bottom / height, "top_y": y0 + shaft_top,
            "bottom_y": y0 + shaft_bottom, "height": h, "area": area,
            "arms": head["arms"]}


def _head_shape(ink):
    ys, xs = np.nonzero(ink)
    if not len(xs):
        return None
    top, bottom = int(ys.min()), int(ys.max())
    height = bottom - top + 1
    if height < 12:
        return None
    upper = xs[ys <= top + .15 * height]
    lower = xs[ys >= bottom - .12 * height]
    if not len(upper) or not len(lower) or np.ptp(upper) > max(6, .24 * height):
        return None
    shaft, tip = float(np.median(upper)), float(np.median(lower))
    if abs(shaft - tip) > max(5, .20 * height):
        return None
    arms = []
    for sign in (-1, 1):
        selected = (sign * (xs - tip) >= max(4, .14 * height)) & (ys >= top + .35 * height)
        if np.count_nonzero(selected) < 3:
            return None
        ax, ay = xs[selected], ys[selected]
        if float(np.median(ay)) > bottom - max(3, .12 * height):
            return None
        arms.append([round(float(np.median(ax)), 2), round(float(np.median(ay)), 2)])
    return round(shaft, 2), round(tip, 2), top, bottom, arms


def _base_field(field):
    field = re.sub(r"(?:_\d+)+$", "", field)
    return {"TR": "TRANSECT", "SIDE_N_OR_S": "SIDE", "DATE_COLLECTED": "DATE",
            "DATE_SAMPLED": "DATE"}.get(field, field)


def _source_value(field, value, context):
    base = _base_field(field)
    if base == "DATE":
        return _valid_date(value)
    if base == "SECTION":
        profile = (context.get("profiles") or {}).get(field, (context.get("profiles") or {}).get(base, {}))
        vocabulary = {str(v).upper() for v in (profile.get("vocab") or {})}
        return bool(re.fullmatch(r"\d{1,3}[-–]\d{1,3}", value) and (not vocabulary or value in vocabulary))
    if base == "SIDE":
        return value in {"I", "O", "N", "S", "INSHORE", "OFFSHORE", "ON", "OFF"}
    if base in {"TRANSECT", "QUAD", "PLOT", "STATION"}:
        return bool(re.fullmatch(r"\d{1,4}(?:[A-Z]|[-–]\d{1,4})?", value))
    profiles = context.get("profiles") or {}
    profile = profiles.get(field, profiles.get(base, {}))
    vocabulary = {str(v).upper() for v in (profile.get("vocab") or {})}
    return bool(re.fullmatch(r"[A-Z0-9-]{2,12}", value) and value.upper() in vocabulary)


def _mark_text(cell, kind="shaft", preceded=False):
    page = string_value(cell.get("text_page")).strip()
    return page in _MARK_TEXT or kind == "head" and preceded and len(page) <= 1


def _path(source, field, col, rows, cells, image, context):
    path = []
    previous = None
    for row in range(source + 1, max(rows, default=source) + 1):
        if row not in rows:
            break
        cell = cells.get((row, col), {})
        if not cell.get("bbox") or cell.get("split"):
            break
        segment = _segment(image, cell["bbox"])
        if not segment or not _mark_text(cell, segment["kind"], bool(path)):
            break
        if not path:
            if segment["top"] > .65 or (segment["kind"] == "shaft" and segment["bottom"] < .85):
                break
        else:
            if (segment["top"] > .20 or previous["bottom"] < .85 or
                    abs(segment["top_x"] - previous["bottom_x"]) > max(4, .15 * segment["height"]) or
                    segment["top_y"] - previous["bottom_y"] > max(7, .20 * min(segment["height"], previous["height"]))):
                break
        path.append({"row": row, **segment})
        previous = segment
        if segment["kind"] == "head":
            if len(path) > 1 or segment["top"] <= .25:
                return path
            break
    if len(path) >= 3 and all(s["kind"] == "shaft" for s in path):
        return path
    return []


def apply_visual_repeats(records, candidate, grids, context):
    output, trace = candidate.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(r["_row"]): i for i, r in table.iterrows()}
        for col, field in enumerate(names):
            if _base_field(field) not in _STRUCTURAL_FIELDS or field not in output:
                continue
            for source, index in sorted(rows.items()):
                source_cell = cells.get((source, col), {})
                value = string_value(output.at[index, field])
                if (field in _links(output.loc[index]) or source_cell.get("filled_by") or
                        source_cell.get("unresolved_arrow") or not _source_value(field, value, context)):
                    continue
                source_raw = string_value(source_cell.get("text_page") or source_cell.get("text")).strip()
                source_conf = max(float(source_cell.get("conf_page") or 0), float(source_cell.get("conf") or 0))
                if (not source_raw or source_conf < .7 or not source_cell.get("bbox") or
                        cell_ink(image, source_cell["bbox"]) is None):
                    continue
                path = _path(source, field, col, rows, cells, image, context)
                for segment in path:
                    target = segment["row"]
                    target_index = rows[target]
                    before = string_value(output.at[target_index, field])
                    links = _links(output.loc[target_index])
                    if before == value and str(links.get(field)) == str(source):
                        continue
                    links[field] = source
                    output.at[target_index, field] = value
                    output.at[target_index, "_filled_from"] = json.dumps(links, ensure_ascii=False, sort_keys=True)
                    if "_filled" in output:
                        output.at[target_index, "_filled"] = ",".join(k for k in output if k in links)
                    trace.append({"page": key[0], "table": key[1], "row": target, "column": field,
                                  "physical_col": col, "before": before, "after": value, "source_row": source,
                                  "rule": "visible_structural_repeat", "evidence": {"path": path}})
    _carry_links(candidate, output, trace)
    return output, trace

