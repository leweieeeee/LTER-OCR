import re

from ...w8_hard.engine import string_value

from ..columns import _column_names

from .marks import cell_ink

from .rules import _carry_links, _links, _valid_date

from .visual_arrows import _base_field, apply_visual_repeats

def _profile_values(field, context):
    profiles = context.get("profiles") or {}
    profile = profiles.get(field, profiles.get(_base_field(field), {}))
    return {str(v).upper() for v in (profile.get("vocab") or {})}


def _side_value(field, cell, before, context):
    if _base_field(field) != "SIDE" or cell.get("filled_by") or cell.get("unresolved_arrow"):
        return None
    vocabulary = _profile_values(field, context)
    if not ({"INSHORE", "OFFSHORE"} <= vocabulary or {"I", "O"} <= vocabulary):
        return None
    page = string_value(cell.get("text_page")).strip()
    if float(cell.get("conf_page") or 0) < .75:
        return None
    if page in {"0", "O"} and before in {"0", "8", "O", ""}:
        value = "O"
    elif page in {"1", "I"} and before in {"1", "I", ""}:
        value = "I"
    else:
        return None
    if value == before:
        return None
    return value, {"page_reading": page, "page_confidence": float(cell["conf_page"]),
                   "cell_reading": cell.get("text_cell"), "categories": sorted(vocabulary)}


def _overlap(a, b, c, d):
    return max(0., min(b, d) - max(a, c))


def _page_date(field, cell, neighbor, boxes, before):
    if _base_field(field) != "DATE" or cell.get("filled_by") or cell.get("unresolved_arrow") or _valid_date(before):
        return None
    page = string_value(cell.get("text_page")).strip()
    alternate = string_value(cell.get("text_cell")).strip()
    if not _valid_date(page) or (_valid_date(alternate) and alternate != page):
        return None
    if float(cell.get("conf_page") or 0) < .8 or not cell.get("bbox"):
        return None
    left, top, right, bottom = map(float, cell["bbox"])
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return None
    split = set(cell.get("split") or [])
    for box in boxes:
        x1, y1, x2, y2 = map(float, box.get("bbox") or (0, 0, 0, 0))
        if y2 <= y1 or _overlap(y1, y2, top, bottom) < .8 * (y2 - y1):
            continue
        if not top <= (y1 + y2) / 2 <= bottom:
            continue
        text = string_value(box.get("text")).strip()
        confidence = float(box.get("conf") or 0)
        if not split and text == page and confidence >= .90:
            if x1 >= left - .10 * width and x2 <= right + .05 * width:
                return page, {"page_box": box, "cell_reading": alternate, "split": False}
        if split != {"columns"} or not neighbor.get("bbox") or confidence < .8:
            continue
        nleft, ntop, nright, nbottom = map(float, neighbor["bbox"])
        nwidth = nright - nleft
        other = string_value(neighbor.get("text_cell")).strip()
        if (nwidth <= 0 or abs(nleft - right) > 2 or abs(ntop - top) > 2 or abs(nbottom - bottom) > 2 or
                float(neighbor.get("conf_cell") or 0) < .95 or not other or text.split() != [page, other]):
            continue
        if (left - .10 * width <= x1 < right - .3 * width and right + .2 * nwidth < x2 <= nright + .05 * nwidth):
            return page, {"page_box": box, "cell_reading": alternate, "neighbor_reading": other,
                          "neighbor_confidence": float(neighbor["conf_cell"]), "split": True}
    return None


def _range_pair(field, cell, other, before, context):
    if _base_field(field) != "SECTION" or not other or cell.get("filled_by") or other.get("filled_by"):
        return None
    if cell.get("bbox") != other.get("bbox") or min(float(cell.get("conf") or 0), float(other.get("conf") or 0)) < .7:
        return None
    a, b = (string_value(c.get("text")).strip().upper() for c in (cell, other))
    if not all(re.fullmatch(r"\d{1,3}-\d{1,3}", v) for v in (a, b)) or a == b:
        return None
    vocabulary = _profile_values(field, context)
    if a in vocabulary or b in vocabulary or before not in ("", a):
        return None
    candidates = [v for v in vocabulary if len(v) == len(a) == len(b)
                  and sum(x != y for x, y in zip(v, a)) == 1
                  and sum(x != y for x, y in zip(v, b)) == 1
                  and next(i for i, (x, y) in enumerate(zip(v, a)) if x != y) !=
                  next(i for i, (x, y) in enumerate(zip(v, b)) if x != y)]
    if len(candidates) != 1:
        return None
    return candidates[0], {"stock_raw": a, "row_raw": b, "vocabulary": sorted(vocabulary),
                           "stock_confidence": float(cell["conf"]), "row_confidence": float(other["conf"])}


def apply_structure_rules(records, candidate, grids, context, other_grids=None):
    output, trace = candidate.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        if len(cells) != len(grid["cells"]):
            continue
        other_grid = (other_grids or {}).get(key, {}).get("grid", {})
        other_cells = {(c["row"], c["col"]): c for c in other_grid.get("cells", [])}
        boxes = (payload.get("ocr") or {}).get("boxes") or []
        rows = records[(records["_page"] == key[0]) & (records["_table"] == key[1])]
        if rows["_row"].duplicated().any():
            continue
        for index, row in rows.iterrows():
            links = _links(output.loc[index])
            for col, field in enumerate(names):
                if field not in output or field in links or _base_field(field) not in {"DATE", "SIDE", "SECTION"}:
                    continue
                coord = int(row["_row"]), col
                cell = cells.get(coord, {})
                if not cell.get("bbox") or cell_ink(image, cell["bbox"]) is None:
                    continue
                before = string_value(output.at[index, field])
                found = _side_value(field, cell, before, context)
                rule = "categorical_side_reading"
                if not found:
                    found = _page_date(field, cell, cells.get((coord[0], col + 1), {}), boxes, before)
                    rule = "page_date_with_registered_box"
                if not found and other_cells:
                    found = _range_pair(field, cell, other_cells.get(coord, {}), before, context)
                    rule = "two_readings_and_range_vocabulary"
                if found and found[0] != before:
                    value, evidence = found
                    output.at[index, field] = value
                    trace.append({"page": key[0], "table": key[1], "row": coord[0], "column": field,
                                  "physical_col": col, "before": before, "after": value,
                                  "rule": rule, "evidence": evidence})
    _carry_links(candidate, output, trace)
    repeated, repeat_trace = apply_visual_repeats(records, output, grids, context)
    return repeated, trace + repeat_trace

