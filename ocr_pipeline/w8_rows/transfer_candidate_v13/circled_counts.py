import re

import cv2

from ..columns import _column_names

from ...w8_hard.engine import string_value

from .marks import cell_ink

from .rules import _carry_links, _characters, _links

_COUNT = re.compile(r"(?:^|_)COUNT(?:_\d+)?$")


_TALLY = re.compile(r"[0-9IilHhTt|+.,/\\\-]*\((\d{1,3})\)")


def _count_text(raw):
    compact = re.sub(r"\s+", "", string_value(raw))
    match = _TALLY.fullmatch(compact)
    return (compact, match[1], match.start(1)) if match else None


def _stock_count(raw):
    compact = re.sub(r"\s+", "", string_value(raw))
    match = re.search(r"(?:\(|^)(\d{1,3})\)$|\((\d{1,3})$", compact)
    return (match[1] or match[2]) if match else None


def _registered_group(cell, parsed, image):
    raw, count, start = parsed
    chars = _characters(cell, raw)
    if not chars or start < 1 or start + len(count) >= len(chars):
        return None
    group = chars[start - 1:start + len(count) + 1]
    if "".join(c["char"] for c in group) != "(" + count + ")":
        return None
    if (min(float(c.get("confidence") or 0) for c in group[1:-1]) < .85 or
            min(float(group[i].get("confidence") or 0) for i in (0, -1)) < .65):
        return None
    ink = cell_ink(image, cell["bbox"])
    if ink is None:
        return None
    left, top, right, bottom = map(float, cell["bbox"])
    height, width = ink.shape
    centers = [float(c["x"]) - left for c in group]
    if (any(a >= b for a, b in zip(centers, centers[1:])) or centers[0] < 0 or centers[-1] >= width):
        return None
    marks = []
    for i, center in enumerate(centers):
        before = (centers[i - 1] + center) / 2 if i else center - (centers[1] - center) / 2
        after = (center + centers[i + 1]) / 2 if i + 1 < len(centers) else center + (center - centers[i - 1]) / 2
        a, b = max(0, int(before)), min(width, int(after) + 1)
        ys, xs = ink[:, a:b].nonzero()
        if len(ys) < 5 or int(ys.max() - ys.min()) < .23 * height:
            return None
        marks.append([a, int(ys.min()), b, int(ys.max())])
    return {"reading": raw, "group": "(" + count + ")", "registered_marks": marks,
            "characters": group}


def _stock_registered_group(cell, parsed, image):
    ink = cell_ink(image, cell["bbox"])
    if ink is None:
        return None
    height, width = ink.shape
    ys, xs = ink.nonzero()
    if not len(xs):
        return None
    right = int(xs.max())
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if (h >= .45 * height and .35 <= w / h <= 2.5 and area >= .20 * w * h and
                0 <= right - x - w <= .25 * height):
            return {"reading": parsed[0], "group": "(" + parsed[1] + ")",
                    "enclosure": [x, y, w, h], "area": area}
    return None


def _compatible(before, raw, count):
    if before in ("", count, raw):
        return True
    digits = re.sub(r"\D", "", raw)
    return bool(before.isdigit() and len(before) > len(count) and before.endswith(count)
                and digits.endswith(before))


def apply_circled_count_rules(records, candidate, grids, context, row_grids=None):
    output, trace = candidate.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        other = (row_grids or {}).get(key, {}).get("grid", {})
        row_cells = {(c["row"], c["col"]): c for c in other.get("cells", [])}
        if len(cells) != len(grid["cells"]) or len(row_cells) != len(other.get("cells", [])):
            continue
        rows = records[(records["_page"] == key[0]) & (records["_table"] == key[1])]
        if rows["_row"].duplicated().any():
            continue
        for index, row in rows.iterrows():
            links = _links(output.loc[index])
            for col, field in enumerate(names):
                if field not in output or field in links or not _COUNT.search(field):
                    continue
                coord = int(row["_row"]), col
                cell = cells.get(coord, {})
                if not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow") or cell.get("split"):
                    continue
                reading = row_cells.get(coord, {}) if row_grids is not None else cell
                if (reading.get("bbox") != cell["bbox"] or reading.get("filled_by") or
                        reading.get("unresolved_arrow") or reading.get("split")):
                    continue
                parsed = _count_text(reading.get("text"))
                if not parsed:
                    continue
                raw, count, _ = parsed
                before = string_value(output.at[index, field])
                if before == count or not _compatible(before, raw, count):
                    continue
                if row_grids is not None:
                    if _stock_count(cell.get("text")) != count:
                        continue
                elif not cell.get("row_characters"):
                    if (float(cell.get("conf") or 0) < .90 or
                            _stock_count(cell.get("text_page")) != count or
                            _stock_count(cell.get("text_cell")) != count):
                        continue
                evidence = (_registered_group(reading, parsed, image) if reading.get("row_characters") else
                            _stock_registered_group(reading, parsed, image))
                if not evidence:
                    continue
                output.at[index, field] = count
                trace.append({"page": key[0], "table": key[1], "row": coord[0], "column": field,
                              "physical_col": col, "before": before, "after": count,
                              "rule": "registered_circled_count", "evidence": evidence})
    _carry_links(candidate, output, trace)
    return output, trace

