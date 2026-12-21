from ocr_pipeline.w8_hard.engine import string_value

from .stroke_marks_v6 import stroke_path_v6

def direct_page_write(cell, boxes):
    if not cell.get("bbox") or cell.get("filled_by") or cell.get("unresolved_arrow"):
        return False
    text = string_value(cell.get("text_page")).strip().casefold()
    if not text or float(cell.get("conf_page") or 0) < .85:
        return False
    x0, y0, x1, y1 = cell["bbox"]
    height = y1 - y0
    if height <= 0:
        return False
    for box in boxes:
        if (not box.get("bbox") or string_value(box.get("text")).strip().casefold() != text or
                float(box.get("conf") or 0) < .85):
            continue
        a, b, c, d = box["bbox"]
        area = (c - a) * (d - b)
        overlap = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
        if (area > 0 and overlap / area >= .75 and d - b <= 1.30 * height and
                y0 <= (b + d) / 2 <= y1):
            return True
    return False


def guarded_stroke_path(source, col, rows, cells, image, boxes):
    path, bridges = stroke_path_v6(source, col, rows, cells, image)
    for index, segment in enumerate(path):
        if direct_page_write(cells.get((segment["row"], col), {}), boxes):
            path, bridges = path[:index], bridges[:max(0, index - 1)]
            break
    if not path:
        return [], []
    first = cells.get((path[0]["row"], col), {})
    raw = string_value(first.get("text_before_arrow") if first.get("filled_by") or first.get("unresolved_arrow")
                       else first.get("text")).strip()
    explicit = bool(first.get("filled_by") or first.get("unresolved_arrow") or not raw)
    if (len(path) == 1 and not explicit) or (path[-1]["kind"] != "head" and len(path) < 3):
        return [], []
    return path, bridges

