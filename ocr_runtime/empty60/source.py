import re

from collections import Counter, defaultdict

from datetime import date

import cv2

import numpy as np

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.row_formatting import make_contract

from ocr_runtime.four_fixes import repeats_v1

_DATE = re.compile(r"(?<![\d/])(?P<m>\d{1,2})(?P<s>[/.,-])(?P<d>\d{1,2})(?P=s)(?P<y>\d{2}|\d{4})(?![\d/])")


_WORDS = re.compile(r"[A-Za-z]+(?:\s+[A-Za-z]+)*")


_MARK = re.compile(r"[\s.\-–—/\\1IilL|VvJjTtYy]*")


def _text(value):
    return "" if value is None else str(value).strip()


def _valid_date(month, day, year):
    try:
        year_number = int(year) + (2000 if len(year) == 2 else 0)
        date(year_number, int(month), int(day))
    except (ValueError, OverflowError):
        return None
    return f"{int(month)}/{int(day)}/{year}"


def _explicit_dates(text):
    return [(m, value) for m in _DATE.finditer(text) if (value := _valid_date(m["m"], m["d"], m["y"]))]


def _date_repairs(raw):
    if not re.fullmatch(r"[0-9/]{5,10}", raw) or raw.count("/") > 1:
        return set()
    positions = [i for i, char in enumerate(raw) if char == "1"]
    candidates = set()
    for first in positions:
        for second in positions:
            if second <= first or raw.count("/") == 0 and second == first:
                continue
            chars = list(raw)
            chars[first] = chars[second] = "/"
            candidates.update(value for match, value in _explicit_dates("".join(chars)) if len(match["y"]) == 2)
        if raw.count("/") == 1:
            chars = list(raw)
            chars[first] = "/"
            candidates.update(value for match, value in _explicit_dates("".join(chars)) if len(match["y"]) == 2)
    return candidates


def _box(item):
    box = item.get("bbox")
    if box and len(box) == 4:
        return tuple(map(float, box))
    polygon = item.get("poly") or []
    if polygon:
        return (min(p[0] for p in polygon), min(p[1] for p in polygon),
                max(p[0] for p in polygon), max(p[1] for p in polygon))
    return None


def _token_box(box, start, end, length):
    x0, y0, x1, y1 = box
    return (x0 + (x1 - x0) * start / length, y0, x0 + (x1 - x0) * end / length, y1)


def _overlap(a, b):
    return max(0., min(a[1], b[1]) - max(a[0], b[0]))


def _aligned(token, cell):
    x0, y0, x1, y1 = token
    a, b, c, d = cell
    if x1 <= x0 or y1 <= y0 or c <= a or d <= b:
        return False
    return (a <= (x0 + x1) / 2 <= c and b <= (y0 + y1) / 2 <= d and
            _overlap((x0, x1), (a, c)) / (x1 - x0) >= .72 and
            _overlap((y0, y1), (b, d)) / min(y1 - y0, d - b) >= .70)


def _table_date(payload, cell):
    found = defaultdict(list)
    for item in payload["ocr"].get("boxes", []):
        raw, bounds, confidence = _text(item.get("text")), _box(item), float(item.get("conf") or 0)
        if not raw or not bounds or confidence < .90:
            continue
        for match, value in _explicit_dates(raw):
            token = _token_box(bounds, match.start(), match.end(), len(raw))
            if _aligned(token, cell["bbox"]):
                found[value].append({"text": raw, "confidence": confidence, "box": bounds})
    return found


def _glyph(image, box):
    if not box or len(box) != 4:
        return None
    x0, y0, x1, y1 = map(int, box)
    if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0] or x1 - x0 < 20 or y1 - y0 < 20:
        return None
    gray = image[y0 + 4:y1 - 4, x0 + 5:x1 - 5]
    ink = (gray < 185).astype(np.uint8)
    h, w = ink.shape
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.70 * w))), np.uint8))
    ink = cv2.subtract(ink, horizontal)
    ys, xs = np.nonzero(ink)
    if len(xs) < 25:
        return None
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return None
    return cv2.resize(crop.astype(np.float32), (128, 48), interpolation=cv2.INTER_AREA)


def _similarity(a, b):
    if a is None or b is None:
        return 0.
    a = cv2.GaussianBlur(a, (5, 5), 1.4)
    b = cv2.GaussianBlur(b, (5, 5), 1.4)
    padded = cv2.copyMakeBorder(b, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    result = cv2.matchTemplate(padded, a, cv2.TM_CCORR_NORMED)
    return float(result.max())


def _distance(a, b):
    a, b = a.casefold(), b.casefold()
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = next_row
    return row[-1]


def _is_date(field):
    return bool(re.fullmatch(r"(?:DATE|DATE_(?:SORTED|COLLECTED|SAMPLED|RECORDED)|(?:SORTED|COLLECTED|SAMPLE)_DATE)", field))


def _is_sorter(field):
    return field in {"SORTED_BY", "SORTER"}


def _is_species(field):
    return field in {"SPECIES", "SP_CODE", "CODE"}


def _stage(cell):
    return (cell.get("stages") or {}).get("improved") or {}


def _grid_text(cell):
    return _text(cell.get("text"))


def _direct_date(payload, cell, grid_cell):
    explicit = _table_date(payload, cell)
    if len(explicit) == 1:
        value, evidence = next(iter(explicit.items()))
        return value, "aligned saved table date", evidence
    raw, confidence = _grid_text(grid_cell), float(grid_cell.get("conf") or 0)
    if confidence >= .90 and not _explicit_dates(raw):
        candidates = _date_repairs(raw)
        if len(candidates) == 1:
            return next(iter(candidates)), "unique date with OCR 1 as slash", {"raw": raw, "confidence": confidence}
    return None


def _text_candidate(payload, cell, grid_cell, peers, field, context):
    raw, confidence = _grid_text(grid_cell), float(grid_cell.get("conf") or 0)
    if not raw or not _WORDS.fullmatch(raw):
        return None
    if _is_sorter(field) and not re.fullmatch(r"[A-Za-z]{2,4}", raw):
        return None
    if _is_species(field) and not re.fullmatch(r"[A-Za-z]+\s+[A-Za-z]+", raw):
        return None
    row_read = (cell.get("read_evidence") or {}).get("row_reread") or {}
    row_text = _text(row_read.get("row_candidate"))
    row_conf = float(row_read.get("candidate_conf") or 0)
    target = _glyph(payload["image"], cell["bbox"])
    literals = set()
    if _is_species(field):
        survey = _text(context.get("survey_family") or context.get("survey"))
        contract = make_contract({"survey_type": survey}, headers=["SP_CODE"])
        literals = {s.casefold() for s in contract.get("source_value_mappings", {}).get("SP_CODE", {}).get("printed_literals", {})}
    options = defaultdict(list)
    for other, grid_other in peers:
        if other["row"] == cell["row"]:
            continue
        text, conf = _grid_text(grid_other), float(grid_other.get("conf") or 0)
        if conf < .90 or not _WORDS.fullmatch(text) or _stage(other).get("state") != "direct":
            continue
        if _text(_stage(other).get("value")).casefold() != text.casefold():
            continue
        distance = _distance(raw, text)
        if not 0 < distance <= (1 if _is_sorter(field) else 2):
            continue
        if _is_species(field) and (raw.split()[0].casefold() != text.split()[0].casefold()):
            continue
        similarity = _similarity(target, _glyph(payload["image"], other["bbox"]))
        if (row_conf >= .90 and row_text.casefold() == text.casefold() and
                not any(x in _text(row_read.get("decision")) for x in ("cross", "insufficient", "failed"))):
            return text, "saved row reading and independently written same-column text", {
                "raw": raw, "confidence": confidence, "row_read": row_text, "row_confidence": row_conf,
                "peer_row": other["row"], "peer_confidence": conf, "image_similarity": round(similarity, 3)}
        if (_is_species(field) and text.casefold() in literals and confidence >= .80 and
                raw.split()[0].casefold() == "no" and text.split()[0].casefold() == "no"):
            options[text.casefold()].append((1., text, other["row"], conf, similarity))
            continue
        if confidence >= .95:
            continue
        options[text.casefold()].append((similarity, text, other["row"], conf, similarity))
    if not options:
        return None
    scores = sorted((max(values) for values in options.values()), reverse=True)
    best = scores[0]
    if best[0] < .80 or len(scores) > 1 and best[0] - scores[1][0] < .08:
        return None
    reason = "documented phrase and same-column reading" if best[1].casefold() in literals else "same-column text with matching ink shape"
    return best[1], reason, {"raw": raw, "confidence": confidence,
            "peer_row": best[2], "peer_confidence": best[3], "image_similarity": round(best[4], 3)}


def _components(image, boxes):
    if len(boxes) < 3:
        return []
    x0, x1 = max(b[0] for b in boxes.values()) + 5, min(b[2] for b in boxes.values()) - 5
    y0, y1 = min(b[1] for b in boxes.values()), max(b[3] for b in boxes.values())
    if x1 - x0 < 20 or y1 <= y0:
        return []
    ink = (image[y0:y1, x0:x1] < 200).astype(np.uint8)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.65 * ink.shape[1]))), np.uint8))
    ink = cv2.subtract(ink, cv2.dilate(horizontal, np.ones((3, 1), np.uint8)))
    results = []
    row_height = float(np.median([b[3] - b[1] for b in boxes.values()]))
    for kernel in ((9, 3), (max(9, round(.55 * row_height)), 5)):
        connected = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones(kernel, np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
        for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if h < 40 or w < 9 or h < 1.5 * w:
                continue
            part = labels[y:y+h, x:x+w] == label
            widths = [int(np.ptp(np.flatnonzero(row)) + 1) if np.any(row) else 0 for row in part]
            mid, end = float(np.median(widths[h//5:3*h//5])), float(np.percentile(widths[3*h//4:], 85))
            if end < max(9, 2.5 * max(1, mid)):
                continue
            item = {"top": int(y + y0), "bottom": int(y + y0 + h), "width": int(w),
                    "height": int(h), "shaft_width": mid, "head_width": end}
            if not any(abs(p["top"] - item["top"]) < 10 and abs(p["bottom"] - item["bottom"]) < 10 for p in results):
                results.append(item)
    return results


def _component_path(source, boxes, components, column):
    first = boxes.get(source + 1)
    if not first:
        return [], []
    height = first[3] - first[1]
    matches = []
    for c in components:
        if not first[1] <= c["top"] <= first[1] + .85 * height or c["height"] < 1.5 * height or c["width"] > 1.2 * height:
            continue
        rows = [r for r in sorted(boxes) if r > source and
                _overlap((boxes[r][1], boxes[r][3]), (c["top"], c["bottom"])) >= .10 * height]
        if not rows or rows[0] != source + 1 or rows != list(range(source + 1, rows[-1] + 1)):
            continue
        if any(not _MARK.fullmatch(_grid_text(column[r])) for r in rows):
            continue
        matches.append((rows, c))
    if not matches:
        return [], []
    matches.sort(key=lambda item: (item[0][-1], item[1]["height"]))
    rows, evidence = matches[0]
    return [{"row": r} for r in rows], [evidence]


def _sorter_path(source, col, boxes, grid_map, image):
    first, second = boxes.get(source + 1), boxes.get(source + 2)
    if not first or not second or not _MARK.fullmatch(_grid_text(grid_map[source + 1, col])):
        return [], []
    start = repeats_v1._tilted_segment(image, first) or repeats_v1._start_shaft(image, first)
    if not start or start["kind"] != "shaft" or start["top"] > .4 or start["bottom"] < .8:
        return [], []
    path, bridges = repeats_v1.repeat_path(source + 1, col, set(boxes), grid_map, boxes, image)
    if not path:
        return [], []
    height = first[3] - first[1]
    gap = path[0]["top_y"] - start["bottom_y"]
    if not 0 <= gap <= .75 * height or abs(path[0]["top_x"] - start["bottom_x"]) > .25 * height:
        return [], []
    return [{"row": source + 1}, *path], [{"shaft_gap": gap, "row_height": height}, *bridges]


def propose(cells, tables, context):
    proposals = []
    by_table = defaultdict(list)
    for index, cell in enumerate(cells):
        by_table[cell["page"], cell["table"]].append((index, cell))
    for key, indexed in by_table.items():
        payload = tables[key]
        grid = payload["grid"]
        _, names = _column_names(grid)
        grid_cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        positions = {(c["row"], c["col"]): (i, c) for i, c in indexed}
        col_counts = Counter(names)
        direct = {}
        for index, cell in indexed:
            row, col = cell["row"], cell["col"]
            if col >= len(names) or col_counts[names[col]] != 1 or col >= len(grid["col_bounds"]):
                continue
            field = names[col]
            gc = grid_cells.get((row, col))
            if not gc or row <= grid["header_row"] or not (_is_date(field) or _is_sorter(field) or _is_species(field)):
                continue
            stage = _stage(cell)
            if stage.get("state") in {"arrow", "unresolved_arrow"} or stage.get("source_row") is not None:
                continue
            existing = _text(stage.get("value"))
            if _is_date(field):
                if existing and _explicit_dates(existing):
                    continue
                result = _direct_date(payload, cell, gc)
            else:
                peers = [(other, grid_cells[other["row"], col]) for _, other in indexed
                         if other["col"] == col and (other["row"], col) in grid_cells]
                result = _text_candidate(payload, cell, gc, peers, field, context)
                if existing and not _is_species(field):
                    continue
            if not result:
                continue
            value, reason, evidence = result
            if existing == value:
                continue
            direct[row, col] = (value, reason, evidence)
            if not existing:
                rule = {"aligned saved table date": "aligned_saved_date", "unique date with OCR 1 as slash": "unique_date_slash",
                        "saved row reading and independently written same-column text": "corroborated_row_text",
                        "documented phrase and same-column reading": "documented_source_phrase"}.get(reason, "same_column_text_shape")
                evidence_type = "ocr_and_shape" if rule == "same_column_text_shape" else "saved_ocr"
                proposals.append({"index": index, "value": value, "reason": rule, "proof": evidence,
                                  "evidence_type": evidence_type,
                                  "risk": "conservative" if rule == "aligned_saved_date" else "risky"})
        for col, field in enumerate(names):
            if col_counts[field] != 1 or not (field == "TRANSECT" or _is_date(field) or _is_sorter(field) or _is_species(field)):
                continue
            column = {r: gc for (r, c), gc in grid_cells.items() if c == col and (r, c) in positions}
            boxes = {r: tuple(map(int, c["bbox"])) for r, c in column.items() if c.get("bbox")}
            rows = set(column)
            grid_map = {(r, col): c for r, c in column.items()}
            components = _components(payload["image"], boxes)
            for source in sorted(rows):
                index, cell = positions[source, col]
                stage = _stage(cell)
                corrected = direct.get((source, col))
                value = corrected[0] if corrected else _text(stage.get("value"))
                if not value or stage.get("source_row") is not None or stage.get("state") == "arrow":
                    continue
                if corrected is None and (field not in {"TRANSECT", "DATE", "SORTED_BY"} and not _is_species(field)):
                    continue
                if corrected is None and _is_date(field) and not _explicit_dates(value):
                    continue
                if _is_sorter(field) and not re.fullmatch(r"[A-Za-z]{2,4}", value):
                    continue
                if field == "TRANSECT" and (not re.fullmatch(r"\d{1,3}", value) or
                        float(column[source].get("conf") or 0) < .90):
                    continue
                if _is_species(field) and corrected is None and not re.fullmatch(r"[A-Za-z]{2,8}", value):
                    continue
                linked = []
                if corrected:
                    for target in sorted(rows):
                        target_index, target_cell = positions[target, col]
                        target_stage = _stage(target_cell)
                        if (target > source and target_cell["panel"] == cell["panel"] and
                                target_stage.get("state") == "arrow" and target_stage.get("link_valid") and
                                target_stage.get("source_row") == source and target_stage.get("source_col") == col and
                                target_stage.get("source_field") == cell["field"] and not _text(target_stage.get("value"))):
                            linked.append((target_index, target_cell))
                for target_index, target in linked:
                    proposals.append({"index": target_index, "value": value, "reason": "saved_valid_arrow_link",
                                      "proof": {"source_row": source}, "evidence_type": "linked_source", "risk": "risky",
                                      "stage": {"state": "arrow", "source_row": source, "source_col": col,
                                                "source_field": cell["field"], "source_value": value, "link_valid": True}})
                path, bridges = repeats_v1.repeat_path(source, col, rows, grid_map, boxes, payload["image"])
                if not path:
                    path, bridges = _component_path(source, boxes, components, column)
                if not path and _is_sorter(field):
                    path, bridges = _sorter_path(source, col, boxes, grid_map, payload["image"])
                if not path:
                    continue
                destinations = []
                for part in path:
                    target_index, target = positions[part["row"], col]
                    target_stage = _stage(target)
                    if any(target_index == i for i, _ in linked):
                        continue
                    if not _MARK.fullmatch(_grid_text(column[part["row"]])):
                        break
                    if _text(target_stage.get("value")):
                        continue
                    destinations.append((target_index, target))
                if not destinations:
                    continue
                if corrected and _text(stage.get("value")):
                    proposals.append({"index": index, "value": value, "reason": "documented_source_correction",
                                      "proof": corrected[2],
                                      "evidence_type": "ocr_and_shape" if "shape" in corrected[1] else "saved_ocr",
                                      "risk": "risky", "support_index": destinations[0][0]})
                for target_index, target in destinations:
                    proposals.append({"index": target_index, "value": value, "reason": "connected_same_column_arrow",
                                      "proof": bridges, "evidence_type": "linked_source",
                                      "risk": "risky" if corrected else "conservative",
                                      "stage": {"state": "arrow", "source_row": source, "source_col": col,
                                                "source_field": cell["field"], "source_value": value, "link_valid": True}})
    return proposals

