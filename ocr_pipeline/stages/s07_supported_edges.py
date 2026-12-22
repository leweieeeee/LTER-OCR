import math

import cv2

import numpy as np

from .s07_grid import _detect_header_row

def _spaced(values, gap):
    result = []
    for value in sorted(values):
        if not result or value - result[-1] >= gap:
            result.append(value)
    return result


def _separate_intervals(intervals):
    result = []
    for a, b in sorted(set(intervals), key=lambda pair: pair[1] - pair[0]):
        if b <= a:
            continue
        if all(min(b, d) - max(a, c) < .5 * min(b - a, d - c) for c, d in result):
            result.append((a, b))
    return sorted(result)


def _line_strength(gray, axis, coordinate, intervals):
    size = gray.shape[1] if axis == "x" else gray.shape[0]
    p = int(round(coordinate))
    if not 8 <= p < size - 8:
        return 0.0
    scores = []
    for a, b in intervals:
        limit = gray.shape[0] if axis == "x" else gray.shape[1]
        a, b = max(0, int(math.ceil(a + 3))), min(limit, int(math.floor(b - 3)))
        if b - a < 8:
            continue
        strip = gray[a:b, :] if axis == "x" else gray[:, a:b].T
        line = strip[:, p - 2:p + 3].min(axis=1).astype(float)
        neighbor = np.concatenate((strip[:, p - 8:p - 4], strip[:, p + 5:p + 9]), axis=1)
        background = np.median(neighbor, axis=1)
        scores.append(float(np.mean(background - line > 12)))
    return float(np.median(scores)) if scores else 0.0


def _edge_groups(gray, boxes, axis, height):
    lo, hi, other_lo, other_hi = (0, 2, 1, 3) if axis == "x" else (1, 3, 0, 2)
    tolerance = max(3.0, .16 * height)
    entries = sorted((float(box[edge]), side, i)
                     for i, box in enumerate(boxes) for edge, side in ((lo, 0), (hi, 1)))
    groups = []
    for entry in entries:
        if not groups or entry[0] - groups[-1][0][0] > tolerance:
            groups.append([])
        groups[-1].append(entry)
    result = []
    for group in groups:
        starts = [boxes[i] for _, side, i in group if side == 0]
        ends = [boxes[i] for _, side, i in group if side == 1]
        intervals = [(max(a[other_lo], b[other_lo]), min(a[other_hi], b[other_hi]))
                     for a in starts for b in ends
                     if min(a[other_hi], b[other_hi]) - max(a[other_lo], b[other_lo])
                     >= .6 * min(a[other_hi] - a[other_lo], b[other_hi] - b[other_lo])]
        independent = _separate_intervals(intervals)
        all_intervals = [(boxes[i][other_lo], boxes[i][other_hi]) for _, _, i in group]
        if axis == "x":
            count = len(_spaced([(a + b) / 2 for a, b in all_intervals], .45 * height))
            opposed = len(_spaced([(a + b) / 2 for a, b in independent], .45 * height))
        else:
            count, opposed = len(_separate_intervals(all_intervals)), len(independent)
        coordinate = float(np.median([p for p, _, _ in group]))
        strength = _line_strength(gray, axis, coordinate, independent or all_intervals)
        result.append({"coordinate": round(coordinate, 2), "count": count, "opposed": opposed,
                       "strength": round(strength, 4)})
    return result


def _columns(gray, cols, boxes, height):
    edges = _edge_groups(gray, boxes, "x", height)
    strong = [edge for edge in edges if edge["count"] >= 4 and edge["strength"] >= .12]
    if not strong:
        return cols, [], {"status": "no_visible_repeated_edges", "edges": edges}
    minimum = max(5, math.ceil(.55 * max(edge["count"] for edge in strong)))
    selected = [edge for edge in strong if edge["count"] >= minimum]
    tolerance = max(5.0, .22 * height)
    links = []
    for left, right in zip(selected[:-1], selected[1:]):
        a, b = left["coordinate"], right["coordinate"]
        spans = [((box[1] + box[3]) / 2) for box in boxes
                 if abs(box[0] - a) <= tolerance and abs(box[2] - b) <= tolerance]
        links.append(len(_spaced(spans, .45 * height)))
    runs, run = [], []
    for i, edge in enumerate(selected):
        if i and links[i - 1] < minimum:
            if run:
                runs.append(run)
            run = []
        run.append(edge)
    if run:
        runs.append(run)
    runs = [run for run in runs if len(run) >= 4 and
            all(edge["opposed"] >= max(3, minimum // 2) for edge in run[1:-1])]
    trace = {"status": "no_repeated_column_run", "minimum": minimum, "edges": edges, "links": links}
    if not runs:
        return cols, [], trace
    left, right = min(c[0] for c in cols), max(c[1] for c in cols)
    run = max(runs, key=lambda group: (len(group), min(right, group[-1]["coordinate"]) -
                                       max(left, group[0]["coordinate"])))
    points = [edge["coordinate"] for edge in run]
    old_edges = [p for pair in cols for p in pair]
    new_internal = [p for p in points[1:-1] if min(abs(p - q) for q in old_edges) > tolerance]
    overlapping = any(a[1] > b[0] + tolerance for a, b in zip(cols[:-1], cols[1:]))
    extension = points[0] < left - height or points[-1] > right + height
    covered = max(0.0, min(right, points[-1]) - max(left, points[0])) / max(1.0, right - left)
    if covered < .85 or not (len(new_internal) >= 2 or overlapping or extension):
        trace.update(status="existing_columns_supported", candidate=points, coverage=round(covered, 4))
        return cols, [], trace
    points = [min(old_edges, key=lambda q: abs(p - q)) if min(abs(p - q) for q in old_edges) <= tolerance
              else p for p in points]
    proposed = [[a, b] for a, b in zip(points[:-1], points[1:])]
    if any(b - a < 12 for a, b in proposed):
        trace.update(status="rejected_narrow_column", candidate=points)
        return cols, [], trace
    trace.update(status="recovered_columns", candidate=points, new_internal=new_internal)
    return proposed, [{"evidence": "repeated_s05_edges_and_visible_vertical_lines",
                       "previous_columns": cols, "columns": proposed}], trace


def _rows(gray, rows, boxes, text_boxes, height):
    edges = _edge_groups(gray, boxes, "y", height)
    candidates = [edge["coordinate"] for edge in edges if edge["opposed"] >= 2 and edge["strength"] >= .18]
    result, changes = [], []
    for a, b in rows:
        if b - a < 1.55 * height:
            result.append([a, b])
            continue
        inside = [p for p in candidates if a + .65 * height < p < b - .65 * height]
        points = [a, *inside, b]
        if inside and all(.65 * height <= v - u <= 1.35 * height for u, v in zip(points[:-1], points[1:])):
            result.extend([u, v] for u, v in zip(points[:-1], points[1:]))
            changes.append({"evidence": "repeated_s05_edges_and_visible_horizontal_lines",
                            "previous_row": [a, b], "boundaries": inside})
        else:
            result.append([a, b])
    top = result[0][0]
    preceding = []
    while True:
        nearby = [p for p in candidates if .75 * height <= top - p <= 1.25 * height]
        if not nearby:
            break
        p = min(nearby, key=lambda q: abs(top - q - height))
        preceding.append(p)
        top = p
    if len(preceding) >= 3:
        estimate = top - height
        possible = [p for p in range(round(estimate - .12 * height), round(estimate + .12 * height) + 1)
                    if 8 <= p < gray.shape[0] - 8]
        header_boxes = [box for box in text_boxes if estimate - .12 * height <= (box["bbox"][1] + box["bbox"][3]) / 2 < top]
        anchors = [{"row": 1, "text": box["text"], "conf": box.get("conf", 0)} for box in header_boxes]
        is_header = _detect_header_row(anchors, 2) == 1
        intervals = [(box["bbox"][0], box["bbox"][2]) for box in header_boxes if box.get("conf", 0) > .5]
        choices = [(p, _line_strength(gray, "y", p, intervals)) for p in possible]
        boundary, strength = max(choices, key=lambda pair: (pair[1], -abs(pair[0] - estimate)), default=(0, 0.0))
        if is_header and strength >= .18 and boundary < top:
            points = [float(boundary), *reversed(preceding), float(rows[0][0])]
            result = [[u, v] for u, v in zip(points[:-1], points[1:])] + result
            changes.append({"evidence": "visible_rows_above_grid_with_existing_header_anchor",
                            "previous_top": rows[0][0], "boundaries": points, "header_strength": round(strength, 4)})
    return result, changes, {"edges": edges, "preceding": preceding}


def _line_mask(gray, axis, coordinates, bounds, height):
    mask = np.zeros(gray.shape, np.uint8)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 8)
    for coordinate in coordinates:
        p = int(round(coordinate))
        if axis == "x":
            a, b = max(0, p - 5), min(gray.shape[1], p + 6)
            lo, hi = max(0, int(bounds[0])), min(gray.shape[0], int(bounds[1]))
            if a >= b or lo >= hi:
                continue
            source = bw[lo:hi, a:b]
            line = cv2.morphologyEx(source, cv2.MORPH_OPEN,
                                    cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, round(.55 * height)))))
            mask[lo:hi, a:b] |= line
        else:
            a, b = max(0, p - 3), min(gray.shape[0], p + 4)
            lo, hi = max(0, int(bounds[0])), min(gray.shape[1], int(bounds[1]))
            if a >= b or lo >= hi:
                continue
            source = bw[a:b, lo:hi]
            line = cv2.morphologyEx(source, cv2.MORPH_OPEN,
                                    cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, round(.55 * height)), 1)))
            mask[a:b, lo:hi] |= line
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


def analyze_geometry(img, rows, cols, cells, boxes):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    empty = np.zeros(gray.shape, np.uint8)
    if len(rows) < 4 or len(cols) < 2:
        return rows, cols, empty, [], {"status": "insufficient_grid"}
    heights = [b - a for a, b in rows if b - a > 10]
    if not heights:
        return rows, cols, empty, [], {"status": "invalid_rows"}
    height = float(np.median(heights))
    eligible = [c["bbox"] for c in cells if c.get("score", 0) >= .65 and
                .6 * height <= c["bbox"][3] - c["bbox"][1] <= 1.45 * height and
                0 <= c["bbox"][0] < c["bbox"][2] <= gray.shape[1] and
                0 <= c["bbox"][1] < c["bbox"][3] <= gray.shape[0]]
    if len(eligible) < 12:
        return rows, cols, empty, [], {"status": "insufficient_detected_cells"}
    new_cols, x_changes, x_trace = _columns(gray, cols, eligible, height)
    new_rows, y_changes, y_trace = _rows(gray, rows, eligible, boxes, height)
    mask = empty.copy()
    if x_changes:
        mask |= _line_mask(gray, "x", [p for col in new_cols for p in col],
                           (new_rows[0][0], new_rows[-1][1]), height)
    if y_changes:
        coordinates = [p for change in y_changes for p in change["boundaries"]]
        mask |= _line_mask(gray, "y", coordinates, (new_cols[0][0], new_cols[-1][1]), height)
    changes = x_changes + y_changes
    return new_rows, new_cols, mask, changes, {"height": round(height, 2),
           "columns": x_trace, "rows": y_trace, "changes": changes}


def transform_geometry(img, rows, cols, cells, boxes, ink, lines_mask, family, trace=None):
    new_rows, new_cols, mask, changes, evidence = analyze_geometry(img, rows, cols, cells, boxes)
    if trace is not None:
        trace.update(evidence)
    if not changes:
        return rows, cols, ink, lines_mask, []
    new_ink = ink.copy()
    new_ink[mask > 0] = 0
    return new_rows, new_cols, new_ink, cv2.bitwise_or(lines_mask, mask), changes

