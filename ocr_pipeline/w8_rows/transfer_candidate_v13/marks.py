import math

import cv2

import numpy as np

from ...w8_hard.marks import _slashed_zero_core, _slashed_zero_loop

def adaptive_slash(image, bbox, allow_loop=False):
    if image is None or not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    if min(x1, y1) < 0 or x2 > image.shape[1] or y2 > image.shape[0] or x2 - x1 < 16 or y2 - y1 < 16:
        return None
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    accepted, evidence = _slashed_zero_core(gray)
    if accepted:
        return {"method": "core", **evidence}
    if allow_loop:
        accepted, evidence = _slashed_zero_loop(gray)
        if accepted:
            return {"method": "loop", **evidence}
    return None


def cell_ink(image, bbox):
    if image is None or not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    if min(x1, y1) < 0 or x2 > image.shape[1] or y2 > image.shape[0] or x2 - x1 < 16 or y2 - y1 < 16:
        return None
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    margin = max(3, round(min(gray.shape) * .055))
    ink = (gray < 175).astype(np.uint8)
    ink[:margin] = 0
    ink[-margin:] = 0
    ink[:, :margin] = 0
    ink[:, -margin:] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    minimum = max(5, round(ink.size * .0015))
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= minimum]
    if not keep:
        return None
    clean = np.isin(labels, keep).astype(np.uint8)
    return clean


def horizontal_mark(ink):
    if ink is None:
        return None
    height, width = ink.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if count < 2:
        return None
    components = sorted((tuple(map(int, s)) for s in stats[1:]), key=lambda s: -s[4])
    x, y, w, h, area = components[0]
    if (sum(s[4] for s in components[1:]) > max(5, area * .07) or w < max(8, .18 * width)
            or h > .28 * height or w / max(h, 1) < 3 or w > .8 * width
            or not .16 <= (x + w / 2) / width <= .84 or not .17 <= (y + h / 2) / height <= .83):
        return None
    return {"box": [x, y, w, h], "area": area, "width_height_ratio": round(w / max(h, 1), 3)}


def glyphs_by_x(ink, characters, bbox):
    if ink is None or not characters:
        return []
    xs = np.flatnonzero(ink.sum(axis=0))
    if not len(xs):
        return []
    groups = []
    for x in xs:
        if groups and x - groups[-1][1] <= 3:
            groups[-1][1] = int(x)
        else:
            groups.append([int(x), int(x)])
    if len(groups) != len(characters):
        return []
    left = float(bbox[0])
    width = float(bbox[2]) - left
    result = []
    for (a, b), char in zip(groups, characters):
        center = left + (a + b) / 2
        if abs(center - float(char.get("x", center))) > max(9, .16 * width):
            return []
        part = ink[:, a:b + 1]
        ys = np.flatnonzero(part.sum(axis=1))
        if not len(ys):
            return []
        result.append((part[ys[0]:ys[-1] + 1], char, [a, int(ys[0]), b - a + 1, int(ys[-1] - ys[0] + 1)]))
    return result


def character_gaps(ink, bbox, chars):
    if ink is None:
        return []
    left, width = float(bbox[0]), ink.shape[1]
    gaps = []
    for i, (a, b) in enumerate(zip(chars, chars[1:])):
        if not a["char"].isdigit() or not b["char"].isdigit():
            continue
        x1 = max(0, min(width, round(float(a["x"]) - left)))
        x2 = max(0, min(width, round(float(b["x"]) - left)))
        if x2 <= x1:
            continue
        empty = np.flatnonzero(ink[:, x1:x2].sum(axis=0) == 0)
        runs = np.split(empty, np.where(np.diff(empty) != 1)[0] + 1) if len(empty) else []
        gaps.append({"index": i, "distance": x2 - x1, "blank_run": max((len(r) for r in runs), default=0)})
    return gaps


def oval_evidence(glyph, diagnostics=None):
    details = diagnostics if diagnostics is not None else {}
    if glyph is None or min(glyph.shape) < 7:
        details["rejected"] = "too_small"
        return None
    h, w = glyph.shape
    if not .48 <= w / h <= 1.65:
        details["rejected"] = "aspect"
        return None
    padded = np.pad(glyph.astype(np.uint8), 2)
    count, _, stats, centers = cv2.connectedComponentsWithStats(1 - padded, 8)
    holes = []
    for i in range(1, count):
        x, y, hw, hh, area = map(int, stats[i])
        if x == 0 or y == 0 or x + hw >= padded.shape[1] or y + hh >= padded.shape[0]:
            continue
        if area >= max(5, .045 * w * h):
            holes.append((area, float(centers[i][0] - 2) / w, float(centers[i][1] - 2) / h))
    holes.sort(reverse=True)
    details["holes"] = holes
    if not holes or len(holes) > 2:
        details["rejected"] = "holes"
        return None
    lines = cv2.HoughLinesP(glyph * 255, 1, np.pi / 180, max(4, round(min(w, h) * .23)),
                            minLineLength=max(5, round(min(w, h) * .68)),
                            maxLineGap=max(2, round(min(w, h) * .10)))
    diagonals = []
    for ax, ay, bx, by in (() if lines is None else lines.reshape(-1, 4)):
        dx, dy = int(bx - ax), int(by - ay)
        length = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(dy, dx)) % 180
        if min(angle, 180 - angle) < 27 or min(angle, 180 - angle) > 70:
            continue
        distance = abs(dy * (w - 1) / 2 - dx * (h - 1) / 2 + bx * ay - by * ax) / max(length, 1)
        if distance <= .15 * min(w, h):
            diagonals.append((length, angle, distance))
    if not diagonals:
        details["rejected"] = "diagonal"
        return None
    diagonals.sort(reverse=True)
    if len(holes) == 2:
        _, x1, y1 = holes[0]
        _, x2, y2 = holes[1]
        if abs(x2 - x1) < .12 or abs(y2 - y1) < .16:
            details["rejected"] = "hole_position"
            return None
        hole_angle = math.degrees(math.atan2((y2 - y1) * h, (x2 - x1) * w)) % 180
        diagonals = [d for d in diagonals if 55 <= min(abs(d[1] - hole_angle), 180 - abs(d[1] - hole_angle)) <= 90]
        if not diagonals:
            details["rejected"] = "hole_angle"
            return None
    else:
        _, x, y = holes[0]
        if not .32 <= x <= .68 or not .34 <= y <= .66:
            details["rejected"] = "hole_center"
            return None
    length, angle, distance = diagonals[0]
    return {"box_size": [w, h], "holes": [[a, round(x, 3), round(y, 3)] for a, x, y in holes],
            "slash_angle": round(angle, 2), "slash_length": round(length, 2), "center_distance": round(distance, 2)}

