import re

import cv2

import numpy as np

from ..transfer_candidate_v13.marks import cell_ink

_DASH = re.compile(r"[-‐‑‒–—−]{1,3}")


def dash_text(value):
    return bool(_DASH.fullmatch(str(value or "").strip()))


def decimal_supported(dots):
    supported = []
    for item in dots or []:
        dot, left, right = (item.get(k) for k in ("dot", "left", "right"))
        if not dot or not left or not right:
            continue
        center = dot[1] + dot[3] / 2
        baselines = [part[1] + part[3] for part in (left, right)]
        heights = [part[3] for part in (left, right)]
        if all(-.12 * height <= base - center <= .30 * height for base, height in zip(baselines, heights)):
            supported.append(item.get("threshold"))
    return len(set(supported)) >= 2


def mark_ink(image, bbox):
    ink = cell_ink(image, bbox)
    if ink is None:
        return None
    height, width = ink.shape
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.65 * width))), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(12, round(.92 * height)), 1), np.uint8))
    ink = cv2.subtract(ink, cv2.max(horizontal, vertical))
    margin_y, margin_x = max(5, round(.13 * height)), max(6, round(.07 * width), round(.14 * height))
    ink[:margin_y] = ink[-margin_y:] = 0
    ink[:, :margin_x] = ink[:, -margin_x:] = 0
    return ink if np.any(ink) else None


def line_evidence(image, bbox):
    ink = mark_ink(image, bbox)
    if ink is None:
        return None
    height, width = ink.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    parts = sorted((tuple(map(int, p)) for p in stats[1:]), key=lambda p: -p[4])
    if count < 2 or not parts:
        return None
    x, y, w, h, area = parts[0]
    joined, rest = [parts[0]], []
    for part in sorted(parts[1:], key=lambda p: p[0]):
        a, b, c, d, n = part
        gap = max(0, a - (x + w), x - (a + c))
        if gap <= .35 * height and abs((b + d / 2) - (y + h / 2)) <= .14 * height:
            joined.append(part)
            x0, y0 = min(x, a), min(y, b)
            w, h = max(x + w, a + c) - x0, max(y + h, b + d) - y0
            x, y, area = x0, y0, area + n
        else:
            rest.append(part)
    if (w < max(6, .14 * height) or w > .80 * width or h > .34 * height or w < 1.8 * max(h, 1)
            or not .15 <= (x + w / 2) / width <= .85 or not .18 <= (y + h / 2) / height <= .82
            or sum(p[4] for p in rest) > max(5, .07 * area)):
        return None
    return {"box": [x, y, w, h], "area": area, "parts": joined, "other_area": sum(p[4] for p in rest)}


def upright_one_evidence(image, bbox, character, diagnostics=None):
    details = diagnostics if diagnostics is not None else {}
    ink = mark_ink(image, bbox)
    if ink is None or not character or "x" not in character:
        return None
    height, width = ink.shape
    center = float(character["x"]) - float(bbox[0])
    radius = 1.05 * height
    left, right = max(0, round(center - radius)), min(width, round(center + radius))
    if right - left < 8:
        return None
    crop = ink[:, left:right]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(crop, 8)
    selected = []
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if area >= 5 and abs(left + x + w / 2 - center) <= .55 * height:
            selected.append(i)
    if not selected:
        return None
    crop = np.isin(labels, selected).astype(np.uint8)
    ys, xs = np.nonzero(crop)
    if len(xs) < 12:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    details["bounds"] = [left + x0, y0, w, h]
    if h < .43 * height or w > 1.70 * h:
        return None
    glyph = crop[y0:y1+1, x0:x1+1]
    lines = cv2.HoughLinesP(glyph * 255, 1, np.pi / 180, max(5, round(.22 * h)),
                            minLineLength=max(5, round(.35 * h)), maxLineGap=max(2, round(.08 * h)))
    vertical, diagonal = [], []
    for ax, ay, bx, by in (() if lines is None else lines.reshape(-1, 4)):
        dx, dy = int(bx - ax), int(by - ay)
        length = float(np.hypot(dx, dy))
        if not dy or length < .35 * h:
            continue
        ratio = abs(dx / dy)
        middle_x, middle_y = (ax + bx) / 2, (ay + by) / 2
        if abs(middle_x - (w-1)/2) > max(3, .22 * w) or abs(middle_y - (h-1)/2) > .28 * h:
            continue
        line = [int(ax), int(ay), int(bx), int(by), round(length, 2)]
        if ratio <= .30 and length >= .40 * h:
            vertical.append(line)
        elif .48 <= ratio <= 2.1 and length >= .56 * h:
            diagonal.append(line)
    details.update({"vertical": vertical, "diagonal": diagonal})
    if not vertical or diagonal:
        return None
    if w > .48 * h:
        middle = glyph[round(.28*h):round(.72*h)]
        band = max(2, round(.15*w))
        if not np.any(middle[:, :band]) or not np.any(middle[:, -band:]):
            return None
    return {"box": [left + x0, y0, w, h], "vertical": vertical, "diagonal": diagonal}

