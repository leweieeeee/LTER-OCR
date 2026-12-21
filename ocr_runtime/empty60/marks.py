import re

import cv2

import numpy as np

from ocr_runtime.four_fixes import guard_v1

def field_kind(field):
    name = str(field or "").upper()
    if re.search(r"(?:^|_)COUNT(?:_|$)", name):
        return "count"
    if re.search(r"(?:^|_)TRANSECT_\d+(?:_|$)", name):
        return "tally"
    if re.fullmatch(r"[A-Z]+_\d+(?:\.\d+)?M", name):
        return "measure"
    return None


def count_header(field, cell, grid, context):
    name = str(field or "").upper()
    anonymous = re.fullmatch(r"COL_(\d+)", name)
    if not (anonymous and int(anonymous[1]) == cell["col"] or name in ("TOTAL", "TOTALS")):
        return None
    rows = sorted({c["row"] for c in grid if c["row"] < cell["row"]})[:5]
    schema = {re.sub(r"[^A-Z0-9]+", " ", str(value).upper()).strip()
              for value in (context.get("schema_header") or [])}
    schema_count = any(re.search(r"\bCOUNTS?\b", value) for value in schema)
    for row in rows:
        headers = [c for c in grid if c["row"] == row and not c.get("split") and
                   float(c.get("conf_page") or 0) >= .85]
        target = next((c for c in headers if c["col"] == cell["col"]), None)
        if target is None:
            continue
        label = re.sub(r"\s+", " ", str(target.get("text_page") or "").strip().upper())
        if label in ("COUNT", "COUNTS"):
            return {"row": row, "label": label, "confidence": target["conf_page"]}
        if label not in ("TOTAL", "TOTALS"):
            continue
        nearby_count = any(re.search(r"\bCOUNTS?\b", str(c.get("text_page") or "").upper())
                           for c in headers if c["col"] != cell["col"])
        if nearby_count or schema_count and label in schema:
            return {"row": row, "label": label, "confidence": target["conf_page"]}
    return None


def corroborated_total(value, cell):
    matches = set()
    for reader, raw, conf in readings(cell):
        if conf < .25:
            continue
        match = re.fullmatch(r"[1IilHhTtr|+\s]*\((\d{1,2})\)?", raw)
        if (match[1] if match else raw) == value:
            matches.add(reader)
    return len(matches) >= 2


def split_columns(cell):
    split = cell.get("split") or []
    return split == "columns" or isinstance(split, list) and set(split) == {"columns"}


def crop_ink(image, box):
    bounds = guard_v1._bounds({"bbox": box}, image)
    if not bounds:
        return None
    x1, y1, x2, y2 = bounds
    crop = image[y1:y2, x1:x2]
    ink = (crop < 210).astype(np.uint8)
    width, height = ink.shape[1], ink.shape[0]
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(15, round(.70 * width))), np.uint8))
    ink = cv2.subtract(ink, cv2.dilate(horizontal, np.ones((3, 1), np.uint8)))
    ink[:2, :] = ink[-2:, :] = 0
    ink[:, :2] = ink[:, -2:] = 0
    return ink


def ring_proof(image, cell):
    existing = guard_v1._enclosure(cell, image)
    if existing:
        x1, y1, _, _ = cell["bbox"]
        if "box" in existing:
            x, y, w, h = existing["box"]
        else:
            x, y, a, b, _ = existing["ellipse"]
            w, h = a, b
            x, y = x - w / 2, y - h / 2
        return {"method": "enclosure", "rect": [round(x - x1), round(y - y1), round(w), round(h)], **existing}
    bounds = guard_v1._bounds(cell, image)
    if not bounds:
        return None
    x1, y1, x2, y2 = bounds
    h = y2 - y1
    expanded = [x1, max(0, y1 - round(.20 * h)), x2, min(image.shape[0], y2 + round(.20 * h))]
    ink = crop_ink(image, expanded)
    if ink is None:
        return None
    _, w = ink.shape
    offset = y1 - expanded[1]
    thick = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    best = None
    for dh in (.65, .78, .91, 1.05, 1.15):
        rh = max(10, round(dh * h))
        for dw in (.60, .78, .98, 1.20, 1.45):
            rw = max(8, round(dw * h))
            if rh + 2 > ink.shape[0] or rw + 2 > w:
                continue
            mask = np.zeros((rh + 2, rw + 2), np.uint8)
            cv2.ellipse(mask, (rw // 2 + 1, rh // 2 + 1), (rw // 2, rh // 2), 0, 0, 360, 1, 1)
            scores = cv2.matchTemplate(thick.astype(np.float32), mask.astype(np.float32), cv2.TM_CCORR)
            centers = np.arange(scores.shape[0]) + mask.shape[0] / 2 - offset
            scores[(centers < .32 * h) | (centers > .68 * h), :] = -1
            _, peak, _, loc = cv2.minMaxLoc(scores)
            coverage = float(peak / max(1, mask.sum()))
            if coverage < .73 or best and coverage <= best["coverage"]:
                continue
            x, y = loc
            inner = ink[y + max(3, rh // 4):y + rh + 2 - max(3, rh // 4),
                        x + max(3, rw // 4):x + rw + 2 - max(3, rw // 4)]
            if np.count_nonzero(inner) < max(5, round(.025 * rh * rh)):
                continue
            sample = thick[y:y + mask.shape[0], x:x + mask.shape[1]]
            quadrant = []
            for sy in (0, mask.shape[0] // 2):
                for sx in (0, mask.shape[1] // 2):
                    part = mask[sy:sy + (mask.shape[0] + 1) // 2, sx:sx + (mask.shape[1] + 1) // 2]
                    seen = sample[sy:sy + part.shape[0], sx:sx + part.shape[1]]
                    quadrant.append(float((part * seen).sum() / max(1, part.sum())))
            if sum(q >= .60 for q in quadrant) < 3:
                continue
            best = {"method": "partial_ellipse", "coverage": round(coverage, 3), "rect": [x, y - offset, rw + 2, rh + 2]}
    return best


def circled_stem(image, cell, ring):
    bounds = guard_v1._bounds(cell, image)
    if not bounds or not ring:
        return None
    x1, y1, _, _ = bounds
    x, y, w, h = ring["rect"]
    left, right = round(x1 + x + .25 * w), round(x1 + x + .75 * w)
    top, bottom = round(y1 + y + .18 * h), round(y1 + y + .82 * h)
    if min(left, top) < 0 or right > image.shape[1] or bottom > image.shape[0] or right <= left or bottom <= top:
        return None
    ink = (image[top:bottom, left:right] < 205).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    items = [tuple(map(int, stats[i])) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(4, .01 * h * h)]
    if len(items) != 1:
        return None
    cx, cy, cw, ch, area = items[0]
    if cw <= .25 * h and ch >= .32 * h and ch <= .70 * h and area >= .025 * h * h:
        return {"box": [cx + left, cy + top, cw, ch], "pixels": area}
    return None


def readings(cell):
    result = []
    for reader in ("page", "cell", "row"):
        if reader == "page" and split_columns(cell):
            continue
        raw = str(cell.get("text_" + reader) or "").strip()
        try:
            conf = float(cell.get("conf_" + reader) or 0)
        except (TypeError, ValueError):
            continue
        if conf < .10 or conf > 1:
            continue
        result.append((reader, raw, conf))
    return result


def circled_value(cell, image):
    seen = readings(cell)
    candidates = []
    for reader, raw, conf in seen:
        match = re.fullmatch(r"[1IilHhTtr|+\s]*\((\d{1,2})\)?", raw)
        if not match:
            match = re.fullmatch(r"[1IilHhTtr|+]+\s+(\d{1,2})\)", raw)
        if match:
            candidates.append((match[1], conf, True))
        elif match := re.fullmatch(r"[1IilHhTtr|+]+\s+(\d{1,2})\)?", raw):
            candidates.append((match[1], conf, False))
        elif re.fullmatch(r"\d{1,2}", raw):
            candidates.append((raw, conf, False))
    ring = ring_proof(image, cell) if candidates or any(raw in ("I", "l", "|") and conf >= .50 for _, raw, conf in seen) else None
    if not ring:
        return None
    options = []
    for value, conf, explicit in candidates:
        agree = [item for item in candidates if item[0] == value]
        conflict = any(v != value and c >= .85 and not explicit_ring for v, c, explicit_ring in candidates)
        if conflict:
            continue
        if (explicit and conf >= .72) or (len(agree) >= 2 and max(c for _, c, _ in agree) >= .25):
            options.append(value)
    if len(set(options)) != 1:
        if not options and any(raw in ("I", "l", "|") and conf >= .50 for _, raw, conf in seen):
            stem = circled_stem(image, cell, ring)
            if stem:
                return "1", "circled_stem", {"ring": ring, "stem": stem}, "risky"
        return None
    return options[0], "circled_total", ring, "conservative"


def slash_proof(image, cell):
    ink = crop_ink(image, cell.get("bbox"))
    if ink is None:
        return None
    h, w = ink.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for i in range(1, count):
        x, y, cw, ch, area = map(int, stats[i])
        if not (.45 * h <= ch <= .96 * h and .42 <= cw / max(1, ch) <= 1.45):
            continue
        local = (labels[y:y + ch, x:x + cw] == i).astype(np.uint8)
        padded = np.pad(local, 2)
        n, _, holes, _ = cv2.connectedComponentsWithStats(1 - padded)
        has_hole = any(holes[j, cv2.CC_STAT_LEFT] > 0 and holes[j, cv2.CC_STAT_TOP] > 0 and
                       holes[j, cv2.CC_STAT_LEFT] + holes[j, cv2.CC_STAT_WIDTH] < padded.shape[1] and
                       holes[j, cv2.CC_STAT_TOP] + holes[j, cv2.CC_STAT_HEIGHT] < padded.shape[0] and
                       holes[j, cv2.CC_STAT_AREA] >= max(4, .015 * ch * ch) for j in range(1, n))
        if not has_hole:
            continue
        segments = cv2.HoughLinesP(local * 255, 1, np.pi / 180, max(7, round(.20 * ch)),
                                   minLineLength=max(8, round(.62 * ch)), maxLineGap=max(2, round(.12 * ch)))
        for line in segments.reshape(-1, 4) if segments is not None else ():
            ax, ay, bx, by = map(int, line)
            if (ax - bx) * (ay - by) < 0 and abs(by - ay) >= .55 * ch and abs(bx - ax) >= .42 * cw:
                return {"box": [x, y, cw, ch], "diagonal": [ax, ay, bx, by]}
    return None


def one_stroke(image, cell):
    ink = crop_ink(image, cell.get("bbox"))
    if ink is None:
        return None
    h, w = ink.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    for i in range(1, n):
        x, y, cw, ch, _ = map(int, stats[i])
        if ch >= .88 * h and cw <= .14 * h and (x <= .04 * w or x + cw >= .96 * w):
            ink[labels == i] = 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    components = [tuple(map(int, stats[i])) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(4, .003 * h * h)]
    if len(components) != 1:
        return None
    x, y, cw, ch, area = components[0]
    if (.44 * h <= ch <= .84 * h and cw <= .24 * h and y >= .08 * h and y + ch <= .92 * h and
            area >= .035 * h * h and area <= .19 * h * h):
        x1, y1, _, y2 = (round(v) for v in cell["bbox"])
        left, right = max(0, round(x1 + x - .10 * h)), min(image.shape[1], round(x1 + x + cw + .10 * h))
        for top, bottom in ((max(0, round(y1 - .16 * h)), max(0, y1 - 3)),
                            (min(image.shape[0], y2 + 3), min(image.shape[0], round(y2 + .16 * h)))):
            if right > left and bottom > top and np.count_nonzero(image[top:bottom, left:right] < 210) >= max(4, .12 * h):
                return None
        return {"box": [x, y, cw, ch], "pixels": area}
    return None


def propose(cells, tables, context):
    proposals = []
    for index, physical in enumerate(cells):
        if str((physical.get("stages") or {}).get("improved", {}).get("value") or "").strip():
            continue
        kind = field_kind(physical.get("field"))
        table = tables.get((physical["page"], physical["table"]))
        if not table:
            continue
        grid = table["grid"].get("cells", [])
        cell = next((c for c in grid if c["row"] == physical["row"] and c["col"] == physical["col"]), None)
        if not cell or (cell.get("split") and not split_columns(cell)) or cell.get("frame_only_blank"):
            continue
        image = table["image"]
        if not kind:
            header = count_header(physical.get("field"), cell, grid, context)
            answer = circled_value(cell, image) if header else None
            if answer and corroborated_total(answer[0], cell):
                value, _, proof, _ = answer
                proposals.append({"index": index, "value": value, "reason": "headed_circled_total", "risk": "conservative",
                                  "evidence_type": "ocr_and_shape", "proof": {"header": header, "ring": proof}})
            continue
        answer = circled_value(cell, image) if kind in ("count", "tally") else None
        if answer:
            value, reason, proof, risk = answer
            proposals.append({"index": index, "value": value, "reason": reason, "risk": risk,
                              "evidence_type": "ocr_and_shape", "proof": proof})
            continue
        if kind not in ("count", "measure"):
            continue
        zero = slash_proof(image, cell)
        if zero:
            seen = readings(cell)
            if any(raw == "0" and conf >= .65 for _, raw, conf in seen):
                proposals.append({"index": index, "value": "0", "reason": "slashed_zero_read", "risk": "conservative",
                                  "evidence_type": "ocr_and_shape", "proof": zero})
                continue
            if any(raw in ("a", "A", "8", "O", "o", "D") and conf >= .85 for _, raw, conf in seen):
                proposals.append({"index": index, "value": "0", "reason": "slashed_zero_shape", "risk": "risky",
                                  "evidence_type": "ocr_and_shape", "proof": zero})
                continue
        if kind == "count" and not cell.get("split"):
            stroke = one_stroke(image, cell)
            if stroke:
                proposals.append({"index": index, "value": "1", "reason": "isolated_count_stroke", "risk": "risky",
                                  "evidence_type": "shape_only", "proof": stroke})
    return proposals

