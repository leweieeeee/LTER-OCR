import cv2

import numpy as np

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.transfer_candidate_v13.tilted_arrows import _arrow_ink, _bridge, _tilted_segment

from .improved_v2 import _MARKS, _corridor_shaft, _first_shaft

SINGLE_READS = {"0", "O", "o", "4", "6", "8", "D", "U", "Q"}


def first_continuous_shaft(image, bbox):
    ink = _arrow_ink(image, bbox)
    if ink is None:
        return None
    height, width = ink.shape
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, round(.70 * width))), np.uint8))
    ink = cv2.subtract(ink, horizontal)
    lines = cv2.HoughLinesP(ink * 255, 1, np.pi / 180, max(5, round(.17 * height)),
                            minLineLength=max(7, round(.44 * height)), maxLineGap=max(2, round(.07 * height)))
    choices = []
    for ax, ay, bx, by in (() if lines is None else lines.reshape(-1, 4)):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        dy, dx = int(by - ay), int(bx - ax)
        if (dy < .44 * height or abs(dx) > .68 * dy or ay > .55 * height or by < .80 * height or
                not .15 <= (ax + bx) / (2 * width) <= .85):
            continue
        x0, y0, _, _ = (int(round(float(v))) for v in bbox)
        choices.append((dy - abs(dx) * .2, {"kind": "shaft", "top_x": x0 + int(ax), "bottom_x": x0 + int(bx),
                                            "top_y": y0 + int(ay), "bottom_y": y0 + int(by),
                                            "top": round(ay / height, 3), "bottom": round((by + 1) / height, 3),
                                            "height": dy + 1, "partial": True}))
    return max(choices, key=lambda item: item[0])[1] if choices else None


def stroke_path_v6(source, col, rows, cells, image, details=None):
    path, bridges = [], []
    for row in range(source + 1, max(rows, default=source) + 1):
        cell = cells.get((row, col), {})
        if row not in rows or not cell.get("bbox") or cell.get("split"):
            break
        raw = string_value(cell.get("text_before_arrow") if cell.get("filled_by") or cell.get("unresolved_arrow")
                           else cell.get("text")).strip()
        attempt = {"row": row, "raw": raw}
        if details is not None:
            details.append(attempt)
        if raw not in _MARKS and raw not in SINGLE_READS:
            attempt["stop"] = "written_text"
            break
        segment = _tilted_segment(image, cell["bbox"])
        attempt["segment"] = segment
        bridge = None
        if not path:
            if not segment or segment["top"] > .60:
                segment = _first_shaft(image, cell["bbox"]) or first_continuous_shaft(image, cell["bbox"])
            if not segment:
                attempt["stop"] = "no_first_shaft"
                break
        else:
            previous_bbox = cells[row - 1, col]["bbox"]
            if segment and segment["top"] <= .28 and path[-1]["bottom"] >= .75:
                bridge = _bridge(image, path[-1], segment, previous_bbox, cell["bbox"])
            if not bridge and path[-1]["bottom"] >= .75:
                segment = _corridor_shaft(image, cell["bbox"], path[-1], previous_bbox)
                if segment:
                    bridge = _bridge(image, path[-1], segment, previous_bbox, cell["bbox"])
            if not bridge:
                attempt["stop"] = "no_bridge"
                break
        if bridge:
            bridges.append(bridge)
        attempt["chosen_segment"] = segment
        attempt["bridge"] = bridge
        path.append({"row": row, "raw": raw, **segment})
        if segment["kind"] == "head":
            return (path, bridges) if len(path) >= 2 or segment["top"] <= .20 else ([], [])
    return (path, bridges) if len(path) >= 3 and all(s["kind"] == "shaft" for s in path) else ([], [])

