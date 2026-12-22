import cv2

import numpy as np

def shape_conflict(image, bbox, value):
    digits = str(value or '').strip()
    if not digits.isdigit() or not 1 <= len(digits) <= 6:
        return None
    x1, y1, x2, y2 = map(int, bbox)
    crop = image[max(0, y1-2):min(image.shape[0], y2+2), max(0, x1-2):min(image.shape[1], x2+2)]
    if not crop.size or min(crop.shape[:2]) < 10:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, round(ink.shape[1] * .70)), 1))
    rule = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    ink = cv2.bitwise_and(ink, cv2.bitwise_not(cv2.dilate(rule, np.ones((2, 2), np.uint8))))
    columns = np.flatnonzero(np.count_nonzero(ink, axis=0) >= 2)
    if not columns.size:
        return None
    groups = [g for g in np.split(columns, np.flatnonzero(np.diff(columns) > 3) + 1) if len(g)]
    if len(groups) != len(digits):
        return None
    conflicts = []
    for i, (digit, group) in enumerate(zip(digits, groups, strict=True)):
        strip = ink[:, group[0]:group[-1]+1]
        ys = np.flatnonzero(np.count_nonzero(strip, axis=1))
        if not ys.size:
            continue
        strip = strip[ys[0]:ys[-1]+1]
        contours, hierarchy = cv2.findContours(strip, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        holes = [c for j, c in enumerate(contours) if hierarchy[0, j, 3] >= 0 and cv2.contourArea(c) >= 3]
        centers = [(cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] / 2) / strip.shape[0] for c in holes]
        if holes and (digit in '12357' or digit == '4' and any(y >= .55 for y in centers)
                      or digit == '6' and len(holes) > 1 or digit == '8' and len(holes) > 2):
            conflicts.append({'index': i, 'digit': digit, 'hole_centers_y': centers})
    return {'reason': 'digit_shape_conflicts_with_page_read', 'digits': conflicts} if conflicts else None

