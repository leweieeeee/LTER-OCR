from collections import defaultdict

import cv2

import numpy as np

from .w10_v5_target import value_key

from .w10_v3_target import same_box

def hard_shape_conflict(image, entry, page_boxes):
    value = str(entry.get('value') or '')
    if entry['field'] not in ('TRANSECT', 'OBS_CODE') or not value.isdigit() or '4' not in value:
        return None
    bbox = entry['evidence_bbox']
    source = [b for b in page_boxes if same_box(b.get('bbox'), bbox) and str(b.get('text') or '').strip() == value]
    if len(source) != 1:
        return None
    x1, y1, x2, y2 = map(int, bbox)
    crop = image[max(0, y1-3):min(image.shape[0], y2+3), max(0, x1-3):min(image.shape[1], x2+3)]
    if not crop.size:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    support = defaultdict(list)
    for threshold in (150, 190, 220):
        _, ink = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, round(ink.shape[1]*.65)), 1))
        rule = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
        ink = cv2.bitwise_and(ink, cv2.bitwise_not(cv2.dilate(rule, np.ones((2, 2), np.uint8))))
        ys, xs = np.nonzero(ink)
        if not len(xs) or xs.max() == xs.min() or ys.max() == ys.min():
            continue
        contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        for i, contour in enumerate(contours):
            if hierarchy[0, i, 3] < 0 or cv2.contourArea(contour) < 3:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            nx = (x + w/2 - xs.min()) / (xs.max() - xs.min())
            digit = min(len(value)-1, max(0, int(nx*len(value))))
            area = cv2.contourArea(contour)
            if (value[digit] == '4' and .65 <= w/h <= 1.65 and area/(w*h) >= .35
                    and h/(ys.max()-ys.min()) >= .45):
                support[digit].append({'threshold': threshold, 'x': float(nx), 'area': float(area),
                                       'width': w, 'height': h})
    hard = {i: v for i, v in support.items() if len({x['threshold'] for x in v}) >= 2}
    return {'reason': 'stable_large_loop_in_read_as_four', 'digits': hard} if hard else None


def corroborated(entry, decisions):
    for request, decision in decisions:
        if (request['field'] != entry['field'] or not same_box(request['bbox'], entry['evidence_bbox'])
                or not same_box(request['label_bbox'], entry['label_bbox'])):
            continue
        proposal = decision['v3_proposal']
        if (proposal['reason'] in ('two_stock_models_agree', 'context_two_stock_models_agree')
                and value_key(entry['field'], proposal['value']) == value_key(entry['field'], entry['value'])):
            return True
    return False


def guard_reading(reading, conflicts, decisions=()):
    kept, removed = [], []
    for entry in reading['entries']:
        conflict = next((c for c in conflicts if c['field'] == entry['field']
                         and same_box(c['evidence_bbox'], entry.get('evidence_bbox'))
                         and value_key(c['field'], c['value']) == value_key(entry['field'], entry.get('value'))), None)
        if conflict and not corroborated(entry, decisions):
            removed.append({'entry': entry, 'conflict': conflict['evidence'], 'reason': 'unresolved_scan_shape_conflict'})
        else:
            kept.append(entry)
    return {**reading, 'entries': kept}, removed

