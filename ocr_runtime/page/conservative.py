import re

import cv2

import numpy as np

def header_role(grid, col):
    text = ' '.join(str(c.get('text') or '') for c in grid['cells']
                    if c['col'] == col and c['row'] <= grid['header_row']).upper()
    words = set(re.findall(r'[A-Z]+', text))
    if words & {'SIDE', 'DIRECTION', 'ORIENTATION'}:
        return 'side'
    if words & {'SPECIES', 'CODE', 'TAXON', 'NAME', 'SUBSTRATE', 'NOTES', 'COMMENTS'}:
        return 'text'
    if words & {'TRANSECT', 'TRANSECTS', 'PLOT', 'QUAD', 'QUADRAT', 'SECTION', 'STATION', 'TAG', 'TR'}:
        return 'identifier'
    if words & {'COUNT', 'SIZE', 'DEPTH', 'DISTANCE', 'DIST', 'FROND', 'FRONDS', 'LENGTH', 'HEIGHT',
                'WEIGHT', 'DENSITY', 'COVER', 'PERCENT', 'AREA', 'FREQUENCY', 'WIDTH', 'N', 'E', 'S', 'W'}:
        return 'number'
    return 'unknown'


def valid_text(text, role):
    text = str(text or '').strip()
    if re.fullmatch(r'[-–—]+', text):
        return True
    if not text or any(ord(c) < 32 or ord(c) > 126 for c in text):
        return False
    if role == 'side':
        return bool(re.fullmatch(r'(?:I|O|IN|OFF|ON|N|E|S|W|NE|NW|SE|SW|INSHORE|OFFSHORE)', text, re.I))
    if role == 'number':
        number = r'[+-]?(?:\d+(?:[.,]\d+)?|\.\d+)'
        expression = number + r'(?:\s*[-/xX]\s*' + number + r')?(?:\s*\(\s*' + number + r'\s*\))?%?'
        return bool(re.fullmatch(expression, text) or re.fullmatch(r'\(\s*' + number + r'\s*\)', text))
    if role == 'identifier':
        return bool(re.fullmatch(r'[A-Za-z0-9]+(?:[-/.][A-Za-z0-9]+)*', text))
    return bool(re.search(r'[A-Za-z0-9]', text)) and not bool(re.search(r'[^A-Za-z0-9\s.,/()\-+%#\']', text))


def letters_and_digits(text):
    return ''.join(c.upper() for c in str(text or '') if c.isalnum())


def crossing_stroke(ink, bbox):
    x1, y1, x2, y2 = map(lambda v: int(round(v)), bbox)
    h, w = ink.shape
    height = y2-y1
    if height < 10 or x2-x1 < 6:
        return False
    margin = max(4, round(.25*height))
    left, top, right, bottom = max(0, x1+2), max(0, y1-margin), min(w, x2-2), min(h, y2+margin)
    if right <= left or bottom <= top:
        return False
    crop = (ink[top:bottom, left:right] > 0).astype(np.uint8)*255
    lines = cv2.HoughLinesP(crop, 1, np.pi/180, threshold=max(7, round(.35*height)),
                            minLineLength=round(.90*height), maxLineGap=max(2, round(.08*height)))
    if lines is None:
        return False
    for a, b, c, d in lines.reshape(-1, 4):
        ya, yb = sorted((int(b)+top, int(d)+top))
        dx, dy = abs(int(c)-int(a)), yb-ya
        if dy >= .90*height and dx <= .55*dy and (ya < y1-.10*height or yb > y2+.10*height):
            return True
    return False


def uncovered_ink(ink, bbox, boxes, ids):
    if not ids:
        return None
    x1, y1, x2, y2 = map(lambda v: int(round(v)), bbox)
    h, w = ink.shape
    x1, y1, x2, y2 = max(0, x1+3), max(0, y1+3), min(w, x2-3), min(h, y2-3)
    if x2 <= x1 or y2 <= y1:
        return None
    region = (ink[y1:y2, x1:x2] > 0).astype(np.uint8)
    total = cv2.countNonZero(region)
    if total < 10:
        return None
    mask = np.zeros(region.shape, np.uint8)
    wanted = set(ids)
    for box in boxes:
        if box.get('page_box_id') not in wanted:
            continue
        points = box.get('poly') or []
        if len(points) < 3:
            continue
        polygon = np.array([[round(x-x1), round(y-y1)] for x, y in points], np.int32)
        cv2.fillPoly(mask, [polygon], 1)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    outside = cv2.countNonZero(region & (1-mask))
    return {'outside_pixels': outside, 'ink_pixels': total, 'outside_fraction': outside/total}


def choose(trace, role, ink, boxes, cell):
    before = str(trace.get('before') or '').strip()
    candidate = str(trace.get('candidate') or '').strip()
    confidence = float(trace.get('candidate_conf') or 0)
    before_conf = float(trace.get('before_conf') or 0)
    evidence = {'role': role, 'before_valid': valid_text(before, role), 'candidate_valid': valid_text(candidate, role),
                'crossing_stroke': None, 'uncovered_ink': None}
    if not trace.get('requested'):
        return False, 'not_requested', evidence
    if trace.get('decision') == 'recognition_failed':
        return False, 'recognition_failed', evidence
    if not candidate:
        return False, 'empty_reread', evidence
    if candidate == before:
        return False, 'same_text', evidence
    if before and letters_and_digits(before) == letters_and_digits(candidate):
        return False, 'punctuation_only_page_retained', evidence
    if not evidence['candidate_valid']:
        return False, 'candidate_does_not_fit_heading', evidence
    evidence['crossing_stroke'] = crossing_stroke(ink, trace['bbox'])
    if evidence['crossing_stroke']:
        return False, 'stroke_crosses_row_boundary', evidence
    if not before:
        threshold = .70 if role in {'unknown', 'text'} else .55
        if confidence < threshold:
            return False, 'gap_reread_confidence_too_low', evidence
        return True, 'visible_gap_filled', evidence
    if evidence['before_valid']:
        old, new = letters_and_digits(before), letters_and_digits(candidate)
        if not old or old not in new or len(new) <= len(old) or before_conf >= .65 or confidence < .82:
            return False, 'plausible_page_read_retained', evidence
        evidence['uncovered_ink'] = uncovered_ink(ink, trace['bbox'], boxes,
                                                  cell.get('reading_evidence', {}).get('page_box_ids', []))
        extra = evidence['uncovered_ink']
        if not extra or extra['outside_pixels'] < 12 or extra['outside_fraction'] < .25:
            return False, 'no_additional_ink_for_longer_read', evidence
        return True, 'longer_read_supported_by_uncovered_ink', evidence
    if confidence < max(.70, before_conf-.08):
        return False, 'replacement_confidence_too_low', evidence
    return True, 'invalid_page_read_replaced', evidence

