import re

from .w10_header_geometry import OTHER_LABEL, center, labels_in

PATTERNS = {'SITE': r'[A-Za-z0-9/ ]+', 'TRANSECT': r'[A-Za-z0-9Øø, /-]+', 'OBS_CODE': r'[\dØø ]+',
            **{field: r'[\dØø/., -]+' for field in ('DATE', 'DATE_COLLECTED', 'DATE_SORTED')}}


def stock_value(field, raw):
    raw = str(raw or '').strip(' \t:;,_=|')
    return raw if raw and re.fullmatch(PATTERNS.get(field, r'(?!)'), raw) else None


def associated_stock(index, boxes, field, survey):
    box = boxes[index]
    text = str(box.get('text') or '')
    matches = labels_in(text, survey)
    result = []
    for k, (matched, _, end) in enumerate(matches):
        if matched != field:
            continue
        stop = matches[k + 1][1] if k + 1 < len(matches) else len(text)
        other = OTHER_LABEL.search(text, end, stop)
        if other:
            stop = other.start()
        raw = text[end:stop].strip(' \t:;,_=|')
        if raw:
            value = stock_value(field, raw)
            if value:
                result.append({'value': value, 'raw': raw, 'reason': 'raw_stock_text', 'value_bbox': box['bbox']})
            continue
        x1, y1, x2, y2 = map(float, box['bbox'])
        height = y2 - y1
        candidates = []
        for j, neighbor in enumerate(boxes):
            if j == index or float(neighbor.get('conf') or 0) < .5 or len(neighbor.get('bbox', [])) != 4:
                continue
            ax, ay, bx, by = map(float, neighbor['bbox'])
            if abs((ay + by - y1 - y2) / 2) > .6 * max(height, by - ay):
                continue
            gap = ax - x2
            if not (-.5 * height <= gap <= max(180, 6 * height) and (ax + bx) / 2 > (x1 + x2) / 2):
                continue
            raw = str(neighbor.get('text') or '')
            if labels_in(raw, survey) or OTHER_LABEL.search(raw):
                continue
            if any(k not in (index, j) and len(b.get('bbox', [])) == 4
                   and (labels_in(b.get('text', ''), survey) or OTHER_LABEL.search(str(b.get('text', ''))))
                   and (x1 + x2) / 2 < center(b['bbox'])[0] < (ax + bx) / 2
                   and abs(center(b['bbox'])[1] - (y1 + y2) / 2) <= height for k, b in enumerate(boxes)):
                continue
            value = stock_value(field, raw)
            if value:
                candidates.append((max(0, gap), j, value))
        candidates.sort()
        if candidates and (len(candidates) == 1 or candidates[0][0] != candidates[1][0]):
            _, j, value = candidates[0]
            result.append({'value': value, 'raw': boxes[j]['text'], 'reason': 'raw_stock_text',
                           'value_bbox': boxes[j]['bbox']})
    return result

