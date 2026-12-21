import re

import cv2

import numpy as np

from .w10_v11_merge import ink_masks, tight_mask, rotated_mask

from .w10_v3_records import union

def glyph(image, bbox, threshold):
    views = ink_masks(image, bbox, padding=0, short_rules=True)
    view = next((v for v in views if v['threshold'] == threshold), None)
    if not view:
        return None
    h, w = view['height'], view['width']
    boxes = [b for b in view['boxes'] if b[3]-b[1] >= .30*h and b[2]-b[0] >= .10*h
             and b[3]-b[1] < .96*h]
    if len(boxes) != 1:
        return None
    x1, y1, x2, y2 = boxes[0]
    if x1 < .03*w or x2 > .93*w:
        return None
    return tight_mask(view['mask'][y1:y2, x1:x2])


def shape_distance(template, sample):
    if template is None or sample is None:
        return None
    best = None
    for angle in (-15, 0, 15):
        for scale in (.85, 1., 1.15):
            candidate = rotated_mask(template, angle, scale)
            if candidate is None:
                continue
            a = cv2.resize(candidate, (sample.shape[1], sample.shape[0]), interpolation=cv2.INTER_NEAREST)
            a, b = a > 0, sample > 0
            if not a.any() or not b.any():
                continue
            da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3)
            db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)
            dist = (float(db[a].mean()) + float(da[b].mean())) / (2*max(8, min(a.shape)))
            if best is None or dist < best:
                best = dist
    return round(best, 5) if best is not None else None


def local_label_matches(image, boxes, headers, blocks):
    if len(headers) != 2 or len(blocks) != 2 or any(not str(h['value']).isdigit() or
            len(str(h['value'])) != 1 for h in headers):
        return []
    groups = {}
    for box in boxes:
        match = re.search(r'\b(?:T|TR)\s*#\s*(\d*)\s*$', str(box.get('text') or ''), re.I)
        if match:
            prefix = re.sub(r'\s+', '', box['text'][:match.start()] + 'T#').casefold()
            groups.setdefault(prefix, []).append((box, match.group(1)))
    results = []
    for group in groups.values():
        if len(group) != 2 or not any(not suffix for _, suffix in group):
            continue
        group.sort(key=lambda item: item[0]['bbox'][1])
        anchor = min(b['bbox'][2] for b, suffix in group if not suffix)
        h = min(b['bbox'][3]-b['bbox'][1] for b, _ in group)
        if h < 12 or abs(group[0][0]['bbox'][0]-group[1][0]['bbox'][0]) > .4*h:
            continue
        if group[1][0]['bbox'][1]-group[0][0]['bbox'][3] > 1.5*h:
            continue
        if group[0][0]['bbox'][1] <= max(b['scope_bbox'][3] for b in blocks):
            continue
        for box, suffix in group:
            x1, y1, x2, y2 = box['bbox']
            neighbors = [b['bbox'][0] for b in boxes if b is not box and b['bbox'][0] > max(anchor, x2)
                         and abs((b['bbox'][1]+b['bbox'][3]-y1-y2)/2) < .6*h]
            right = min([anchor+1.7*h, *neighbors])
            bounds = list(map(int, (anchor+1, y1+1, right, y2-1)))
            views = []
            for threshold in (180, 190, 200, 210, 220):
                sample = glyph(image, bounds, threshold)
                distances = [shape_distance(glyph(image, h['bbox'], threshold), sample) for h in headers]
                views.append({'threshold': threshold, 'distances': distances})
            results.append({'group': tuple(b['bbox'][1] for b, _ in group), 'ocr': box.get('text'),
                            'suffix': suffix, 'bbox': bounds, 'label_bbox': box['bbox'], 'views': views})
    return results


def local_entries(image, staged, scope):
    if scope['field'] != 'TRANSECT' or scope['reason'] != 'matched_source_blocks':
        return [], []
    headers, blocks = scope['headers'], scope['blocks']
    matches = local_label_matches(image, staged['page']['boxes'], headers, blocks)
    if len(matches) != 2 or matches[0]['group'] != matches[1]['group']:
        return [], matches
    choices = []
    for match in matches:
        votes = []
        for view in match['views']:
            d = view['distances']
            if any(v is None for v in d):
                continue
            best = min(range(len(d)), key=d.__getitem__)
            other = d[1-best]
            if d[best] <= .09 and other-d[best] >= .04 and other >= 1.5*d[best]:
                votes.append(best)
        if (len(votes) < 3 or len(set(votes)) != 1 or
                match['suffix'] and match['suffix'] != str(headers[votes[0]]['value'])):
            return [], matches
        choices.append(votes[0])
    if len(set(choices)) != 2:
        return [], matches
    entries = []
    for match, choice in zip(matches, choices, strict=True):
        box = match['label_bbox']
        y = (box[1]+box[3])/2
        possible = [u for u in staged['units'] if u.get('bbox') and
                    u['table'] == blocks[0]['table'] and u['panel'] == blocks[0]['panel'] and
                    u['bbox'][1] <= y < u['bbox'][3]]
        keys = {(u['table'], u['panel'], u['row']) for u in possible}
        if len(keys) != 1:
            return [], matches
        bounds = union([u['bbox'] for u in possible])
        if bounds[2] <= box[2] or bounds[1] <= max(b['scope_bbox'][3] for b in blocks):
            return [], matches
        header = headers[choice]
        entries.append({'field': 'TRANSECT', 'value': header['value'], 'raw': match['ocr'],
            'kind': 'row_marker', 'label_bbox': box, 'evidence_bbox': header['bbox'],
            'scope_bbox': bounds, 'reason': 'source_matched_local_label',
            'local_match': {'match': match, 'header': header, 'row_keys': sorted(keys, key=str)}})
    return entries, matches

