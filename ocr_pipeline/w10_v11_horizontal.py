import re

import cv2

import numpy as np

from .w10_v3_page import center

def divider_track(image, panel, left, right):
    x1, y1, x2, y2 = map(int, (left, panel['body_top']+panel['row_height'], right, panel['bbox'][3]))
    if x2-x1 < 50 or y2-y1 < 200:
        return []
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    evidence = []
    for threshold in (220, 235, 245):
        mask = (gray < threshold).astype(np.uint8)
        horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, max(35, round(.18*mask.shape[1]))), np.uint8))
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(cv2.dilate(horizontal, np.ones((3, 3), np.uint8))))
        mask = cv2.dilate(mask, np.ones((1, 5), np.uint8))
        bands = np.array_split(mask, max(8, round(mask.shape[0]/50)), axis=0)
        scores = np.array([b.mean(axis=0) for b in bands])
        xs = np.arange(0, scores.shape[1], 4)
        scores = scores[:, xs]
        value = scores[0].copy()
        links = []
        for band in scores[1:]:
            nxt, prev = np.empty_like(value), np.empty(len(value), dtype=int)
            for i in range(len(value)):
                lo, hi = max(0, i-8), min(len(value), i+9)
                candidate = value[lo:hi] - .002*np.abs(np.arange(lo, hi)-i)
                best = lo+int(np.argmax(candidate))
                nxt[i], prev[i] = candidate[best-lo]+band[i], best
            value, links = nxt, links+[prev]
        pos = int(np.argmax(value))
        path = [pos]
        for prev in reversed(links):
            pos = int(prev[pos])
            path.append(pos)
        path.reverse()
        support = [float(scores[i, p]) for i, p in enumerate(path)]
        offset = max(5, round(.8*panel['row_height']/4))
        controls = [float(scores[i, p+d]) for i, p in enumerate(path) for d in (-offset, offset)
                    if 0 <= p+d < scores.shape[1]]
        evidence.append({'threshold': threshold, 'path': [[x1+int(xs[p]), y1+round((i+.5)*(y2-y1)/len(bands))]
                        for i, p in enumerate(path)], 'support': support, 'mean_support': round(float(np.mean(support)), 4),
                        'control_support': round(float(np.mean(controls)), 4) if controls else None})
    return evidence


def horizontal_evidence(image, staged, codes):
    result = []
    for panel in staged['panels']:
        if panel['row_count'] < 6:
            continue
        rh, top, bounds = panel['row_height'], panel['body_top'], panel['bbox']
        boxes = staged['page']['boxes']
        sites = [b for b in boxes if str(b.get('text') or '').strip().upper() in codes and
                 bounds[0] <= center(b['bbox'])[0] <= bounds[2] and abs(center(b['bbox'])[1]-top) <= .75*rh]
        pairs = [(a, b) for a in sites for b in sites if a['text'].upper() != b['text'].upper() and
                 center(b['bbox'])[0]-center(a['bbox'])[0] >= .2*(bounds[2]-bounds[0]) and
                 abs(center(a['bbox'])[1]-center(b['bbox'])[1]) <= .5*rh]
        if len(pairs) != 1:
            continue
        left, right = pairs[0]
        lo, hi = center(left['bbox'])[0]+.4*rh, center(right['bbox'])[0]-.4*rh
        tracks = divider_track(image, panel, lo, hi)
        nearby = [b for b in boxes if re.fullmatch(r'\d', str(b.get('text') or '').strip()) and
                  top-3.5*rh <= center(b['bbox'])[1] <= top+.5*rh]
        result.append({'panel': panel['id'], 'sites': [left, right], 'tracks': tracks, 'digits': nearby})
    return result


def transect_pair(boxes, panel):
    top, rh = panel['body_top'], panel['row_height']
    pairs = []
    for label in boxes:
        if str(label.get('text') or '').strip().upper() != 'TRANSECT':
            continue
        a = label['bbox']
        if not top-4*rh <= center(a)[1] <= top-.8*rh:
            continue
        digits = [b for b in boxes if re.fullmatch(r'\d', str(b.get('text') or '').strip())
                  and b.get('conf', 0) >= .85 and a[2] < b['bbox'][0] < a[2]+10*rh
                  and abs(center(b['bbox'])[1]-center(a)[1]) <= .6*rh]
        if len(digits) == 2 and digits[0]['text'] != digits[1]['text']:
            pairs.append({'label': label, 'digits': digits})
    return pairs[0] if len(pairs) == 1 else None


def scope_ambiguities(image, staged, codes):
    candidates = horizontal_evidence(image, staged, codes)
    panels = {p['id']: p for p in staged['panels']}
    results = []
    for candidate in candidates:
        panel = panels[candidate['panel']]
        pair = transect_pair(staged['page']['boxes'], panel)
        tracks = candidate['tracks']
        if (not pair or any(b.get('conf', 0) < .8 for b in candidate['sites']) or len(tracks) != 3 or
                any(t['control_support'] is None or t['mean_support'] < .60 or
                    t['mean_support']-t['control_support'] < .15 or
                    sum(s >= .5 for s in t['support']) < .75*len(t['support']) for t in tracks)):
            continue
        rh = panel['row_height']
        if any(abs(a[0]-b[0]) > .35*rh for first, second in zip(tracks, tracks[1:])
               for a, b in zip(first['path'], second['path'], strict=True)):
            continue
        units = []
        for unit in staged['units']:
            bbox, point = unit.get('bbox'), unit.get('point')
            if not bbox or not point or unit['table'] != panel['table'] or unit['panel'] != panel['panel']:
                continue
            path = tracks[1]['path']
            x = min(path, key=lambda p: abs(p[1]-point[1]))[0]
            if bbox[0] < x-.5*rh and bbox[2] > x+.5*rh:
                units.append([unit['table'], unit['panel'], str(unit['row'])])
        if units:
            results.append({'fields': ['SITE', 'TRANSECT'], 'units': sorted(units, key=str),
                            'panel': panel['id'], 'sites': candidate['sites'], 'transects': pair, 'tracks': tracks,
                            'reason': 'two_source_labels_with_divider_and_unsplit_record'})
    return results

