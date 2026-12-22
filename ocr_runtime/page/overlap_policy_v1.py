import cv2

import numpy as np

from .geometry import area, intersection

def matched_cells(a, b):
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not len(x) or not len(y):
        return 0, 0
    matches_a, matches_b = set(), set()
    ya = np.prod(np.maximum(0, y[:, 2:]-y[:, :2]), axis=1)
    for start in range(0, len(x), 64):
        chunk = x[start:start+64]
        lo = np.maximum(chunk[:, None, :2], y[None, :, :2])
        hi = np.minimum(chunk[:, None, 2:], y[None, :, 2:])
        shared = np.prod(np.maximum(0, hi-lo), axis=2)
        xa = np.prod(np.maximum(0, chunk[:, 2:]-chunk[:, :2]), axis=1)
        score = shared / np.maximum(1, xa[:, None]+ya[None, :]-shared)
        ia, ib = np.nonzero(score >= .75)
        matches_a.update(start+int(i) for i in ia)
        matches_b.update(map(int, ib))
    return len(matches_a), len(matches_b)


def contains_point(bounds, box, padding=0):
    x, y = (box[0]+box[2])/2, (box[1]+box[3])/2
    return bounds[0]-padding <= x <= bounds[2]+padding and bounds[1]-padding <= y <= bounds[3]+padding


def exclusive_ink(a, b):
    ink = cv2.imread(str(a['path'] / 'ink.png'), cv2.IMREAD_GRAYSCALE)
    x, y = a['offset']
    bounds = a['extent']
    left, top = max(0, round(bounds[0]-x)), max(0, round(bounds[1]-y))
    right, bottom = min(ink.shape[1], round(bounds[2]-x)), min(ink.shape[0], round(bounds[3]-y))
    mask = np.zeros(ink.shape, np.uint8)
    mask[top:bottom, left:right] = 1
    margin = max(3, round(.20*min(a['height'], b['height'])))
    bx1, by1, bx2, by2 = b['extent']
    bx1, bx2 = max(0, round(bx1-x)-margin), min(ink.shape[1], round(bx2-x)+margin)
    by1, by2 = max(0, round(by1-y)-margin), min(ink.shape[0], round(by2-y)+margin)
    if bx2 > bx1 and by2 > by1:
        mask[by1:by2, bx1:bx2] = 0
    selected = ((ink > 0) & (mask > 0)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(selected)
    components = [int(s[cv2.CC_STAT_AREA]) for s in stats[1:] if s[cv2.CC_STAT_AREA] >= 5]
    return {'pixels': sum(components), 'components': len(components), 'examined_pixels': int(mask.sum())}


def compare(a, b, page_boxes):
    shared_extent = area(intersection(a['extent'], b['extent']))
    if not shared_extent:
        return None
    ca = shared_extent/max(1, area(a['extent']))
    cb = shared_extent/max(1, area(b['extent']))
    if min(ca, cb) > .999 or max(ca, cb) >= .97:
        match_a, match_b = matched_cells(a['cells'], b['cells'])
    else:
        match_a, match_b = 0, 0
    shared = a['ids'] & b['ids']
    only_a, only_b = a['ids']-b['ids'], b['ids']-a['ids']
    ink_a, ink_b = exclusive_ink(a, b), exclusive_ink(b, a)
    unique_a_inside_b = sum(contains_point(b['extent'], page_boxes[i]) for i in only_a)
    unique_b_inside_a = sum(contains_point(a['extent'], page_boxes[i]) for i in only_b)
    result = {'tables': [a['name'], b['name']], 'extent': [a['extent'], b['extent']],
              'bbox': [a['bbox'], b['bbox']], 'grid_coverage': [round(ca, 4), round(cb, 4)],
              'matched_cells': [match_a, match_b], 'total_cells': [len(a['cells']), len(b['cells'])],
              'box_counts': [len(a['ids']), len(b['ids'])], 'shared_boxes': len(shared),
              'unique_boxes': [len(only_a), len(only_b)], 'unique_inside_other_grid': [unique_a_inside_b, unique_b_inside_a],
              'exclusive_ink': [ink_a, ink_b], 'drop': None, 'keep': None, 'reason': 'insufficient_shared_evidence'}
    if len(shared) < 4:
        return result
    choices = []
    for small, large, cover, matched, unique, other_unique_inside in (
        (a, b, ca, match_a, only_a, unique_b_inside_a), (b, a, cb, match_b, only_b, unique_a_inside_b)):
        if cover < .97 or matched < .94*len(small['cells']) or unique:
            continue
        if other_unique_inside:
            continue
        other_unique = large['ids']-small['ids']
        if other_unique:
            choices.append((0, small, large, 'contained_grid_with_distinct_outer_evidence'))
        elif min(ca, cb) >= .97:
            grid_area = area(large['extent'])
            excess = area(large['bbox'])/max(1, grid_area)
            small_excess = area(small['bbox'])/max(1, area(small['extent']))
            if excess >= small_excess:
                choices.append((1, large, small, 'same_grid_and_boxes_keep_tighter_layout'))
    if choices:
        _, drop, keep, reason = sorted(choices, key=lambda x: (x[0], x[1]['name']))[0]
        result.update(drop=drop['name'], keep=keep['name'], reason=reason)
    return result

