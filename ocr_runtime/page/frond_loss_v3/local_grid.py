import cv2

import numpy as np

def group_numbers(values, tolerance):
    groups = []
    for value in sorted(values):
        if not groups or value-groups[-1][-1] > tolerance:
            groups.append([])
        groups[-1].append(float(value))
    return [float(np.median(g)) for g in groups]


def line_masks(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    h, w = bw.shape
    hx, vy = max(24, round(w*.12)), max(24, round(h*.08))
    horizontal = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hx, 1)))
    vertical = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vy)))
    return bw, horizontal, vertical


def segments(mask, axis):
    h, w = mask.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return [[int(x), int(y), int(x+a), int(y+b)] for x,y,a,b,_ in stats[1:]
            if (axis == 'h' and a >= .20*w and b <= max(12, .015*h)) or
               (axis == 'v' and b >= .08*h and a <= max(12, .015*w))]


def horizontal_support(mask, left, right, top=0, bottom=None):
    h, w = mask.shape
    left, right = max(0, round(left)+3), min(w, round(right)-3)
    bottom = h if bottom is None else min(h, round(bottom))
    if right <= left:
        return []
    return np.count_nonzero(mask[max(0, round(top)):bottom, left:right], axis=1)/(right-left)


def vertical_support(mask, x, top, bottom):
    h, w = mask.shape
    x, top, bottom = round(x), max(0, round(top)), min(h, round(bottom))
    if bottom <= top or x < 3 or x >= w-3:
        return 0.
    return float(np.any(mask[top:bottom, x-2:x+3] > 0, axis=1).mean())


def candidate_rows(horizontal, hlines, width, height):
    tol = .023*width
    candidates = []
    for a, _, b, _ in hlines:
        if not .25*width <= b-a <= .76*width:
            continue
        group = [s for s in hlines if abs(s[0]-a) <= tol and abs(s[2]-b) <= tol]
        ys = group_numbers([(s[1]+s[3])/2 for s in group], 5)
        gaps = [v-u for u,v in zip(ys, ys[1:]) if .009*height <= v-u <= .045*height]
        if len(gaps) < 6:
            continue
        step = float(np.median(gaps))
        sequences, current = [], []
        for y in ys:
            if current and not .55*step <= y-current[-1] <= 2.35*step:
                sequences.append(current)
                current = []
            current.append(y)
        sequences.append(current)
        for seq in sequences:
            if len(seq) < 8 or sum(.75*step <= v-u <= 1.28*step for u,v in zip(seq,seq[1:])) < .72*(len(seq)-1):
                continue
            left = float(np.median([s[0] for s in group]))
            right = float(np.median([s[2] for s in group]))
            support = horizontal_support(horizontal, left, right, max(0, seq[0]-2.3*step), seq[0]+3)
            if len(support) == 0:
                continue
            origin = max(0, round(seq[0]-2.3*step))
            earlier = group_numbers([origin+int(i) for i in np.flatnonzero(support >= .72)], 5)
            if seq[1]-seq[0] >= 1.30*step:
                top, head_bottom, body = seq[0], seq[1], seq[1:]
            else:
                tops = [v for v in earlier if 1.20*step <= seq[0]-v <= 2.15*step]
                if not tops:
                    continue
                top, head_bottom, body = max(tops), seq[0], seq
            candidates.append(dict(left=left, right=right, top=top, header_bottom=head_bottom,
                                   body=body, step=step, line_count=len(seq)))
    unique = {}
    for c in candidates:
        key = tuple(round(c[k]/max(1, .015*width)) for k in ('left','right')) + (round(c['top']/max(1,c['step'])),)
        if key not in unique or c['line_count'] > unique[key]['line_count']:
            unique[key] = c
    return sorted(unique.values(), key=lambda c: (c['line_count'], c['right']-c['left']), reverse=True)


def framed_side(bw, vertical, xs, candidate, width):
    left, right, top, bottom, step = (candidate[k] for k in ('left','right','top','bottom','step'))
    near = [x for x in xs if right-.012*width <= x <= right+.065*width and
            vertical_support(vertical, x, top+step, bottom-step) >= .62]
    far = [x for x in xs if x >= right+.15*width and
           vertical_support(vertical, x, top+step, bottom-step) >= .62]
    for a in sorted(near, key=lambda x: abs(x-right)):
        for b in sorted(far, key=lambda x: abs(x-a)):
            if b-a < .15*width:
                continue
            end = min(bw.shape[0], round(bottom+20*step))
            expanded = cv2.dilate(bw, np.ones((7, 1), np.uint8))
            support = horizontal_support(expanded, a, b, top-1.5*step, end)
            if len(support) == 0:
                continue
            lines = group_numbers([max(0, round(top-1.5*step))+int(i) for i in np.flatnonzero(support >= .65)], 5)
            if len(lines) <= 4 and any(abs(y-top) <= 1.5*step for y in lines) and any(y >= bottom-step for y in lines):
                return dict(left=a, right=b, horizontal_lines=lines)
    return None


def extend_rows(horizontal, candidate):
    left, right, top, hb, step = (candidate[k] for k in ('left','right','top','header_bottom','step'))
    expanded = cv2.dilate(horizontal, np.ones((7, 1), np.uint8))
    support = horizontal_support(expanded, left, right, hb+step*.5)
    origin = max(0, round(hb+step*.5))
    peaks = group_numbers([origin+int(i) for i in np.flatnonzero(support >= .70)], 7)
    rows = [hb]
    while True:
        options = [y for y in peaks if .70*step <= y-rows[-1] <= 1.30*step]
        if not options:
            break
        rows.append(min(options, key=lambda y: abs(y-rows[-1]-step)))
    return rows


def header_boxes(boxes, left, right, top, bottom):
    return [i for i,b in enumerate(boxes or []) if b.get('conf', 0) >= .55 and str(b.get('text') or '').strip() and
            left <= (b['bbox'][0]+b['bbox'][2])/2 < right and top <= (b['bbox'][1]+b['bbox'][3])/2 < bottom]


def printed_index(boxes, columns, panels):
    if boxes is None or columns[1]-columns[0] > .70*float(np.median(np.diff(columns)[1:])):
        return None
    evidence = []
    for panel in panels:
        offsets = {}
        for row, (a,b) in enumerate(panel['rows']):
            ids = header_boxes(boxes, columns[0], columns[1], a, b)
            numeric = [i for i in ids if boxes[i]['conf'] >= .75 and str(boxes[i]['text']).strip().isdigit()]
            if len(numeric) == 1:
                i = numeric[0]
                offset = int(str(boxes[i]['text']).strip())-row
                offsets.setdefault(offset, []).append(dict(row=row, box_id=i))
        best = max(offsets.items(), key=lambda p: len(p[1]), default=None)
        if not best or len(best[1]) < max(6, .65*len(panel['rows'])):
            return None
        evidence.append(dict(offset=best[0], rows=best[1]))
    return evidence


def same_grid(columns, rows, existing, tolerance):
    if not existing:
        return False
    def coherent(bounds):
        ordered = sorted(bounds)
        return bool(ordered) and all(b > a for a,b in ordered) and all(
            c >= b-tolerance for (_,b),(c,_) in zip(ordered,ordered[1:]))

    def fraction(points, bounds):
        remaining = sorted(bounds)
        count = 0
        for a,b in zip(points,points[1:]):
            match = next((i for i,(c,d) in enumerate(remaining)
                          if abs(a-c) <= tolerance and abs(b-d) <= tolerance),None)
            if match is not None:
                count += 1
                remaining.pop(match)
        return count/max(1,len(points)-1)

    comparable = [t for t in existing if coherent(t['columns']) and coherent(t['rows']) and
                  fraction(columns,t['columns']) >= .85]
    return bool(comparable) and fraction(rows,[r for t in comparable for r in t['rows']]) >= .85


def merged_heading(boxes, anchors, columns, values, next_bounds, bw, step):
    missing = []
    for j,v in enumerate(values):
        if v >= .65:
            break
        missing.append(j+1)
    if len(missing) < 2 or not anchors or next_bounds is None:
        return None
    a,b = next_bounds
    restored = [j for j in missing if vertical_support(bw, columns[j], a+.15*(b-a), b-.15*(b-a)) >= .65]
    if len(restored) != len(missing):
        return None
    crossing = [i for i in anchors if boxes[i]['bbox'][0] <= columns[1] and any(
        boxes[i]['bbox'][0] < columns[j]-.1*step and boxes[i]['bbox'][2] > columns[j]+.1*step for j in missing)]
    if not crossing:
        return None
    return dict(missing_prefix=missing, restored_in_next_row=restored, crossing_box_ids=crossing)


def inspect_candidate(candidate, bw, horizontal, vertical, xs, boxes, existing):
    h, w = bw.shape
    left, right, top, hb, step = (candidate[k] for k in ('left','right','top','header_bottom','step'))
    near_left = [x for x in xs if abs(x-left) <= .015*w]
    near_right = [x for x in xs if right-.022*w <= x <= right+.008*w]
    if not near_left or not near_right:
        return None
    left, right = min(near_left, key=lambda x: abs(x-left)), min(near_right)
    bottom = candidate['body'][-1]
    if right-left < 7*step or bottom-hb < 7*step:
        return None
    cols = [left, *[x for x in xs if left+.55*step < x < right-.55*step and
                       vertical_support(vertical, x, hb+step, bottom-step) >= .68], right]
    cols = sorted(cols)
    if not 7 <= len(cols)-1 <= 13:
        return None
    parents = [0, *[i for i,x in enumerate(cols[1:-1],1) if vertical_support(bw, x, top+.12*(hb-top), hb-.12*(hb-top)) >= .70], len(cols)-1]
    if len(parents) < 5 or not any(b-a >= 2 for a,b in zip(parents,parents[1:])):
        return None
    header = []
    for a,b in zip(parents, parents[1:]):
        anchors = header_boxes(boxes, cols[a], cols[b], top, hb)
        header.append(dict(first_col=a, end_col=b, bbox=[cols[a],top,cols[b],hb], box_ids=anchors))
    if boxes is not None and sum(bool(v['box_ids']) for v in header) < 3:
        return None
    ys = [hb]
    for y in candidate['body'][1:]:
        if y-ys[-1] > 1.60*step:
            return None
        if y-ys[-1] >= .65*step:
            ys.append(y)
    if len(ys) < 8:
        return None
    section_rows, support, kept_intervals, footer = [], [], [], None
    for row_index,(a,b) in enumerate(zip(ys,ys[1:])):
        values = [vertical_support(bw,x,a+.15*(b-a),b-.15*(b-a)) for x in cols[1:-1]]
        active = [v >= .65 for v in values]
        missing_start = 0
        for v in active:
            if v:
                break
            missing_start += 1
        anchors = header_boxes(boxes, left, cols[min(4,len(cols)-1)], a, b)
        fraction = sum(active)/len(active)
        next_bounds = ys[row_index+1:row_index+3] if row_index+2 < len(ys) else None
        heading = merged_heading(boxes, anchors, cols, values, next_bounds, bw, step) if boxes is not None else None
        is_section = (fraction <= .60 and missing_start >= 2 and (boxes is None or bool(anchors))) or bool(heading)
        if is_section:
            section_rows.append(dict(bounds=[a,b], box_ids=anchors, vertical_support=[round(v,3) for v in values],
                                     merged_heading=heading))
        elif fraction < .85:
            wide = [i for i in anchors if boxes[i]['bbox'][2]-boxes[i]['bbox'][0] >=
                    1.6*float(np.median(np.diff(cols)))] if boxes is not None else []
            if sum(v >= .80 for v in support) < 8 or (boxes is not None and not wide):
                return None
            footer = dict(bounds=[a,b], box_ids=wide, vertical_support=[round(v,3) for v in values])
            break
        kept_intervals.append([a,b])
        support.append(fraction)
    if sum(v >= .80 for v in support) < .65*len(support):
        return None
    sections = {v['bounds'][0]: v for v in section_rows}
    panels, current, section = [], [], None
    for a,b in kept_intervals:
        if a in sections:
            if current:
                panels.append(dict(section=section, rows=current))
            current, section = [], sections[a]
        else:
            current.append([a,b])
    if current:
        panels.append(dict(section=section, rows=current))
    if not 1 <= len(panels) <= 3 or any(len(p['rows']) < 3 for p in panels):
        return None
    if same_grid(cols, [top,*ys], existing, max(3, .15*step)):
        return None
    bottom = kept_intervals[-1][1]
    return dict(columns=cols, header_bounds=[top,hb], header_groups=header, panels=panels,
                printed_index=printed_index(boxes, cols, panels),
                page_bbox=[left,top,right,bottom], step=step, side_frame=candidate.get('side_frame'), footer=footer,
                source='local_printed_rulings')


def propose(image, boxes=None, existing=None):
    h, w = image.shape[:2]
    bw, horizontal, vertical = line_masks(image)
    hlines, vlines = segments(horizontal, 'h'), segments(vertical, 'v')
    xs = group_numbers([(a+c)/2 for a,_,c,_ in vlines], max(3, .004*w))
    for candidate in candidate_rows(horizontal, hlines, w, h):
        candidate['body'] = extend_rows(horizontal, candidate)
        if len(candidate['body']) < 8:
            continue
        candidate['bottom'] = candidate['body'][-1]
        side = framed_side(bw, vertical, xs, candidate, w)
        if side is None:
            continue
        candidate['side_frame'] = side
        plan = inspect_candidate(candidate, bw, horizontal, vertical, xs, boxes, existing)
        if plan:
            return plan
    return None

