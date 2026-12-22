import re

import cv2

import numpy as np

from .w10_v3_page import DATES, center, parse_value

from .w10_v3_records import union

from .w10_v3_target import same_box

from .w10_v5_target import value_key

def one_edit(a, b):
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    if abs(len(a) - len(b)) != 1:
        return False
    longer, shorter = (a, b) if len(a) > len(b) else (b, a)
    return any(longer[:i] + longer[i+1:] == shorter for i in range(len(longer)))


def sibling_codes(survey, vocab):
    if vocab.get(survey) or '_' not in survey:
        return set(vocab.get(survey, ())), {}
    family = survey.rsplit('_', 1)[0]
    sources = {name: set(codes) for name, codes in vocab.items()
               if name.rsplit('_', 1)[0] == family and codes}
    support = {}
    for name, codes in sources.items():
        for code in codes:
            support.setdefault(code, []).append(name)
    return {code for code, names in support.items() if len(names) >= 2}, support


def ink_masks(image, bbox, padding=3, short_rules=False):
    if len(bbox or []) != 4:
        return []
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1-padding), max(0, y1-padding)
    x2, y2 = min(image.shape[1], x2+padding), min(image.shape[0], y2+padding)
    if x2 <= x1 or y2 <= y1:
        return []
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    result = []
    for threshold in (150, 180, 190, 200, 210, 220):
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        horizontal = cv2.getStructuringElement(cv2.MORPH_RECT,
            (max(18, round(min(.80*w, 1.65*h) if short_rules else 1.65*h)), 1))
        vertical = cv2.getStructuringElement(cv2.MORPH_RECT,
            (1, max(18, round(.85*h if short_rules else 1.65*h))))
        rules = cv2.bitwise_or(cv2.morphologyEx(mask, cv2.MORPH_OPEN, horizontal),
                               cv2.morphologyEx(mask, cv2.MORPH_OPEN, vertical))
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(cv2.dilate(rules, np.ones((2, 2), np.uint8))))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        clean = np.zeros_like(mask)
        for i in range(1, count):
            x, y, cw, ch, area = stats[i]
            if area >= max(3, round(h*.10)) and ch >= max(2, round(h*.08)):
                clean[labels == i] = 255
        xs = np.flatnonzero(np.any(clean, axis=0))
        groups = []
        gap = max(1, round(h*.025))
        for x in xs:
            if not groups or x - groups[-1][-1] > gap + 1:
                groups.append([])
            groups[-1].append(int(x))
        boxes = []
        for group in groups:
            left, right = group[0], group[-1]+1
            ys = np.flatnonzero(np.any(clean[:, left:right], axis=1))
            if len(ys):
                boxes.append([left, int(ys[0]), right, int(ys[-1]+1)])
        result.append({'threshold': threshold, 'mask': clean, 'boxes': boxes,
                       'origin': [x1, y1], 'width': w, 'height': h})
    return result


def digit_evidence(image, entry):
    value = str(entry.get('value') or '')
    if not value.isdigit() or len(value) > 5:
        return {'count': None, 'views': []}
    views = []
    combined = same_box(entry.get('label_bbox'), entry.get('evidence_bbox'))
    for item in ink_masks(image, entry.get('evidence_bbox'), short_rules=not combined):
        h, w, boxes = item['height'], item['width'], item['boxes']
        if combined:
            printed = [i for i, (x1, y1, x2, y2) in enumerate(boxes)
                       if x2-x1 >= .95*h and y2-y1 <= .65*h and x2 < .88*w]
            if not printed:
                continue
            end = printed[-1]
            if boxes[end][2] < .40*w:
                continue
            boxes = boxes[end+1:]
        boxes = [b for b in boxes if b[3]-b[1] >= .26*h and b[2]-b[0] <= 1.15*h]
        if not boxes or any(b[3]-b[1] > .90*h for b in boxes):
            continue
        width = max(b[2] for b in boxes)-min(b[0] for b in boxes)
        height = max(b[3] for b in boxes)-min(b[1] for b in boxes)
        views.append({'threshold': item['threshold'], 'count': len(boxes), 'boxes': boxes,
                      'width_height': round(width/max(1, height), 3)})
    stable = []
    for left, right in zip(views, views[1:]):
        if left['count'] != right['count'] or right['threshold']-left['threshold'] > 20:
            continue
        if all(abs((a[0]+a[2])-(b[0]+b[2])) <= .24*h
               for a, b in zip(left['boxes'], right['boxes'], strict=True)):
            stable.append(left['count'])
    return {'count': max(stable, default=None), 'views': views}


def bar_evidence(image, entry):
    combined = same_box(entry.get('label_bbox'), entry.get('evidence_bbox'))
    support = []
    for item in ink_masks(image, entry.get('evidence_bbox')):
        boxes = item['boxes']
        if combined:
            if len(boxes) < 3:
                continue
            first, second = boxes[:2]
            if (first[0] > .2*item['width'] or second[3]-second[1] < 1.2*(first[3]-first[1])
                    or second[2]-second[0] < .3*(second[3]-second[1])):
                continue
            box = second
        elif boxes:
            box = boxes[0]
        else:
            continue
        x1, y1, x2, y2 = box
        glyph = item['mask'][y1:y2, x1:x2] > 0
        h, w = glyph.shape
        if h < 10 or w < .45*h or w > 1.6*h:
            continue
        middle = glyph[round(.40*h):round(.72*h), round(.48*w):round(.95*w)]
        runs = []
        for row in middle:
            xs = np.flatnonzero(row)
            current = longest = 0
            previous = -2
            for x in xs:
                current = current+1 if x == previous+1 else 1
                longest = max(longest, current)
                previous = x
            runs.append(longest)
        bar = max(runs, default=0) / w
        support.append({'threshold': item['threshold'], 'bar_fraction': round(bar, 4), 'box': box})
    return {'supported': sum(s['bar_fraction'] >= .24 for s in support) >= 3, 'views': support}


def site_correction(image, entry, survey, vocab):
    raw = str(entry.get('value') or '').upper()
    if not re.fullmatch(r'[A-Z]{3,8}', raw):
        return None
    codes, provenance = sibling_codes(survey, vocab)
    if raw in codes:
        return None
    candidates = sorted(code for code in codes if one_edit(raw, code))
    if len(candidates) != 1:
        return None
    candidate = candidates[0]
    differences = [(a, b) for a, b in zip(raw, candidate)] if len(raw) == len(candidate) else []
    if not differences or [(a, b) for a, b in differences if a != b] != [('C', 'G')] or raw[0] != 'C':
        return None
    shape = bar_evidence(image, entry)
    return {'value': candidate if shape['supported'] else None, 'shape': shape,
            'candidate': candidate, 'code_sources': provenance.get(candidate, [survey]),
            'reason': 'source_bar_and_unique_historical_site' if shape['supported'] else 'unresolved_site_shape'}


def numeric_page_support(entry, request, decision, image, codes):
    value = str(entry.get('value') or '')
    if not request or decision['v3_proposal'].get('value') or not value.isdigit():
        return None
    if (request.get('page_confidence') or 0) < .85:
        return None
    if any(r in request['reasons'] for r in ('conflicting_scopes', 'glyph_shape_conflict')):
        return None
    parsed, _ = parse_value(entry['field'], request.get('page_raw'), codes=codes)
    if parsed != value:
        return None
    votes = [str(v['value']) for model in decision['v3_models'] for v in model if v.get('value')]
    if value not in votes or any(v != value and not (len(v) < len(value) and
            (value.startswith(v) or value.endswith(v))) for v in votes):
        return None
    shape = digit_evidence(image, entry)
    if (shape['count'] is None or shape['count'] > len(value)
            or not any(v['width_height'] >= .50*len(value)+.10 for v in shape['views'])):
        return None
    return {'reason': 'page_digits_and_scan_without_full_length_conflict', 'shape': shape, 'votes': votes}


def page_date_support(entry, request, decision, codes):
    if not request or decision['v3_proposal'].get('value'):
        return None
    if any(r in request['reasons'] for r in ('conflicting_scopes', 'glyph_shape_conflict')):
        return None
    parsed, why = parse_value(entry['field'], request.get('page_raw'), codes=codes)
    value = entry['value']
    if (not parsed or value_key(entry['field'], parsed) != value_key(entry['field'], value)
            or why not in ('explicit_date', 'unique_compact_date', 'confused_date')
            or (request.get('page_confidence') or 0) < .85):
        return None
    votes = [v['value'] for model in decision['v3_models'] for v in model if v.get('value')]
    if any(value_key(entry['field'], v) != value_key(entry['field'], value) for v in votes):
        return None
    if why != 'explicit_date' and not votes:
        return None
    return {'reason': 'page_date_without_conflicting_valid_read', 'parse_reason': why, 'votes': votes}


def source_mask(image, bbox, threshold=190):
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area >= 5 and not (w > .94*mask.shape[1] and h < .13*mask.shape[0]):
            clean[labels == i] = 255
    return clean


def tight_mask(mask):
    if mask is None or not np.any(mask):
        return None
    x, y, w, h = cv2.boundingRect(mask)
    return mask[y:y+h, x:x+w]


def rotated_mask(mask, angle, scale):
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, scale)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    width, height = int(h*sine+w*cosine)+4, int(h*cosine+w*sine)+4
    matrix[0, 2] += width/2-w/2
    matrix[1, 2] += height/2-h/2
    rotated = cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_LINEAR)
    _, rotated = cv2.threshold(rotated, 80, 255, cv2.THRESH_BINARY)
    return tight_mask(rotated)


def match_margin(template, margin, origin):
    template = tight_mask(template)
    if template is None or margin is None or not np.any(margin):
        return None
    distance = cv2.distanceTransform(cv2.bitwise_not(margin), cv2.DIST_L2, 3)
    best = None
    for angle in range(-90, 91, 15):
        for scale in (.65, .8, 1., 1.2, 1.4):
            rotated = rotated_mask(template, angle, scale)
            if rotated is None:
                continue
            h, w = rotated.shape
            if h > margin.shape[0] or w > margin.shape[1] or min(h, w) < 4:
                continue
            weights = (rotated > 0).astype(np.float32)
            if weights.sum() < 15:
                continue
            scores = cv2.matchTemplate(distance, weights, cv2.TM_CCORR) / weights.sum()
            minimum, _, location, _ = cv2.minMaxLoc(scores)
            x, y = location
            selected = margin[y:y+h, x:x+w]
            reverse = cv2.distanceTransform(cv2.bitwise_not(rotated), cv2.DIST_L2, 3)
            foreground = selected > 0
            if not np.any(foreground):
                continue
            symmetric = (float(minimum) + float(reverse[foreground].mean())) / 2
            normalized = symmetric / max(8, min(h, w))
            item = {'distance': round(normalized, 5), 'angle': angle, 'scale': scale,
                    'bbox': [origin[0]+x, origin[1]+y, origin[0]+x+w, origin[1]+y+h]}
            if best is None or item['distance'] < best['distance']:
                best = item
    return best


def separator_evidence(image, left, right):
    a, b = left['bbox'], right['bbox']
    height = max(12, min(a[3]-a[1], b[3]-b[1]))
    if b[0] - a[2] < 3 or b[0] - a[2] > 1.4*height:
        return []
    region = [a[2]-2, min(a[1], b[1]), b[0]+2, max(a[3], b[3])]
    evidence = []
    for threshold in (150, 190, 220):
        mask = source_mask(image, region, threshold)
        if mask is None:
            continue
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, count):
            x, y, w, h, area = map(int, stats[i])
            if h >= .55*height and w <= .8*h and area >= .025*height*height:
                evidence.append({'threshold': threshold, 'bbox': [region[0]+x, region[1]+y,
                    region[0]+x+w, region[1]+y+h], 'area': area})
    return evidence if len({e['threshold'] for e in evidence}) >= 2 else []


def paired_header(image, entry, boxes, codes):
    field = entry['field']
    if field not in ('SITE', 'TRANSECT') or same_box(entry.get('label_bbox'), entry.get('evidence_bbox')):
        return None
    bbox = entry['evidence_bbox']
    first = {'value': entry['value'], 'bbox': bbox}
    height = max(12, bbox[3]-bbox[1])
    candidates = []
    for box in boxes:
        b = box.get('bbox') or []
        if len(b) != 4 or b[0] <= bbox[2] or b[0]-bbox[2] > 1.4*height:
            continue
        if abs(center(b)[1] - center(bbox)[1]) > .75*height:
            continue
        raw = str(box.get('text') or '').strip().upper()
        if field == 'SITE' and re.fullmatch(r'[A-Z]{3,8}', raw):
            options = [raw] if raw in codes else sorted(c for c in codes if one_edit(raw, c))
            value = options[0] if len(options) == 1 else None
        elif field == 'TRANSECT' and re.fullmatch(r'\d{1,3}', raw):
            value = raw
        else:
            value = None
        if value and value != first['value']:
            second = {'value': value, 'bbox': b, 'raw': raw}
            evidence = separator_evidence(image, first, second)
            if evidence:
                candidates.append((second, evidence))
    if len(candidates) != 1:
        return None
    second, evidence = candidates[0]
    return {'field': field, 'headers': [first, second], 'separator': evidence}


def horizontal_extension(image, left, right, y, row_height):
    x1 = max(0, round(left-2.4*row_height))
    x2 = min(image.shape[1], round(left+.42*(right-left)))
    y1 = max(0, round(y-.12*row_height))
    y2 = min(image.shape[0], round(y+.12*row_height)+1)
    if x2 <= x1 or y2 <= y1:
        return 0
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    mask = (gray < 160).astype(np.uint8)
    row = np.any(mask, axis=0).astype(np.uint8)[None, :]
    row = cv2.morphologyEx(row, cv2.MORPH_CLOSE, np.ones((1, 4), np.uint8))[0]
    xs = np.flatnonzero(row)
    groups = []
    for x in xs:
        if not groups or x > groups[-1][-1]+1:
            groups.append([])
        groups[-1].append(int(x))
    crossing = [g for g in groups if x1+g[0] < left-5 and x1+g[-1] > left+.30*(right-left)]
    return max((left - (x1+g[0]) for g in crossing), default=0)


def panel_blocks(image, staged, header):
    first = header['headers'][0]['bbox']
    x, y = center(first)
    height = max(12, first[3]-first[1])
    panels = [p for p in staged['panels'] if p['row_count'] >= 4
              and p['bbox'][0] <= x < p['bbox'][2]
              and first[3]-height <= p['body_top'] <= first[3]+6*height]
    if not panels:
        return [], {'reason': 'no_unique_nearby_panel'}
    panels.sort(key=lambda p: abs(p['body_top']-first[3]))
    if len(panels) > 1 and abs(panels[0]['body_top']-panels[1]['body_top']) < .5*panels[0]['row_height']:
        return [], {'reason': 'overlapping_panels'}
    panel = panels[0]
    rows = {}
    for cell in staged['cells']:
        if cell['table'] == panel['table'] and cell.get('panel') == panel['panel']:
            rows.setdefault(int(cell['row']), []).append(cell)
    row_bounds = {row: union([c['page_bbox'] for c in cells]) for row, cells in rows.items()}
    active = []
    for row, cells in sorted(rows.items()):
        cells = sorted(cells, key=lambda c: c['col'])
        if any(str(c.get('raw') or '').strip() for c in cells[1:]):
            active.append(row)
    groups = []
    for row in active:
        if not groups or row > groups[-1][-1]+1:
            groups.append([])
        groups[-1].append(row)
    n = len(header['headers'])
    details = {'panel': panel['id'], 'active_groups': groups}
    if len(groups) > n:
        main = [groups[0]]
        for group in groups[1:]:
            if group[0] - main[-1][-1] > 2:
                break
            main.append(group)
        if len(main) == n:
            groups = main
    if len(groups) != n or any(len(g) < 2 for g in groups):
        if n != 2 or not active:
            return [], {**details, 'reason': 'no_separated_rows'}
        left, right, rh = panel['bbox'][0], panel['bbox'][2], panel['row_height']
        extensions = [(row, horizontal_extension(image, left, right, row_bounds[row][1], rh))
                      for row in active[1:] if row-1 in row_bounds]
        details['line_extensions'] = extensions
        candidates = [(r, d) for r, d in extensions if d >= .60*rh]
        if len(candidates) != 1:
            return [], {**details, 'reason': 'no_unique_extended_divider'}
        split = candidates[0][0]
        groups = [[r for r in active if r < split], [r for r in active if r >= split]]
        if any(len(g) < 2 for g in groups):
            return [], {**details, 'reason': 'short_divided_group'}
    result = []
    for group in groups:
        bounds = union([row_bounds[r] for r in group])
        result.append({'table': panel['table'], 'panel': panel['panel'], 'rows': group,
                       'scope_bbox': bounds})
    return result, {**details, 'reason': 'separate_row_blocks'}


def source_scopes(image, staged, reading, codes):
    changes = []
    for entry in reading['entries']:
        if entry['kind'] not in ('page_header', 'table_header'):
            continue
        pair = paired_header(image, entry, staged['page']['boxes'], codes)
        if not pair:
            continue
        blocks, geometry = panel_blocks(image, staged, pair)
        result = {**pair, 'entry': entry, 'geometry': geometry, 'blocks': blocks, 'matches': [], 'entries': []}
        if len(blocks) == len(pair['headers']):
            panel = next(p for p in staged['panels'] if p['id'] == geometry['panel'])
            left = panel['bbox'][0]
            rh = panel['row_height']
            for block in blocks:
                bounds = block['scope_bbox']
                box = [max(0, round(left-3.1*rh)), round(bounds[1]),
                       max(1, round(left-.10*rh)), round(bounds[3])]
                margin = source_mask(image, box, 190)
                matches = []
                for header in pair['headers']:
                    template = source_mask(image, header['bbox'], 190)
                    matches.append(match_margin(template, margin, box[:2]))
                result['matches'].append(matches)
            matrix = result['matches']
            chosen = []
            if len(matrix) == 2 and all(m is not None for row in matrix for m in row):
                diagonal = matrix[0][0]['distance'] + matrix[1][1]['distance']
                crossed = matrix[0][1]['distance'] + matrix[1][0]['distance']
                if (all(matrix[i][i]['distance'] <= .12 for i in range(2))
                        and diagonal <= .95*crossed and crossed-diagonal >= .002):
                    chosen = [0, 1]
            if len(chosen) == len(blocks) and len(set(chosen)) == len(chosen):
                for block, index, row in zip(blocks, chosen, matrix, strict=True):
                    header = pair['headers'][index]
                    result['entries'].append({'field': entry['field'], 'value': header['value'],
                        'raw': header.get('raw', header['value']), 'kind': 'row_marker',
                        'label_bbox': row[index]['bbox'], 'evidence_bbox': header['bbox'],
                        'scope_bbox': block['scope_bbox'], 'reason': 'source_matched_margin_and_header',
                        'source_scope': {'block': block, 'match': row[index], 'header': header}})
        result['reason'] = 'matched_source_blocks' if result['entries'] else 'multiple_headers_scope_unresolved'
        changes.append(result)
    return changes


def same_entry(a, b):
    return (a['field'] == b['field'] and same_box(a.get('label_bbox'), b.get('label_bbox'))
            and same_box(a.get('evidence_bbox'), b.get('evidence_bbox')))


def related_decisions(entry, decisions):
    return [(r, d) for r, d in decisions if r['kind'] in ('header', 'missing_header')
            and r['field'] == entry['field'] and same_box(r['label_bbox'], entry['label_bbox'])
            and same_box(r['bbox'], entry['evidence_bbox'])]


def merge_reading(image, staged, page, targeted, decisions, vocab, survey):
    from .w10_v11_local import local_entries

    codes, _ = sibling_codes(survey, vocab)
    scopes = source_scopes(image, staged, page, codes)
    entries = [dict(e) for e in targeted['entries']]
    changes = []
    for scope in scopes:
        old = scope['entry']
        entries = [e for e in entries if not same_entry(e, old)]
        entries.extend(scope['entries'])
        changes.append({'field': old['field'], 'before': [old], 'after': scope['entries'],
                        'reason': scope['reason'], 'evidence': scope})
        local, matches = local_entries(image, staged, scope)
        if matches:
            entries.extend(local)
            changes.append({'field': old['field'], 'before': [], 'after': local,
                            'reason': 'source_matched_local_label' if local else 'local_label_scope_unresolved',
                            'evidence': matches})
    for entry in page['entries']:
        if entry['kind'] not in ('page_header', 'table_header'):
            continue
        if any(same_entry(entry, scope['entry']) for scope in scopes):
            continue
        selected = [e for e in entries if same_entry(e, entry)]
        if entry['field'] == 'SITE':
            correction = site_correction(image, entry, survey, vocab)
            if correction and correction['value']:
                if all(e['value'] == entry['value'] for e in selected):
                    revised = [{**(selected[0] if selected else entry), 'value': correction['value'],
                                'reason': correction['reason'], 'source_check': correction}]
                    entries = [e for e in entries if not same_entry(e, entry)] + revised
                    changes.append({'field': 'SITE', 'before': selected, 'after': revised,
                                    'reason': correction['reason'], 'evidence': correction})
        if selected:
            continue
        linked = related_decisions(entry, decisions)
        if not linked:
            continue
        request = linked[0][0]
        if any(any(reason in r['reasons'] for reason in ('conflicting_scopes', 'glyph_shape_conflict'))
               for r, _ in linked):
            continue
        models = [model for _, d in linked for model in d['v3_models']]
        proposals = [d['v3_proposal']['value'] for _, d in linked if d['v3_proposal'].get('value')]
        if any(value_key(entry['field'], v) != value_key(entry['field'], entry['value']) for v in proposals):
            continue
        decision = {'v3_proposal': {'value': None}, 'v3_models': models}
        if entry['field'] in DATES:
            support = page_date_support(entry, request, decision, codes)
        elif entry['field'] in ('OBS_CODE', 'TRANSECT'):
            support = numeric_page_support(entry, request, decision, image, codes)
        else:
            support = None
        if support:
            restored = {**entry, 'reason': support['reason'], 'source_check': support}
            entries.append(restored)
            changes.append({'field': entry['field'], 'before': [], 'after': [restored],
                            'reason': support['reason'], 'evidence': support,
                            'requests': [r['request_id'] for r, _ in linked]})
    kept = []
    for entry in entries:
        if entry['kind'] in ('page_header', 'table_header') and entry['field'] in ('OBS_CODE', 'TRANSECT'):
            value = str(entry.get('value') or '')
            if value.isdigit():
                evidence = digit_evidence(image, entry)
                if evidence['count'] is not None and evidence['count'] > len(value):
                    changes.append({'field': entry['field'], 'before': [entry], 'after': [],
                                    'reason': 'more_stable_scan_glyphs_than_read_digits', 'evidence': evidence})
                    continue
        kept.append(entry)
    return {**targeted, 'entries': kept}, changes

