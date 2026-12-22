import re

from collections import defaultdict

from .date_normalization import parse_explicit_date

from .w10_v2_dates import best_traces, date_traces

FIELDS = ('SITE', 'TRANSECT', 'DATE', 'DATE_COLLECTED', 'DATE_SORTED', 'OBS_CODE')


DATES = {'DATE', 'DATE_COLLECTED', 'DATE_SORTED'}


LABEL = re.compile(
    r'^\s*(?P<label>DATE\s+COLLECTED|COLLECTED\s+DATE|DATE\s+SORTED|SORTED\s+DATE|'
    r'OBS(?:ERVER)?[ _]+CODE|INVESTIGATOR(?:[ _]+CODE)?|SITE\s*&\s*BRUSH\s*#?|'
    r'SITE\s+CODE|TRANSECT(?:\(S\)|S)?|SITE|DATE|TR)'
    r'(?=$|\s|[:=#]|\d|[A-Z]{2,7}(?:\d|$))', re.I)


LABEL_SCAN = re.compile(r'(?<![A-Za-z0-9_])' + LABEL.pattern.removeprefix(r'^\s*'), re.I)


STOP = re.compile(r'(?:\s+|(?<=\d))(?=VIS(?:IBILITY)?(?:\b|[,.:\d])|DEPTH\b|'
                  r'SORTER\b|UPDATED?\b|REV(?:ISION)?\b|PRINT(?:ED)?\b|NOTES?\b|'
                  r'SAMPLING\s+ROUND\b|COMPOSITE\b)', re.I)


HEADING = re.compile(r'^(?:SPECIES(?:\s+CODE)?|SP(?:ECIES)?[_ ]?CODE|SIDE|SECTION|'
                     r'SIZE(?:\s*\(.*\))?|COUNT|FRONDS?|N|E|S|W)(?:\b|$)', re.I)


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def inside(point, box):
    return bool(point and len(box or []) == 4 and box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3])


def field_name(label, survey):
    label = re.sub(r'[ _]+', ' ', label.upper()).strip()
    if label in ('DATE COLLECTED', 'COLLECTED DATE'):
        return 'DATE_COLLECTED'
    if label in ('DATE SORTED', 'SORTED DATE'):
        return 'DATE_SORTED'
    if label.startswith(('OBS', 'INVESTIGATOR')):
        return 'OBS_CODE'
    if label.startswith('SITE'):
        return 'SITE'
    if label.startswith(('TRANSECT', 'TR')):
        return 'TRANSECT'
    if label == 'DATE':
        return 'DATE_COLLECTED' if str(survey).upper() == 'BRUSH_INVERTEBRATES' else 'DATE'
    return None


def label_parts(text, survey):
    match = LABEL.match(str(text or ''))
    if not match:
        return None
    label = match['label']
    tail = str(text)[match.end():].strip(' \t:;,_=|')
    stop = STOP.search(tail)
    if stop:
        tail = tail[:stop.start()].strip(' \t:;,_=|')
    return field_name(label, survey), label, tail


def parse_value(field, raw, label='', codes=()):
    raw = str(raw or '').strip(' \t:;,_=|')
    stop = STOP.search(raw)
    if stop:
        raw = raw[:stop.start()].strip(' \t:;,_=|')
    if not raw:
        return None, 'empty'
    if field in DATES:
        cleaned = raw.upper().replace('Ø', '0').replace('O', '0')
        cleaned = re.sub(r'(?<=\d)S(?=\s*(?:$|[/.,+\-]))', '5', cleaned)
        cleaned = re.sub(r'(?<=\d)[+](?=\d)', '/', cleaned)
        parsed = parse_explicit_date(cleaned)
        if parsed['status'] == 'valid':
            return parsed['display'], 'explicit_date' if cleaned == raw else 'confused_date'
        if sum(c.isdigit() for c in cleaned) < 5 or (cleaned.isdigit() and len(cleaned) < 6):
            return None, 'insufficient_date_digits'
        traces = best_traces(cleaned)
        if len(traces) == 1:
            winner = next(iter(traces))
            costs = date_traces(cleaned)
            if any(candidate != winner and cost <= costs[winner] + 1 for candidate, cost in costs.items()):
                return None, 'competing_compact_dates'
            year, month, day = winner.split('-')
            return f'{int(month)}/{int(day)}/{year[-2:]}', 'unique_compact_date'
        return None, 'ambiguous_date'
    if field == 'SITE':
        text = raw.upper()
        parenthesized = re.fullmatch(r'[A-Z .-]+\s*\(([A-Z]{2,8})\)', text)
        if parenthesized:
            text = parenthesized[1]
        if '&' in label and 'BRUSH' in label.upper():
            brush = re.fullmatch(r'([A-Z]{2,8})\s*[-# ]?\s*\d{1,3}', text)
            if brush:
                text = brush[1]
        text = re.sub(r'\s+', '', text)
        if not re.fullmatch(r'[A-Z0-9]{2,8}', text) or not re.search(r'[A-Z]', text):
            return None, 'invalid_site'
        if text in codes:
            return text, 'literal_site_code'
        if codes:
            from .w10_scoped_guard import site_value

            return site_value(text, codes, allow_novel=True)
        return (text, 'literal_site') if re.fullmatch(r'[A-Z]{2,8}', text) else (None, 'invalid_site')
    if field == 'TRANSECT':
        raw = re.sub(r'^(?:TR(?:ANSECT)?)\s*[:=#]?\s*', '', raw, flags=re.I)
        raw = raw.replace('Ø', '0').replace('ø', '0')
        if re.fullmatch(r'\d{1,4}', raw):
            return raw, 'numeric_transect'
        if re.fullmatch(r'[A-Z]{2}\s*\d{1,3}', raw, re.I):
            return re.sub(r'\s+', '', raw).upper(), 'prefixed_transect'
        return None, 'ambiguous_transect'
    if field == 'OBS_CODE':
        raw = raw.replace('Ø', '0').replace('ø', '0')
        if re.fullmatch(r'\d(?:\s*\d){0,5}', raw):
            return re.sub(r'\s+', '', raw), 'observer_digits'
        return None, 'invalid_observer'
    return None, 'unsupported_field'


def valid_boxes(page):
    result = []
    for box in page.get('boxes', []):
        if len(box.get('bbox', [])) != 4 or not str(box.get('text') or '').strip():
            continue
        text, bounds = str(box['text']).strip(), list(map(float, box['bbox']))
        matches = list(LABEL_SCAN.finditer(text))
        if len(matches) < 2 or matches[0].start() > 0:
            result.append({**box, 'bbox': bounds, 'text': text})
            continue
        for i, match in enumerate(matches):
            start, end = match.start(), matches[i+1].start() if i+1 < len(matches) else len(text)
            left = bounds[0] + (bounds[2]-bounds[0]) * start / len(text)
            right = bounds[0] + (bounds[2]-bounds[0]) * end / len(text)
            result.append({**box, 'bbox': [left, bounds[1], right, bounds[3]], 'text': text[start:end].strip(),
                           'source_bbox': bounds})
    return result


def candidates_for_label(index, boxes, field, label, width, codes, survey):
    box = boxes[index]
    left, top, right, bottom = box['bbox']
    cx, cy = center(box['bbox'])
    height = max(bottom - top, 1)
    choices = []
    for j, other in enumerate(boxes):
        if j == index or label_parts(other['text'], survey) or HEADING.match(other['text']):
            continue
        ax, ay, bx, by = other['bbox']
        ox, oy = center(other['bbox'])
        value, reason = parse_value(field, other['text'], label, codes)
        if not value:
            continue
        other_height = max(by - ay, 1)
        scale = max(height, other_height)
        gap = ax - right
        if ox > cx and -.5 * scale <= gap <= min(.22 * width, 9 * scale) and abs(oy - cy) <= .85 * scale:
            blocked = any(k not in (index, j) and label_parts(b['text'], survey)
                          and right < center(b['bbox'])[0] < ax
                          and abs(center(b['bbox'])[1] - cy) <= scale for k, b in enumerate(boxes))
            if not blocked:
                choices.append((max(0, gap) / scale + abs(oy - cy) / scale, [j], value, reason, 'right'))
        elif abs(ox - cx) <= max((right - left) / 2, 1.2 * scale) and 0 < abs(oy - cy) <= 2.5 * scale:
            choices.append((3 + abs(oy - cy) / scale + abs(ox - cx) / scale, [j], value, reason, 'vertical'))
    if field in DATES | {'OBS_CODE'}:
        for j, first in enumerate(boxes):
            if j == index or not re.fullmatch(r'[0-9ØO/.,+\s\-]+', first['text'], re.I):
                continue
            ax, ay, bx, by = first['bbox']
            scale = max(height, by - ay, 1)
            ox, oy = center(first['bbox'])
            if not (ox > cx and -.5 * scale <= ax - right <= min(.22 * width, 9 * scale)
                    and abs(oy - cy) <= .85 * scale):
                continue
            if parse_value(field, first['text'], label, codes)[0]:
                continue
            for k, second in enumerate(boxes):
                if k in (index, j) or not re.fullmatch(r'[0-9ØO/.,+\s\-]+', second['text'], re.I):
                    continue
                sx, sy, tx, ty = second['bbox']
                _, my = center(second['bbox'])
                if not (-.2 * scale <= sx - bx <= .8 * scale and abs(my - oy) <= .65 * scale):
                    continue
                raw = first['text'] + ' ' + second['text']
                value, reason = parse_value(field, raw, label, codes)
                if value:
                    choices.append((max(0, ax - right) / scale + abs(oy - cy) / scale + .3,
                                    [j, k], value, reason, 'joined'))
    return sorted(choices)


def joined_box(boxes, indices):
    chosen = [boxes[i] for i in indices]
    return {'text': ' '.join(b['text'] for b in chosen),
            'bbox': [min(b['bbox'][0] for b in chosen), min(b['bbox'][1] for b in chosen),
                     max(b['bbox'][2] for b in chosen), max(b['bbox'][3] for b in chosen)],
            'conf': min(float(b.get('conf') or 0) for b in chosen)}


def column_entries(index, boxes, field, label, width, height, codes, survey, panels=()):
    label_box = boxes[index]['bbox']
    cx, cy = center(label_box)
    line_height = max(label_box[3] - label_box[1], 1)
    owners = [p for p in panels if field in p.get('metadata_fields', []) and inside((cx, cy), p['bbox'])
              and p['body_top'] - 2 * p['row_height'] <= cy < p['body_top']]
    matches = [(p, col) for p in owners for col in p.get('columns', [])
               if field in col.get('fields', []) and col['bbox'][0] <= cx < col['bbox'][2]]
    x_ranges = {(round(c['bbox'][0], 2), round(c['bbox'][2], 2)) for _, c in matches}
    if len(x_ranges) != 1:
        return []
    lower, upper = next(iter(x_ranges))
    scope = min((p['bbox'] for p, _ in matches), key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
    marks = []
    for j, box in enumerate(boxes):
        x, y = center(box['bbox'])
        if j == index or not lower <= x < upper or y <= label_box[3] or not inside((x, y), scope):
            continue
        if label_parts(box['text'], survey) or HEADING.match(box['text']):
            continue
        value, reason = parse_value(field, box['text'], label, codes)
        if field in DATES and reason == 'unique_compact_date':
            continue
        if value:
            marks.append((box['bbox'][1], box, value, reason))
    marks.sort(key=lambda item: item[0])
    entries = []
    for i, (top, box, value, reason) in enumerate(marks):
        bottom = marks[i + 1][0] if i + 1 < len(marks) else scope[3]
        if field in DATES or field == 'OBS_CODE':
            bottom = min(bottom, box['bbox'][3] + line_height / 2)
        entries.append({'field': field, 'value': value, 'raw': box['text'], 'reason': reason,
                        'label_bbox': label_box, 'evidence_bbox': box['bbox'], 'kind': 'metadata_column',
                        'scope_bbox': [scope[0], top, scope[2], bottom], 'column_x': [lower, upper]})
    return entries


def scope_headers(entries, width, height, panels=()):
    groups = defaultdict(list)
    for entry in entries:
        if entry['kind'] == 'page_header':
            groups[entry['field']].append(entry)
    for field_entries in groups.values():
        if len(field_entries) == 1:
            field_entries[0]['scope_bbox'] = [0, 0, width, height]
            continue
        for entry in field_entries:
            x, y = center(entry['label_bbox'])
            panel = [p for p in panels if inside((x, y), p['bbox'])]
            if len(panel) == 1:
                entry['scope_bbox'] = list(panel[0]['bbox'])
                continue
            same_line = sorted((other for other in field_entries if
                                abs(center(other['label_bbox'])[1] - y) <=
                                max(entry['label_bbox'][3] - entry['label_bbox'][1], 1)),
                               key=lambda other: other['label_bbox'][0])
            pos = next(i for i, other in enumerate(same_line) if other is entry)
            left = 0 if pos == 0 else max(0, entry['label_bbox'][0] - width * .025)
            right = width if pos + 1 == len(same_line) else max(left, same_line[pos + 1]['label_bbox'][0] - width * .025)
            below = [other['label_bbox'][1] for other in field_entries
                     if other['label_bbox'][1] > entry['label_bbox'][3]
                     and abs(center(other['label_bbox'])[0] - x) < width * .16]
            top = 0 if not below else min(entry['label_bbox'][1], height)
            bottom = min(below, default=height)
            entry['scope_bbox'] = [left, top, right, bottom]
            if len(same_line) == 1 and not below and entry is not field_entries[0]:
                entry['scope_bbox'][1] = entry['label_bbox'][1]
    return entries


def read_page(page, width, height, survey, codes=(), panels=()):
    boxes = valid_boxes(page)
    entries, unresolved = [], []
    for index, box in enumerate(boxes):
        if survey in ('FROND_LOSS', 'FROND_DENSITY'):
            title = re.fullmatch(r'FROND\s+(?:LOSS|DENSITY)\s+AT\s+([A-Z]{2,8})', box['text'], re.I)
            if title:
                value, reason = parse_value('SITE', title[1], codes=codes)
                if value:
                    entries.append({'field': 'SITE', 'value': value, 'raw': title[1], 'reason': reason,
                                    'label_bbox': box['bbox'], 'evidence_bbox': box['bbox'],
                                    'kind': 'page_header', 'scope_bbox': [0, 0, width, height]})
                continue
        parts = label_parts(box['text'], survey)
        if not parts or center(box['bbox'])[1] > .8 * height:
            continue
        field, label, tail = parts
        if field not in FIELDS:
            continue
        value, reason = parse_value(field, tail, label, codes)
        if reason == 'unique_compact_date' and float(box.get('conf') or 0) < .90:
            value, reason = None, 'low_confidence_compact_date'
        if not tail:
            column = column_entries(index, boxes, field, label, width, height, codes, survey, panels)
            if column:
                entries.extend(column)
                continue
            x, y = center(box['bbox'])
            heading = any(p.get('row_count', 0) >= 3 and p['bbox'][0] <= x < p['bbox'][2]
                          and p['body_top'] - 3 * p['row_height'] <= y < p['body_top'] + .65 * p['row_height']
                          for p in panels)
            owned_heading = any(field in p.get('metadata_fields', []) and p['bbox'][0] <= x < p['bbox'][2]
                                and p['body_top'] - 3 * p['row_height'] <= y < p['body_top']
                                for p in panels)
            if (field == 'TRANSECT' and heading) or owned_heading:
                unresolved.append({'field': field, 'label': label, 'raw': '', 'label_bbox': box['bbox'],
                                   'reason': 'table_heading_requires_scoped_value'})
                continue
        evidence_box = box
        if not value and not tail:
            choices = candidates_for_label(index, boxes, field, label, width, codes, survey)
            if choices and (len(choices) == 1 or choices[1][0] - choices[0][0] > .7):
                _, selected, value, reason, _ = choices[0]
                evidence_box = joined_box(boxes, selected)
        if value:
            point = center(box['bbox'])
            local = [p for p in panels if inside(point, p['bbox'])
                     and point[1] >= p.get('body_top', height) - p.get('row_height', 0) * 2]
            scope = list(local[0]['bbox']) if len(local) == 1 else [0, 0, width, height]
            entries.append({'field': field, 'value': value, 'raw': tail if evidence_box is box else evidence_box['text'],
                            'reason': reason, 'confidence': evidence_box.get('conf'),
                            'label_bbox': box['bbox'], 'evidence_bbox': evidence_box['bbox'],
                            'kind': 'table_header' if len(local) == 1 else 'page_header', 'scope_bbox': scope})
        else:
            unresolved.append({'field': field, 'label': label, 'raw': tail, 'label_bbox': box['bbox'],
                               'evidence_bbox': evidence_box['bbox'], 'confidence': box.get('conf'), 'reason': reason})
    return {'entries': scope_headers(entries, width, height, panels), 'unresolved': unresolved}


def deliver(reading, point, direct=None):
    direct = direct or {}
    values, evidence = {}, {}
    for field in FIELDS:
        if field in direct:
            values[field] = direct[field]
            evidence[field] = {'reason': 'direct_observation_field'}
            continue
        selected = [e for e in reading['entries'] if e['field'] == field and inside(point, e['scope_bbox'])]
        local = [e for e in selected if e['kind'] in ('metadata_column', 'table_header', 'row_marker')]
        selected = local or selected
        distinct = {e['value'] for e in selected}
        values[field] = next(iter(distinct)) if len(distinct) == 1 else ''
        evidence[field] = {'reason': 'unique_scoped_value' if len(distinct) == 1 else
                           'competing_scopes' if distinct else 'no_scoped_value',
                           'entries': selected}
    return values, evidence

