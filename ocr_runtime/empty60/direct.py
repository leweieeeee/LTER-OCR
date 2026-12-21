import re

from collections import defaultdict

import cv2

import numpy as np

INTEGER = re.compile(r'(?:^|_)(?:COUNT|FRONDS_1M|FRONDS_SFC|F_1M|F_SFC)(?:_\d+)?$')


MEASURE = re.compile(r'(?:^|_)(?:COUNT|SIZE(?:_CM)?|FRONDS_1M|FRONDS_SFC|F_1M|F_SFC)(?:_\d+)?$')


TRANSECT = re.compile(r'(?:TRANSECT|TR|PLOT|QUAD|STATION)(?:_\d+)*$')


LIST_FIELD = re.compile(r'SIZE_OR_COUNT(?:_SIZE)?(?:_\d+)?$')


PAIR = r'\d{1,3}\(\d{1,3}(?:\.\d+)?\)'


GLYPHS = str.maketrans({'I': '1', 'i': '1', 'l': '1', 'L': '1', '|': '1',
                        'S': '5', 's': '5', 'O': '0', 'o': '0', 'Z': '2', 'z': '2'})


AMBIGUOUS_DIGITS = {'A': {'4'}, 'H': {'4'}, 'G': {'6', '9'}, 'Q': {'0', '9'}}


def text(value):
    return str(value or '').strip()


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def empty(cell):
    stage = (cell.get('stages') or {}).get('improved') or {}
    return not text(stage.get('value')) and stage.get('source_row') is None


def glyph(image, cell):
    if image is None or not cell or len(cell.get('bbox') or []) != 4:
        return None
    x0, y0, x1, y1 = map(lambda v: int(round(v)), cell['bbox'])
    h, w = y1 - y0, x1 - x0
    if min(h, w) < 18 or x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
        return None
    mx, my = max(4, round(w * .05)), max(4, round(h * .12))
    crop = image[y0 + my:y1 - my, x0 + mx:x1 - mx]
    if not crop.size:
        return None
    mask = (crop < 200).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        x, y, cw, ch, area = map(int, stats[i])
        if area < 3 or cw >= .70 * w or ch >= .90 * h and cw <= .12 * h:
            mask[labels == i] = 0
    ys, xs = np.nonzero(mask)
    if len(xs) < max(10, .35 * h):
        return None
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    gh, gw = bottom - top, right - left
    if not .28 * h <= gh <= .81 * h or gw > 1.12 * gh:
        return None
    patch = mask[top:bottom, left:right]
    scale = min(32 / gh, 32 / max(1, gw))
    patch = cv2.resize(patch, (max(1, round(gw * scale)), max(1, round(gh * scale))), interpolation=cv2.INTER_NEAREST)
    output = np.zeros((40, 40), np.uint8)
    y, x = (40 - patch.shape[0]) // 2, (40 - patch.shape[1]) // 2
    output[y:y + patch.shape[0], x:x + patch.shape[1]] = patch
    return output


def shape_distance(a, b):
    da = cv2.distanceTransform(1 - a, cv2.DIST_L2, 3)
    db = cv2.distanceTransform(1 - b, cv2.DIST_L2, 3)
    return (float(da[b > 0].mean()) + float(db[a > 0].mean())) / 64


def template_digit(cell, peers, image, wanted=None):
    target = glyph(image, cell)
    if target is None:
        return None
    scores = defaultdict(list)
    for peer in peers:
        if peer is cell or peer.get('source_row') is not None:
            continue
        stage = (peer.get('stages') or {}).get('improved') or {}
        val = text(stage.get('value'))
        if not re.fullmatch(r'\d', val) or text(peer.get('raw')) != val or stage.get('state') != 'direct':
            continue
        shape = glyph(image, peer)
        if shape is not None:
            scores[val].append(shape_distance(target, shape))
    ranked = sorted((sum(sorted(v)[:2]) / 2, k) for k, v in scores.items() if len(v) >= 2)
    if len(ranked) < 2 or ranked[0][0] > .115 or ranked[1][0] - ranked[0][0] < .035:
        return None
    if wanted is not None and ranked[0][1] != wanted:
        return None
    return ranked[0][1]


def page_boxes(cell, table):
    ids = set((cell.get('read_evidence') or {}).get('page_box_ids', []))
    ids.update((cell.get('read_evidence') or {}).get('crossing_box_ids', []))
    return [b for b in (table.get('ocr') or {}).get('boxes', []) if b.get('page_box_id') in ids]


def center_in(box, bounds):
    if len(box or []) != 4 or len(bounds or []) != 4:
        return False
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]


def digits(raw):
    return re.sub(r'\D', '', text(raw).translate(GLYPHS))


def written_ink(cell):
    evidence = cell.get('read_evidence') or {}
    image = evidence.get('image') or {}
    return (image.get('usable') is True and image.get('blank') is False and image.get('line_like') is False
            and not evidence.get('crossing_box_ids') and cell.get('source_row') is None
            and cell.get('source_col') is None)


def propose(cells, tables, context):
    result = []
    groups = defaultdict(list)
    for c in cells:
        groups[c['page'], c['table']].append(c)
    for index, cell in enumerate(cells):
        if not empty(cell) or cell.get('source_row') is not None:
            continue
        field, raw = text(cell.get('field')).upper(), text(cell.get('raw'))
        table_key = cell['page'], cell['table']
        table, peers = tables.get(table_key, {}), groups[table_key]
        boxes = page_boxes(cell, table)
        aligned = [b for b in boxes if center_in(b.get('bbox'), cell.get('bbox'))]
        best_conf = max((float(b.get('conf') or 0) for b in aligned), default=0)
        row_read = (cell.get('read_evidence') or {}).get('row_reread') or {}
        reread = (cell.get('read_evidence') or {}).get('reread') or {}
        candidate, reason, risk = None, None, 'conservative'

        if LIST_FIELD.fullmatch(field):
            if re.fullmatch(rf'{PAIR}(?:\s+{PAIR})+', raw) and len(aligned) >= 2 and best_conf >= .85:
                candidate, reason = ','.join(raw.split()), 'separate_parenthesized_pairs'
            row_value = text(row_read.get('row_candidate'))
            cell_value = text(reread.get('candidate'))
            if (not candidate and row_read.get('status') == 'read' and float(row_read.get('candidate_conf') or 0) >= .90
                    and reread.get('requested') and float(reread.get('candidate_conf') or 0) >= .80
                    and re.fullmatch(r'\d{1,3}(?:,\d{1,3}){3,}', row_value)
                    and digits(cell_value) and distance(digits(row_value), digits(cell_value)) <= max(2, len(digits(row_value)) // 4)):
                candidate, reason, risk = row_value, 'numeric_list_supported_by_cell_read', 'risky'

        if TRANSECT.fullmatch(field) and not candidate:
            crossed = set((cell.get('read_evidence') or {}).get('crossing_box_ids', []))
            options = [b for b in aligned if b.get('page_box_id') in crossed
                       and float(b.get('conf') or 0) >= .90 and re.fullmatch(r'\d{1,2}\(\d{1,3}\)', text(b.get('text')))]
            if len(options) == 1:
                option = text(options[0]['text'])
                local = text(reread.get('candidate'))
                if local and digits(option) == digits(local) and float(reread.get('candidate_conf') or 0) >= .75:
                    candidate, reason, risk = option, 'crossing_identifier_with_matching_local_glyphs', 'risky'
            if not candidate and re.fullmatch(r'\d{1,2}', raw) and raw == text((cell.get('value') or '')):
                adjacent = [p for p in peers if p['col'] == cell['col'] and p.get('panel') == cell.get('panel')
                            and abs(p['row'] - cell['row']) == 1 and text(p.get('raw')) == raw
                            and text(((p.get('stages') or {}).get('improved') or {}).get('value')) == raw
                            and p.get('source_row') is None]
                if len(adjacent) == 2 and glyph(table.get('image'), cell) is not None:
                    candidate, reason = raw, 'written_identifier_between_matching_neighbors'
            if not candidate:
                alt = text(reread.get('candidate')) or text(row_read.get('row_candidate'))
                conf = float(reread.get('candidate_conf') or row_read.get('candidate_conf') or 0)
                if re.fullmatch(r'\d', alt) and conf >= .15 and not (reread.get('selection_evidence') or {}).get('crossing_stroke'):
                    if template_digit(cell, [p for p in peers if p['col'] == cell['col']], table.get('image'), alt):
                        candidate, reason, risk = alt, 'identifier_supported_by_local_glyphs', 'risky'

        if (re.fullmatch(r'SIDE(?:_\d+)*', field) and raw == '1' and not candidate
                and written_ink(cell) and any(text(b.get('text')) == raw for b in aligned)):
            written = set()
            for peer in peers:
                stage = (peer.get('stages') or {}).get('improved') or {}
                reading = text(peer.get('raw')).upper()
                value = text(stage.get('value')).upper()
                if (peer['col'] != cell['col'] or peer.get('panel') != cell.get('panel') or not written_ink(peer)
                        or stage.get('state') != 'direct' or stage.get('source_row') is not None
                        or stage.get('source_col') is not None):
                    continue
                if (reading, value) in {('I', 'I'), ('O', 'O'), ('0', 'O')}:
                    written.add(value)
            if {'I', 'O'} <= written:
                candidate, reason = 'I', 'side_digit_in_confirmed_I_O_column'

        if re.fullmatch(r'(?:LOCATION|DIRECTION|DIR)(?:_\d+)*', field) and raw.upper() in 'NSEW' and len(raw) == 1 and not candidate:
            neighbors = [p for p in peers if p['col'] == cell['col'] and p.get('panel') == cell.get('panel')
                         and abs(p['row'] - cell['row']) == 1 and p.get('source_row') is None
                         and text(((p.get('stages') or {}).get('improved') or {}).get('value')).upper() == raw.upper()
                         and text(p.get('raw')).upper() == raw.upper()]
            if len(neighbors) == 2 and aligned:
                candidate, reason = raw.upper(), 'written_direction_between_matching_neighbors'

        if MEASURE.search(field) and not candidate and aligned and best_conf >= .75:
            translated = raw.translate(GLYPHS)
            if (raw != translated and re.fullmatch(r'[0-9]{1,4}', translated)
                    and re.fullmatch(r'[0-9IiLl|SsOoZz]+', raw) and len(raw) <= 3
                    and (len(raw) >= 2 or raw in 'Ss')):
                candidate, reason = translated, 'numeric_column_common_glyphs'
            elif INTEGER.search(field) and re.fullmatch(r'\d{1,2}\.\d', raw):
                candidate, reason, risk = raw.replace('.', ''), 'decimal_mark_in_integer_count', 'risky'
            elif re.fullmatch(r'\d{1,2}\)', raw):
                candidate, reason, risk = raw[:-1] + '1', 'closing_glyph_in_numeric_column', 'risky'

        if MEASURE.search(field) and not candidate and aligned and re.fullmatch(r'[A-Za-z]', raw):
            cell_alt = text(reread.get('candidate')).upper()
            row_alt = text(row_read.get('row_candidate'))
            selection = row_read.get('selection_evidence') or {}
            if (INTEGER.search(field) and row_read.get('decision') == 'row_confidence_too_low'
                    and row_read.get('status') == 'read' and float(row_read.get('candidate_conf') or 0) >= .70
                    and float(selection.get('minimum_character_confidence') or 0) >= .70
                    and selection.get('candidate_shape') == 'digits' and selection.get('crossing_stroke') is False
                    and selection.get('dash_shaped_ink') is False and len(row_alt) == 1
                    and raw.upper() != cell_alt and row_alt in AMBIGUOUS_DIGITS.get(raw.upper(), set())
                    and row_alt in AMBIGUOUS_DIGITS.get(cell_alt, set())
                    and glyph(table.get('image'), cell) is not None):
                candidate, reason, risk = row_alt, 'row_digit_with_two_compatible_glyphs', 'risky'
        if candidate:
            evidence_type = ('ocr_and_shape' if reason in {'identifier_supported_by_local_glyphs',
                                                           'row_digit_with_two_compatible_glyphs',
                                                           'written_identifier_between_matching_neighbors'} else 'saved_ocr')
            result.append({'index': index, 'value': candidate, 'reason': reason, 'risk': risk,
                           'evidence_type': evidence_type})
    return result

