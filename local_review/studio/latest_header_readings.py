import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ocr_pipeline.reocr_ensemble import crop_view
from ocr_pipeline.w10_stock_header_views import VIEWS, pixel_hash, stock_recognizer
from ocr_pipeline.w10_v2_marker_views import marker_views
from ocr_pipeline.w10_v3_page import DATES, FIELDS, HEADING, center, label_parts, parse_value, valid_boxes
from ocr_pipeline.w10_v3_records import field_name, union
from ocr_pipeline.w10_v3_sites import site_blocks, site_lists
from ocr_pipeline.w10_scoped_guard import site_value
from ocr_pipeline.w10_v7_glyphs import shape_conflict
from ocr_pipeline.w10_v7_target import evaluate_context
from ocr_pipeline.w10_v6_target import evaluate

from .latest_vision import ROOT, digest, pages, read, write


VERSION = 'review-w10-targeted-20261220-v1'
MODEL_NAMES = ('PP-OCRv6_medium_rec', 'PP-OCRv4_server_rec_doc')
CONTEXT_VIEWS = ('context_original_2x', 'context_clahe_2x', 'context_binary_2x')


def request_key(source, page, field, kind, bbox):
    value = json.dumps([source, page, field, kind, [round(float(n), 2) for n in bbox]], separators=(',', ':'))
    return hashlib.sha256(value.encode('utf-8')).hexdigest()[:20]


def glyph_conflict(image, bbox, raw):
    if not raw.isdigit() or not 1 <= len(raw) <= 4:
        return None
    x1, y1, x2, y2 = map(int, bbox)
    crop = image[max(0, y1):min(image.shape[0], y2), max(0, x1):min(image.shape[1], x2)]
    if not crop.size:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cols = np.flatnonzero(np.sum(ink > 0, axis=0) >= max(2, round(.09 * ink.shape[0])))
    groups = [g for g in np.split(cols, np.flatnonzero(np.diff(cols) > 3) + 1) if len(g)]
    if len(groups) != len(raw):
        return None
    for i, (digit, group) in enumerate(zip(raw, groups, strict=True)):
        strip = ink[:, group[0]:group[-1]+1]
        contours, hierarchy = cv2.findContours(strip, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        holes = [c for j, c in enumerate(contours) if hierarchy[0, j, 3] >= 0 and cv2.contourArea(c) >= 5]
        centers = [(cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] / 2) / max(1, strip.shape[0]) for c in holes]
        if holes and (digit in '12357' or digit == '4' and any(y > .60 for y in centers) or digit == '6' and len(holes) > 1):
            return {'digit_index': i, 'ocr_digit': digit, 'hole_centers_y': centers,
                    'reason': 'digit_shape_has_unexpected_closed_area'}
    return None


def missing_region(entry, boxes, image, width, survey):
    label = entry['label_bbox']
    x, y = center(label)
    h = max(1, label[3] - label[1])
    choices = []
    for box in boxes:
        if box['bbox'] == label or label_parts(box['text'], survey) or HEADING.match(box['text']):
            continue
        a, b = center(box['bbox'])
        gap = box['bbox'][0] - label[2]
        if a > x and -.3*h <= gap <= 7*h and abs(b-y) <= .75*h:
            if not any(label_parts(other['text'], survey) and x < center(other['bbox'])[0] < a
                       and abs(center(other['bbox'])[1]-y) <= h for other in boxes):
                choices.append((max(0, gap), box['bbox'], box['text'], box.get('conf')))
        elif abs(a-x) <= max(h, (label[2]-label[0])/2) and 0 < b-y <= 2*h:
            choices.append((3*h + b-y, box['bbox'], box['text'], box.get('conf')))
    if choices:
        choices.sort(key=lambda c: c[0])
        if len(choices) == 1 or choices[1][0] - choices[0][0] > .5*h:
            _, box, raw, conf = choices[0]
            return box, raw, conf, 'unparsed_neighbor'
        return None
    right = min([width, label[2] + 5*h] + [b['bbox'][0] - 3 for b in boxes
                if label_parts(b['text'], survey) and b['bbox'][0] > label[2]
                and abs(center(b['bbox'])[1] - y) <= h])
    bounds = [int(label[2] + 3), max(0, int(label[1] - .15*h)), int(right),
              min(image.shape[0], int(label[3] + .15*h))]
    if bounds[2] - bounds[0] < h or bounds[3] - bounds[1] < 8:
        return None
    crop = image[bounds[1]:bounds[3], bounds[0]:bounds[2]]
    if not crop.size:
        return None
    from ocr_pipeline.ink import ink_evidence

    ink = ink_evidence(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), strict_frame_segments=True)
    if ink['meaningful_ink_pixels'] < 20:
        return None
    return bounds, '', None, 'ink_beside_missing_label_value'


def margin_region(image, panel_left, top, bottom, row_height):
    x1, x2 = max(12, int(panel_left - 3.1*row_height)), int(panel_left - 5)
    y1, y2 = max(0, int(top)), min(image.shape[0], int(bottom))
    if x2 <= x1 or y2 <= y1:
        return None
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    dark = (gray < 175).astype(np.uint8)
    faint = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 7)
    mask = cv2.bitwise_or(dark, (faint > 0).astype(np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    kept, removed = [], []
    h, w = gray.shape
    for i in range(1, count):
        x, y, cw, ch, area = map(int, stats[i])
        if area < 8:
            continue
        line = ((ch >= .70*h and cw < .38*w) or (cw >= .80*w and ch < .20*h)
                or (x + cw >= w-3 and ch > .45*h))
        (removed if line else kept).append([x, y, cw, ch, area])
    if not kept or sum(c[4] for c in kept) < 40:
        return None
    left = max(x1, int(panel_left - 1.9*row_height))
    return [left, y1, x2, y2], {'margin_bbox': [x1, y1, x2, y2], 'kept_components': kept,
           'removed_line_components': removed, 'ink_pixels': sum(c[4] for c in kept)}


def plan_page(source, name, family, codes, staged, reading, image, image_path):
    requests = {}

    def add(field, kind, bbox, label, raw, conf, reasons, evidence=None):
        if len(bbox or []) != 4 or len(label or []) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return
        key = request_key(source, name, field, kind, bbox)
        if key in requests:
            requests[key]['reasons'] = sorted(set(requests[key]['reasons'] + reasons))
            return
        requests[key] = {'request_id': key, 'source_id': source, 'page': name, 'survey': family, 'field': field,
                         'kind': kind, 'bbox': list(bbox), 'label_bbox': list(label), 'page_raw': raw,
                         'page_confidence': conf, 'reasons': sorted(set(reasons)), 'evidence': evidence,
                         'image': (Path(image_path).parent.name + '/' + Path(image_path).name),
                         'image_sha256': digest(image_path)}

    headers = [e for e in reading['entries'] if e['kind'] in ('page_header', 'table_header')]
    for entry in headers:
        field, raw, conf = entry['field'], str(entry.get('raw') or ''), entry.get('confidence')
        reasons = []
        if conf is not None and conf < .90:
            reasons.append('low_page_confidence')
        if field in DATES and entry['reason'] != 'explicit_date':
            reasons.append('nonexplicit_date')
        if field == 'SITE' and entry['reason'] in ('unique_verified_site_confusion',
                'unique_verified_site_abbreviation', 'unseen_site_literal'):
            reasons.append('site_reading_ambiguous')
        shape = glyph_conflict(image, entry['evidence_bbox'], raw.strip()) if field in ('OBS_CODE', 'TRANSECT') else None
        if shape:
            reasons.append('glyph_shape_conflict')
        if any(other is not entry and other['field'] == field and other['value'] != entry['value']
               and max(other['scope_bbox'][0], entry['scope_bbox'][0]) < min(other['scope_bbox'][2], entry['scope_bbox'][2])
               and max(other['scope_bbox'][1], entry['scope_bbox'][1]) < min(other['scope_bbox'][3], entry['scope_bbox'][3])
               for other in headers):
            reasons.append('conflicting_scopes')
        if reasons:
            add(field, 'header', entry['evidence_bbox'], entry['label_bbox'], raw, conf, reasons, shape)
    boxes = valid_boxes(staged['page'])
    for entry in reading['unresolved']:
        raw = entry.get('raw', '')
        if entry['reason'] == 'table_heading_requires_scoped_value':
            continue
        if raw:
            add(entry['field'], 'header', entry.get('evidence_bbox'), entry['label_bbox'], raw,
                entry.get('confidence'), ['malformed_or_ambiguous', entry['reason']])
        else:
            region = missing_region(entry, boxes, image, staged['width'], family)
            if region:
                box, raw, conf, why = region
                add(entry['field'], 'missing_header', box, entry['label_bbox'], raw, conf, ['missing_value', why])
    page_boxes = staged['page'].get('boxes', [])
    for cell in staged['cells']:
        field = field_name(cell.get('field'), family)
        if field not in FIELDS:
            continue
        raw = str(cell.get('raw') or '').strip()
        ink = cell.get('read_evidence', {}).get('image', {})
        if cell['state'] == 'unavailable' and ink.get('usable') and not ink.get('blank') and not ink.get('line_like'):
            box = cell['page_bbox']
            rh = box[3] - box[1]
            structure = staged['structures'].get(cell['table'], {})
            arrows = structure.get('arrows', {})
            offset = structure.get('crop', {}).get('offset', [0, 0])[1]
            decisions = [d for d in arrows.get('decisions', []) if d.get('row') == cell['row'] and d.get('col') == cell['col']]
            strokes = [r for r in arrows.get('runs', []) + arrows.get('rejected_runs', [])
                       if r.get('col') == cell['col'] and r['y2'] - r['y1'] >= 2.5*rh
                       and r['y1'] + offset <= (box[1]+box[3])/2 <= r['y2'] + offset]
            if ((box[2] - box[0]) > 8*rh or any(d.get('state') in ('arrow', 'unresolved_arrow') for d in decisions)
                    or strokes or int(ink.get('ink_pixels') or 0) < 20):
                continue
            add(field, 'cell_marker', box, box, raw, None, ['missing_cell_marker_with_ink'],
                {'table': cell['table'], 'panel': cell.get('panel'), 'row': cell['row'], 'col': cell['col']})
            continue
        if cell['state'] != 'read' or not raw:
            continue
        if field in DATES and sum(c.isdigit() for c in raw) < 4:
            continue
        if field in ('TRANSECT', 'OBS_CODE') and not re.fullmatch(r'[0-9A-ZØ./ -]{1,8}', raw, re.I):
            continue
        if field == 'SITE' and not re.fullmatch(r'[A-Z0-9]{2,8}', raw, re.I):
            continue
        ids = cell.get('read_evidence', {}).get('page_box_ids', [])
        source_boxes = [page_boxes[i] for i in ids if 0 <= i < len(page_boxes)]
        if not source_boxes:
            continue
        conf = min(float(b.get('conf') or 0) for b in source_boxes)
        bbox = union([b['bbox'] for b in source_boxes])
        value, why = parse_value(field, raw, codes=codes)
        reasons = []
        if conf < .90:
            reasons.append('low_page_confidence')
        if not value or field == 'TRANSECT' and (len(raw) > 3 or not raw.isdigit()):
            reasons.append('malformed_cell_marker')
        if field in DATES and why != 'explicit_date':
            reasons.append('nonexplicit_date')
        if field == 'SITE' and why != 'literal_site_code':
            reasons.append('site_reading_ambiguous')
        shape = glyph_conflict(image, bbox, raw) if field in ('OBS_CODE', 'TRANSECT') else None
        if shape:
            reasons.append('glyph_shape_conflict')
        if reasons:
            add(field, 'cell_marker', bbox, cell['page_bbox'], raw, conf, reasons,
                {'table': cell['table'], 'panel': cell.get('panel'), 'row': cell['row'], 'col': cell['col'],
                 'parse_reason': why, 'glyph': shape})
    blocks = site_blocks(staged, family, codes)
    for header in site_lists(staged, family, codes) if blocks else []:
        add('SITE', 'site_list', header['bbox'], header['label_bbox'], header['raw'], None,
            ['multiple_sites_require_scope'], {'values': header['values']})
    for block in blocks:
        marker = block.get('marker')
        if marker:
            value, _ = site_value(marker['text'], codes)
            if value != block['value'] or float(marker.get('conf') or 0) < .90:
                add('SITE', 'site_marker', marker['bbox'], block['header']['label_bbox'], marker['text'], marker.get('conf'),
                    ['unresolved_margin_site_marker'], {'table': block['table'], 'panel': block['panel'],
                                                       'block_index': block['block_index']})
        else:
            panel = next(p for p in staged['panels'] if p['table'] == block['table'] and p['panel'] == block['panel'])
            bounds = block['scope_bbox']
            found = margin_region(image, panel['bbox'][0], bounds[1], bounds[3], panel['row_height'])
            if found:
                box, evidence = found
                add('SITE', 'site_marker', box, block['header']['label_bbox'], '', None,
                    ['source_margin_ink_without_page_box'], {'table': block['table'], 'panel': block['panel'],
                                                             'block_index': block['block_index'],
                                                             'scope_bbox': bounds, **evidence})
    return sorted(requests.values(), key=lambda r: (r['bbox'][1], r['bbox'][0], r['kind']))


def context_views(image, bounds):
    x1, y1, x2, y2 = map(int, bounds)
    crop = image[max(0, y1):min(image.shape[0], y2), max(0, x1):min(image.shape[1], x2)]
    if not crop.size:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2, tileGridSize=(4, 4)).apply(gray)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 9)
    views = (crop, cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR), cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))
    return [(None, name, cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
            for name, view in zip(CONTEXT_VIEWS, views, strict=True)]


def recognize_requests(requests, images, recognizers, context=False):
    results = [{k: r[k] for k in ('request_id', 'source_id', 'page', 'field', 'kind', 'bbox')} | {'models': [[], []]}
               for r in requests]
    tasks = []
    for i, request in enumerate(requests):
        image = images[request['page']]
        bbox = request['bbox']
        if context:
            views = context_views(image, request['crop_bbox'])
        else:
            box = [math.floor(bbox[0]), math.floor(bbox[1]), math.ceil(bbox[2]), math.ceil(bbox[3])]
            views = [(None, name, crop_view(image, box, name)) for name in VIEWS]
            if request['kind'] == 'site_marker':
                views += marker_views(image, box)
        for orientation, view, crop in views:
            if crop is not None:
                tasks.append((i, orientation, view, pixel_hash(crop), crop))
    for mi, (recognize, _) in enumerate(recognizers):
        values = recognize([t[4] for t in tasks]) if tasks else []
        for (i, orientation, view, sha, _), value in zip(tasks, values, strict=True):
            results[i]['models'][mi].append({'orientation': orientation, 'view': view, 'pixel_sha256': sha, **value})
    return results


def context_plan(requests, decisions, readings, images, codes):
    selected = {}
    for request in requests:
        decision = decisions[request['request_id']]
        if request['kind'] not in ('header', 'missing_header') or decision['v3_proposal']['value']:
            continue
        page_value, _ = parse_value(request['field'], request.get('page_raw'), codes=codes)
        if not page_value and not any(decision['v3_votes']):
            continue
        key = (request['page'], request['field'], tuple(request['label_bbox']))
        selected[key] = {**request, 'context_reasons': ['first_read_unresolved'], 'prior_request_id': request['request_id']}
    for page, reading in readings.items():
        for entry in reading['entries']:
            if entry['field'] not in ('TRANSECT', 'OBS_CODE') or entry['kind'] not in ('page_header', 'table_header'):
                continue
            shape = shape_conflict(images[page], entry['evidence_bbox'], entry['value'])
            if not shape:
                continue
            key = page, entry['field'], tuple(entry['label_bbox'])
            if key in selected:
                selected[key]['context_reasons'].append('digit_shape_conflict')
                selected[key]['shape_evidence'] = shape
            else:
                bbox = entry['evidence_bbox']
                source, family = next((r['source_id'], r['survey']) for r in requests if r['page'] == page) if any(
                    r['page'] == page for r in requests) else ('document', '')
                selected[key] = {'request_id': request_key(source, page, entry['field'], 'header', bbox),
                    'source_id': source, 'page': page, 'survey': family, 'field': entry['field'], 'kind': 'header',
                    'bbox': bbox, 'label_bbox': entry['label_bbox'], 'page_raw': entry.get('raw', ''),
                    'page_confidence': entry.get('confidence'), 'reasons': ['glyph_shape_conflict'], 'evidence': shape,
                    'context_reasons': ['digit_shape_conflict'], 'shape_evidence': shape, 'prior_request_id': None}
    items = []
    for request in selected.values():
        x1, y1, x2, y2 = request['bbox']
        h = max(1, y2-y1)
        request['crop_bbox'] = [max(0, int(x1-.35*h)), max(0, int(y1-.20*h)), int(x2+.35*h), int(y2+.20*h)]
        request['reasons'] = sorted(set(request['reasons'] + request['context_reasons']))
        items.append(request)
    return sorted(items, key=lambda r: (r['page'], r['bbox'][1], r['bbox'][0]))


def model_identity():
    result = {}
    for name in MODEL_NAMES:
        directory = Path.home() / '.paddlex/official_models' / name
        files = {p.name: digest(p) for p in sorted(directory.glob('inference.*')) if p.is_file()}
        if not {'inference.json', 'inference.pdiparams', 'inference.yml'} <= set(files):
            raise ValueError(f'The local header reader is incomplete: {name}')
        result[name] = files
    return result


def read_targeted(run: Path, family: str, staged_by_page: dict, readings_by_page: dict):
    run = Path(run)
    folder = run / 'w10_latest'
    vocabulary = read(folder / 'site_vocabulary.json')['vocabulary']
    codes = set(vocabulary.get(family, ()))
    source = read(run / 'pdf_identity.json')['pdf_sha256'] if (run / 'pdf_identity.json').is_file() else 'document'
    inputs = [folder / 'site_vocabulary.json', folder / 'qwen_readings.json']
    for page in pages(run):
        inputs.extend((page / 'page.png', page / 'page_ocr.json', page / 'orientation.json'))
        for table in sorted(page.glob('table_*')):
            inputs.extend(table / name for name in ('crop.json', 'grid_arrows.json', 'arrows.json'))
    corrected = run / 'latest_w8'
    if corrected.is_dir():
        inputs.append(corrected / 'receipt.json')
        for table in sorted(corrected.glob('page_*/table_*')):
            inputs.extend(table / name for name in ('crop.json', 'grid_arrows.json', 'arrows.json', 'physical_cells.jsonl'))
    identity = {'version': VERSION, 'family': family, 'source': source,
                'inputs': {str(p.relative_to(run)): digest(p) for p in inputs},
                'code': {str(p.relative_to(ROOT)): digest(p) for p in (Path(__file__).resolve(),
                    ROOT / 'ocr_pipeline/w10_v5_target.py', ROOT / 'ocr_pipeline/w10_v6_target.py',
                    ROOT / 'ocr_pipeline/w10_v7_target.py',
                    ROOT / 'ocr_pipeline/w10_v7_glyphs.py', ROOT / 'ocr_pipeline/w10_stock_header_views.py',
                    ROOT / 'ocr_pipeline/reocr_ensemble.py', ROOT / 'ocr_pipeline/w10_v2_marker_views.py')},
                'models': model_identity()}
    receipt_path = folder / 'targeted_receipt.json'
    decisions_path = folder / 'target_decisions.json'
    if receipt_path.is_file():
        receipt = read(receipt_path)
        if (receipt.get('identity') != identity or not decisions_path.is_file()
                or any(digest(folder / name) != sha for name, sha in receipt['outputs_sha256'].items())):
            raise ValueError('Targeted header cache differs from the current inputs')
        return read(decisions_path)
    if decisions_path.exists():
        raise ValueError('Incomplete targeted header output exists')
    images, requests = {}, []
    for page in pages(run):
        image_path = page / 'page.png'
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f'Header source image is unreadable: {image_path}')
        images[page.name] = image
        items = plan_page(source, page.name, family, codes, staged_by_page[page.name],
                          readings_by_page[page.name], image, image_path)
        if len(items) > 160:
            raise ValueError(f'Too many ambiguous headers on {page.name} for the bounded reader')
        requests.extend(items)
    recognizers = [stock_recognizer(name) for name in MODEL_NAMES] if requests or any(readings_by_page.values()) else []
    raw = recognize_requests(requests, images, recognizers)
    decisions = {r['request_id']: evaluate(r, value, codes) for r, value in zip(requests, raw, strict=True)}
    extra = context_plan(requests, decisions, readings_by_page, images, codes)
    if any(n > 40 for n in Counter(r['page'] for r in extra).values()):
        raise ValueError('Too many unresolved header contexts on one page')
    extra_raw = recognize_requests(extra, images, recognizers, context=True)
    extra_decisions = {}
    for request, value in zip(extra, extra_raw, strict=True):
        prior = decisions.get(request.get('prior_request_id'))
        extra_decisions[request['request_id']] = evaluate_context(request, value, codes, prior)
    all_by_id = {r['request_id']: {'request': r, 'decision': decisions[r['request_id']]} for r in requests}
    for request in extra:
        all_by_id[request['request_id']] = {'request': request, 'decision': extra_decisions[request['request_id']]}
    result = {page: [] for page in staged_by_page}
    for value in all_by_id.values():
        result[value['request']['page']].append(value)
    with tempfile.TemporaryDirectory(prefix='header-read-', dir=run) as temporary:
        scratch = Path(temporary)
        for name, value in (('target_requests.json', requests), ('target_reads.json', raw),
                            ('context_requests.json', extra), ('context_reads.json', extra_raw),
                            ('target_decisions.json', result)):
            write(scratch / name, value)
        receipt = {'status': 'complete', 'identity': identity, 'requests': len(requests), 'contexts': len(extra),
                   'model_receipts': [model for _, model in recognizers], 'device': 'cpu', 'reference_data_read': False,
                   'outputs_sha256': {p.name: digest(p) for p in scratch.iterdir()}}
        for path in scratch.iterdir():
            path.replace(folder / path.name)
        write(receipt_path, receipt)
    return result
