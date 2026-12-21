import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from PIL import Image
from openpyxl.utils import get_column_letter

NULL_MARKS = {'', '-', '.', ',', '–', '—', '−'}
CELL = re.compile(r'p(\d+)_table_(\d+)_r(\d+)_c(\d+)\Z')
KEY = re.compile(r'(0|[1-9]\d*):(0|[1-9]\d*)\Z')
NUMBER = re.compile(r'-?(?:0|[1-9]\d*)(?:\.\d+)?\Z')
MEASUREMENT = re.compile(r'([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:mg|kg|g|mm|cm|m)\Z', re.IGNORECASE)
METADATA = {'YEAR', 'MONTH', 'DATE', 'SITE', 'OBS_CODE', 'ENTERED_BY', 'CHECKED_BY', 'VIS',
            'VISIBILITY', 'INVESTIGATOR', 'OBSERVER', 'SORTED_BY', 'DATE_SORTED', 'DATE_COLLECTED'}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def token_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                                     sort_keys=True).encode('utf-8')).hexdigest()


def pixel_sha(image):
    rgb = image.convert('RGB')
    return hashlib.sha256(f'RGB:{rgb.width}:{rgb.height}:'.encode('ascii') + rgb.tobytes()).hexdigest()


def is_null(value):
    return str(value if value is not None else '').strip() in NULL_MARKS


def source_split(pdf_sha, pages):
    return {'split': 'unassigned', 'protected': True, 'source_splits': [],
            'protected_page_matches': [], 'split_manifest_sha256': None}


def valid_box(box):
    return (isinstance(box, (tuple, list)) and len(box) == 4
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
            and box[2] > box[0] and box[3] > box[1])


def format_only(before, after):
    a, b = str(before).strip(), str(after).strip()
    if a.casefold() == b.casefold():
        return True
    if NUMBER.fullmatch(a) and NUMBER.fullmatch(b):
        try:
            return Decimal(a) == Decimal(b)
        except InvalidOperation:
            return False
    return False


def unit_removed(readings, value):
    text = str(value).strip()
    if not NUMBER.fullmatch(text):
        return False
    for reading in readings:
        match = MEASUREMENT.fullmatch(str(reading or '').strip())
        if match:
            try:
                if Decimal(match.group(1)) == Decimal(text):
                    return True
            except InvalidOperation:
                pass
    return False


def view_root(run):
    run = Path(run)
    return run / 'latest_w8' if (run / 'latest_w8/page_0').is_dir() else run


def read_table(view, page, table):
    folder = view / f'page_{page}' / table
    try:
        grid = json.loads((folder / 'grid.json').read_text(encoding='utf-8-sig'))
        crop = json.loads((folder / 'crop.json').read_text(encoding='utf-8-sig'))
        offset = crop.get('offset') or (crop.get('bbox') or [])[:2]
        if len(offset) != 2 or not all(isinstance(v, (int, float)) for v in offset):
            return None
        positions = {}
        for cell in grid['cells']:
            row, col = cell['row'], cell['col']
            box = cell.get('bbox')
            if (row, col) in positions:
                return None
            if not valid_box(box):
                continue
            positions[row, col] = [box[0] + offset[0], box[1] + offset[1],
                                   box[2] + offset[0], box[3] + offset[1]]
        return {'header': grid.get('header_row'), 'columns': grid.get('n_cols'), 'positions': positions}
    except (OSError, ValueError, TypeError, KeyError):
        return None


def nearest_line(ink, axis, coordinate, start, end):
    height, width = ink.shape
    limit = height if axis == 0 else width
    length = width if axis == 0 else height
    start, end = max(0, round(start)), min(length, round(end))
    if end - start < 12:
        return None
    center = round(coordinate)
    low, high = max(0, center - 8), min(limit, center + 9)
    if high <= low:
        return None
    scores = ((ink[low:high, start:end] < 160).mean(axis=1) if axis == 0
              else (ink[start:end, low:high] < 160).mean(axis=0))
    hits = [low + i for i, score in enumerate(scores) if score >= .60]
    if not hits:
        return None
    runs = []
    for hit in hits:
        if runs and hit == runs[-1][-1] + 1:
            runs[-1].append(hit)
        else:
            runs.append([hit])
    centers = [round((run[0] + run[-1]) / 2) for run in runs]
    return min(centers, key=lambda value: (abs(value - coordinate), value))


def row_bounds(ink, boxes):
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if any(abs(b[1] - y1) > 4 or abs(b[3] - y2) > 4 for b in boxes):
        return None
    top = nearest_line(ink, 0, y1, x1, x2)
    bottom = nearest_line(ink, 0, y2, x1, x2)
    left = nearest_line(ink, 1, x1, y1 + 4, y2 - 4)
    right = nearest_line(ink, 1, x2, y1 + 4, y2 - 4)
    snapped = [left if left is not None else round(x1), top if top is not None else round(y1),
               right if right is not None else round(x2), bottom if bottom is not None else round(y2)]
    a, b, c, d = snapped
    if not (0 <= a < c <= ink.shape[1] and 0 <= b < d <= ink.shape[0]) or d - b < 10:
        return None
    confirmed = None not in (left, top, right, bottom)
    if d - b > 14 and (ink[b + 7:d - 6, a:c] < 160).mean(axis=1).max() >= .60:
        confirmed = False
    return snapped, confirmed


def cell_ink(ink, box):
    x1, y1, x2, y2 = map(round, box)
    dx, dy = max(3, round((x2 - x1) * .12)), max(3, round((y2 - y1) * .15))
    if x2 - x1 <= 2 * dx or y2 - y1 <= 2 * dy:
        return False
    area = ink[y1 + dy:y2 - dy, x1 + dx:x2 - dx]
    if not area.size:
        return False
    dark = int((area < 160).sum())
    return dark >= 12 and dark / area.size < .40


def row_geometry(identifier, cells, table):
    match = CELL.fullmatch(identifier)
    if not match or not table:
        return None
    page, table_num, row, col = map(int, match.groups())
    header, columns = table.get('header'), table.get('columns')
    if (not isinstance(header, int) or not isinstance(columns, int) or row <= header
            or columns < 2 or not 0 <= col < columns):
        return None
    boxes = []
    for index in range(columns):
        key = f'p{page}_table_{table_num}_r{row}_c{index}'
        cell, saved = cells.get(key), table['positions'].get((row, index))
        if (not isinstance(cell, dict) or not valid_box(cell.get('box')) or not saved
                or any(abs(a - b) > 2 for a, b in zip(cell['box'], saved))
                or cell.get('sharedHeader')):
            return None
        boxes.append(cell['box'])
    ordered = sorted(boxes, key=lambda box: box[0])
    if any(abs(a[2] - b[0]) > 3 for a, b in zip(ordered, ordered[1:])):
        return None
    return boxes


def source_links(key, doc):
    cells = doc.get('cells', {})
    return [{'id': identifier, 'page': cells[identifier].get('page'), 'bbox': cells[identifier].get('box')}
            for identifier in doc.get('links', {}).get(key, []) if identifier in cells]


def target_reasons(key, field, original, value, identifier, cell, doc, geometry, ink):
    reasons = []
    if is_null(value):
        reasons.append('blank_or_null')
    if value != value.strip() or format_only(original, value):
        reasons.append('formatted_output')
    raw_review = cell.get('w8Review') or {}
    raw_readings = [original, cell.get('text'), cell.get('currentText'), raw_review.get('raw')]
    raw_readings.extend(stage.get('value') for stage in cell.get('stages', []) if isinstance(stage, dict))
    if unit_removed(raw_readings, value):
        reasons.append('unit_removed_or_formatted')
    if field.upper() in METADATA:
        reasons.append('metadata_or_inferred')
    row = int(key.split(':')[0])
    sources = doc.get('rowSources', [])
    source = sources[row] if row < len(sources) and isinstance(sources[row], dict) else {}
    expansion = source.get('expansion') or {}
    if isinstance(expansion, dict) and expansion:
        expanded_fields = set(re.split(r'[^A-Z0-9_]+', str(expansion.get('field') or '').upper()))
        if field.upper() in expanded_fields:
            reasons.append('expanded_or_inferred')
    events = doc.get('history', {}).get(key, [])
    if any(isinstance(event, dict) and (event.get('name') in ('Date component', 'Panel heading')
           or 'derived from' in str(event.get('detail') or '').casefold()) for event in events):
        reasons.append('expanded_or_inferred')
    if not identifier or not cell:
        reasons.append('unlinked_or_ambiguous')
        return reasons
    if (doc.get('propagation', {}).get(key) or cell.get('propagation')
            or any('arrow' in str(stage.get('name', '')).casefold()
                   or 'copied from' in str(stage.get('detail', '')).casefold()
                   for stage in cell.get('stages', []) if isinstance(stage, dict))):
        reasons.append('arrow_or_copied')
    if cell.get('sharedHeader') or len(cell.get('targets', [])) != 1 or key not in cell.get('targets', []):
        reasons.append('shared_or_ambiguous_source')
    scan = doc.get('sourceTruth', {}).get(identifier)
    if scan:
        if scan.get('annotationState') == 'arrow' or scan.get('basis') == 'scan_repeat':
            reasons.append('arrow_or_copied')
        elif scan.get('annotationState') != 'text':
            reasons.append('printed_or_nonliteral_source')
        if not scan.get('valueField') or scan['valueField'].upper() != field.upper():
            reasons.append('source_field_mismatch')
        if scan.get('value') != value:
            reasons.append('scan_reference_disagrees')
    if not geometry:
        reasons.append('row_geometry_unverified')
    if ink is None or not valid_box(cell.get('box')) or not cell_ink(ink, cell['box']):
        reasons.append('no_supported_ink')
    return list(dict.fromkeys(reasons))


def save_crop(directory, relative, image, box):
    target = directory / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    cropped = image.crop(tuple(map(round, box))).convert('RGB')
    cropped.save(target, format='PNG')
    return file_sha(target), pixel_sha(cropped), list(cropped.size)


def build_candidates(item, doc, edits, excluded_rows, directory):
    directory = Path(directory)
    headers, rows = doc.get('headers', []), doc.get('rows', [])
    excluded = set(excluded_rows)
    if not isinstance(edits, dict):
        raise ValueError('Edits must be a mapping')
    try:
        pdf_sha = file_sha(item['pdf'])
    except (OSError, KeyError, TypeError):
        pdf_sha = None
    split = source_split(pdf_sha, doc.get('pages', []))
    view = view_root(item['run'])
    tables, pages, groups = {}, {}, {}

    def page_image(page):
        if page not in pages:
            image = ink = None
            try:
                expected = doc['pages'][page]['imageDigest']
                path = view / f'page_{page}/page.png'
                if expected and file_sha(path) == expected:
                    with Image.open(path) as source:
                        image = source.convert('RGB')
                    ink = np.asarray(image.convert('L'))
            except (OSError, IndexError, KeyError, TypeError):
                pass
            pages[page] = image, ink
        return pages[page]

    for key, value in sorted(edits.items()):
        match = KEY.fullmatch(key) if isinstance(key, str) else None
        if not match or not isinstance(value, str):
            raise ValueError('Edits must use row:column keys and string values')
        row, col = map(int, match.groups())
        if row >= len(rows) or col >= len(headers) or col >= len(rows[row]):
            raise ValueError('Edit outside the worksheet')
        original = str(rows[row][col] if rows[row][col] is not None else '')
        if row in excluded or value == original:
            continue
        field = str(headers[col])
        links = doc.get('links', {}).get(key, [])
        identifier = links[0] if len(links) == 1 else None
        cell = doc.get('cells', {}).get(identifier, {}) if identifier else {}
        parsed = CELL.fullmatch(identifier or '')
        geometry = image = ink = None
        row_key = None
        if parsed:
            page, table_num, grid_row, grid_col = map(int, parsed.groups())
            table_name = f'table_{table_num}'
            if (cell.get('page'), cell.get('table'), cell.get('row'), cell.get('col')) == (page, table_name, grid_row, grid_col):
                image, ink = page_image(page)
                table_key = page, table_name
                if table_key not in tables:
                    tables[table_key] = read_table(view, page, table_name)
                boxes = row_geometry(identifier, doc.get('cells', {}), tables[table_key])
                if boxes and ink is not None:
                    geometry = row_bounds(ink, boxes)
                    if geometry and pdf_sha:
                        row_key = [pdf_sha, f'page_{page}', table_name, str(grid_row)]
                    if geometry and valid_box(cell.get('box')):
                        a, b, c, d = geometry[0]
                        x, y, z, w = cell['box']
                        if not (a - 3 <= x < z <= c + 3 and b - 3 <= y < w <= d + 3):
                            geometry = row_key = None
        reasons = target_reasons(key, field, original, value, identifier, cell, doc, geometry, ink)
        if not pdf_sha:
            reasons.append('pdf_identity_unavailable')
        if not row_key:
            reasons.append('physical_row_unverified')
        if geometry and not geometry[1]:
            reasons.append('row_bounds_unconfirmed')
        role = 'output_only' if reasons else 'literal_candidate'
        selected_ocr = ({'value': cell.get('text'), 'confidence': cell.get('confidence')}
                        if cell else None)
        ocr_readings = [dict(stage) for stage in cell.get('stages', []) if isinstance(stage, dict)
                        and (stage.get('name', '').startswith('Page OCR')
                             or stage.get('name') in ('Cell reread', 'Grid selection'))]
        target = {'key': key, 'row': row, 'column': col, 'field': field, 'original': original,
                  'worksheet_address': f'{get_column_letter(col + 1)}{row + 2}',
                  'value': value, 'role': role, 'reasons': list(dict.fromkeys(reasons)),
                  'source_cell_id': identifier, 'bbox': cell.get('box') if cell else None,
                  'selected_ocr': selected_ocr, 'ocr_readings': ocr_readings,
                  'current_source_reading': cell.get('currentText') if cell else None,
                  'source_links': source_links(key, doc), 'crop': None, 'crop_sha256': None,
                  'label_text': value if role == 'literal_candidate' else None,
                  'target_source': 'human_review_edit', 'literal_status': 'unverified',
                  'source_evidence': ('manual_scan' if identifier in doc.get('sourceTruth', {})
                                      else 'unverified_ink' if geometry else 'unverified')}
        if row_key:
            box = geometry[0]
            physical_id = token_sha([pdf_sha, page, box])
            group_key = 'physical:' + physical_id
        else:
            box, physical_id = None, None
            group_key = 'output:' + str(row)
        if group_key not in groups:
            groups[group_key] = {'row_key': row_key, 'physical_id': physical_id, 'box': box,
                                 'image': image if row_key else None, 'targets': [], 'source_rows': []}
        group = groups[group_key]
        if row_key and row_key not in group['source_rows']:
            group['source_rows'].append(row_key)
        group['targets'].append(target)

    result = []
    for group_key, group in sorted(groups.items()):
        targets = group['targets']
        for index, target in enumerate(targets):
            box = target['bbox']
            if not valid_box(box):
                continue
            for other in targets[:index]:
                other_box = other['bbox']
                if (valid_box(other_box) and min(box[2], other_box[2]) > max(box[0], other_box[0])
                        and min(box[3], other_box[3]) > max(box[1], other_box[1])):
                    for duplicate in (target, other):
                        duplicate['role'], duplicate['label_text'] = 'output_only', None
                        if 'duplicate_physical_cell' not in duplicate['reasons']:
                            duplicate['reasons'].append('duplicate_physical_cell')
        record_id = group['physical_id'] or token_sha([pdf_sha, doc.get('id'), group_key])
        image_path = image_sha = image_pixel_sha = dimensions = None
        if group['image'] is not None and group['box']:
            image_path = f'images/{record_id}.png'
            image_sha, image_pixel_sha, dimensions = save_crop(directory, image_path, group['image'], group['box'])
            for target in targets:
                if valid_box(target['bbox']):
                    crop = f'cells/{record_id}_{token_sha(target["key"])[:12]}.png'
                    crop_sha, _, _ = save_crop(directory, crop, group['image'], target['bbox'])
                    target.update(crop=crop, crop_sha256=crop_sha)
        result.append({'schema_version': 1, 'id': record_id, 'dataset_role': 'reviewer_human_correction',
                       'status': 'pending_review' if any(t['role'] == 'literal_candidate' for t in targets) else 'output_only',
                       'training_allowed': False, 'text': None, 'label_text': None, 'complete_row_transcript': None,
                       'document_id': doc.get('id', item.get('id')), 'pipeline_version': item.get('pipeline_version'),
                       'family': item.get('family'), 'source_id': item.get('source_id') or
                       Path(item.get('name') or 'document.pdf').name,
                       'synthetic': bool(item.get('synthetic')), 'pdf_sha256': pdf_sha,
                       'physical_row_id': group['physical_id'], 'physical_row_key': group['row_key'],
                       'source_rows': group['source_rows'], 'physical_bbox': group['box'],
                       'page': group['row_key'][1] if group['row_key'] else None,
                       'table': group['row_key'][2] if group['row_key'] else None,
                       'physical_row': group['row_key'][3] if group['row_key'] else None,
                       'panel': group['row_key'][2] if group['row_key'] else None,
                       'page_image_sha256': doc['pages'][int(group['row_key'][1][5:])]['imageDigest'] if group['row_key'] else None,
                       'image': image_path, 'image_sha256': image_sha, 'image_pixel_sha256': image_pixel_sha,
                       'image_width_height': dimensions, 'target_cells': targets, **split})
    return result
