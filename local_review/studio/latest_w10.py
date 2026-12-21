import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd

from ocr_pipeline.survey_records import grid_names, metadata_table_fields
from ocr_pipeline.ink import ink_evidence
from ocr_pipeline.w8_hard.hard_rules import _compact_strict_dates, _one_glyph_slash_dates
from ocr_pipeline.w8_rows.layout import panel_columns
from ocr_pipeline.w10_header_geometry import column_field
from ocr_pipeline.w10_native_replay import as_dict, field_text
from ocr_pipeline.w10_v3_page import FIELDS, center, inside, parse_value, read_page, scope_headers
from ocr_pipeline.w10_v3_records import group_panels, record_units, direction_headings, logical_headings, improved_delivery
from ocr_pipeline.w10_v3_legacy import extract_page
from ocr_pipeline.w10_v6_target import supplement_headers, targeted_improved
from ocr_pipeline.w10_v10_guard import guard_reading, hard_shape_conflict
from ocr_pipeline.w10_v11_merge import merge_reading, sibling_codes
from ocr_pipeline.w10_v11_horizontal import scope_ambiguities
from ocr_pipeline.w10_v5_target import target_direct
from ocr_pipeline.w10_v3_runs import metadata_runs, repair_unit

from .latest_w10_qwen import encoded, infer_page, model_identity, source_candidates, write_json, write_lines
from .survey_catalog import PROFILE_DIR, identity_key


SITE_HISTORY = PROFILE_DIR / 'sites.json'
VERSION = 'w10_v11_v13_qwen_v1'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            result.update(block)
    return result.hexdigest()


def page_dirs(run):
    pages = [p for p in Path(run).glob('page_*') if p.is_dir() and re.fullmatch(r'page_\d+', p.name)]
    return sorted(pages, key=lambda p: int(p.name[5:]))


def current_pdf_hash(run):
    run = Path(run)
    identity = run / 'pdf_identity.json'
    if identity.is_file():
        value = read_json(identity).get('pdf_sha256', '')
        if not re.fullmatch(r'[0-9a-fA-F]{64}', value):
            raise ValueError('Invalid source PDF identity')
        return value.lower()
    for path in (run / 'input.pdf', run.parent / 'input.pdf'):
        if path.is_file():
            return digest(path)
    return None


def site_vocabulary(run):
    pdf_sha = current_pdf_hash(run)
    if not pdf_sha:
        return {}, {'reason': 'no_verified_pdf_identity_or_history', 'pdf_sha256': pdf_sha}
    history = read_json(SITE_HISTORY)
    if history.get('format') != 1:
        raise ValueError('The site vocabulary resource is invalid.')
    guarded = identity_key(pdf_sha) in history['guard_ids']
    vocab = history['independent'] if guarded else history['vocabulary']
    return {family: list(codes) for family, codes in vocab.items()}, {
        'reason': 'independent_sites_for_known_input' if guarded else 'frozen_aggregate_site_vocabulary',
        'pdf_sha256': pdf_sha, 'history_sha256': digest(SITE_HISTORY)}


def stage_page(pdir, family, codes, table_dir=None):
    page = read_json(pdir / 'page_ocr.json')
    orientation = read_json(pdir / 'orientation.json')
    width, height = orientation['width'], orientation['height']
    cells, structures, physical = [], {}, []
    image = None
    for table in sorted((table_dir or pdir).glob('table_*')):
        crop_path = table / 'crop.json'
        grid_path = table / 'grid_arrows.json'
        if not grid_path.is_file():
            grid_path = table / 'grid.json'
        if not crop_path.is_file() or not grid_path.is_file():
            raise ValueError(f'Incomplete table geometry in {table}')
        crop, grid = read_json(crop_path), read_json(grid_path)
        if metadata_table_fields(grid):
            continue
        offset = crop.get('offset', crop['bbox'][:2])
        names, grid_cells = grid_names(grid)
        panel_for = {col: panel for panel, cols in enumerate(panel_columns(grid)) for col in cols}
        structures[table.name] = {'crop': crop, 'arrows': read_json(table / 'arrows.json')
                                  if (table / 'arrows.json').is_file() else {'runs': [], 'rejected_runs': []},
                                  'header_cells': {(c['row'], c['col']): c for c in grid.get('cells', [])
                                                   if c['row'] <= grid.get('header_row', 0)}}
        physical_path = table / 'physical_cells.jsonl'
        if table_dir is not None:
            if not physical_path.is_file():
                raise ValueError(f'W8 physical cell evidence is missing: {table}')
            physical_cells = [json.loads(line) for line in physical_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            physical_rows = set()
            for c in physical_cells:
                if c['table'] != table.name:
                    raise ValueError('W8 physical cell belongs to another table')
                row, col = int(c['row']), int(c['col'])
                if (row, col) not in grid_cells:
                    raise ValueError('W8 physical cell has no matching grid slot')
                heading = str(grid_cells.get((grid.get('header_row', 0), col), {}).get('text') or '')
                field = column_field(heading, family) or names.get(col, '')
                final = c.get('stages', {}).get('final') or {}
                state = final.get('state')
                value = final.get('value') or '' if final.get('present') else ''
                state = 'read' if state == 'direct' and value else 'arrow' if state == 'arrow' else (
                        'blank' if state == 'blank' else 'unavailable')
                cells.append({**c, 'field': field, 'raw': str(c.get('raw') or ''), 'value': value,
                              'value_present': bool(final.get('present')) and state != 'unavailable',
                              'state': state})
                physical_rows.add(row)
            physical.extend({'_table': table.name, '_row': r} for r in sorted(physical_rows))
            continue
        for c in grid.get('cells', []):
            row, col = int(c['row']), int(c['col'])
            if row <= grid.get('header_row', 0) or len(c.get('bbox') or []) != 4:
                continue
            b = c['bbox']
            bounds = [b[0]+offset[0], b[1]+offset[1], b[2]+offset[0], b[3]+offset[1]]
            ids = [i for i, box in enumerate(page.get('boxes', [])) if len(box.get('bbox') or []) == 4
                   and bounds[0] <= center(box['bbox'])[0] < bounds[2] and bounds[1] <= center(box['bbox'])[1] < bounds[3]]
            raw = str(c.get('text') or '').strip()
            from_page = str(c.get('text_page') or '').strip()
            heading = str(grid_cells.get((grid.get('header_row', 0), col), {}).get('text') or '')
            field = column_field(heading, family) or names.get(col, '')
            evidence = {'page_box_ids': ids}
            if field in FIELDS:
                if image is None:
                    image = cv2.imread(str(pdir / 'page.png'))
                    if image is None:
                        raise ValueError(f'Cannot read W10 source image {pdir}')
                x1, y1, x2, y2 = map(int, bounds)
                crop_image = image[max(0, y1):min(image.shape[0], y2), max(0, x1):min(image.shape[1], x2)]
                usable = bool(crop_image.size and min(crop_image.shape[:2]) >= 8)
                ink = ink_evidence(cv2.cvtColor(crop_image, cv2.COLOR_BGR2GRAY), strict_frame_segments=True) if usable else {}
                evidence['image'] = {'usable': usable, 'blank': ink.get('empty_candidate', True),
                                     'line_like': False, 'ink_pixels': ink.get('meaningful_ink_pixels', 0), **ink}
            cells.append({'table': table.name, 'panel': panel_for.get(col), 'row': row, 'col': col, 'field': field,
                          'page_bbox': bounds, 'raw': raw, 'value': raw, 'value_present': bool(raw),
                          'state': 'read' if raw else 'unavailable', 'source': 'page_ocr' if from_page else 'table_ocr',
                          'read_evidence': evidence, 'ink': c.get('ink')})
            physical.append({'_table': table.name, '_row': row})
    panels = group_panels(cells, width, height, family)
    directions = direction_headings(cells, page, panels, family)
    logical = logical_headings(page, panels, family, codes)
    units = record_units(cells, physical, panels, family, directions, logical)
    return {'page': page, 'width': width, 'height': height, 'cells': cells, 'panels': panels,
            'directions': directions, 'logical': logical, 'units': units, 'structures': structures}


def stage_all(run, family, vocab, corrected=False):
    run = Path(run)
    if corrected and not (run / 'latest_w8/receipt.json').is_file():
        raise ValueError('W10 requires the completed latest W8 receipt')
    codes = set(vocab.get(family, ()))
    pages = page_dirs(run)
    if corrected and any(not (run / 'latest_w8' / p.name).is_dir() for p in pages):
        raise ValueError('W10 is missing corrected W8 page geometry')
    return {p.name: stage_page(p, family, codes, run / 'latest_w8' / p.name if corrected else None) for p in pages}


def stage_binding(run):
    run = Path(run)
    paths = [run / 'latest_w8/receipt.json']
    for p in page_dirs(run):
        paths.extend(p / name for name in ('page.png', 'page_ocr.json', 'orientation.json'))
        for table in sorted((run / 'latest_w8' / p.name).glob('table_*')):
            paths.extend(table / name for name in ('crop.json', 'grid_arrows.json', 'arrows.json', 'physical_cells.jsonl'))
    return {path.relative_to(run).as_posix(): digest(path) for path in paths}


def inline_date_proofs(run):
    trace = Path(run) / 'latest_w8/trace.json'
    proofs = {}
    for stage in read_json(trace):
        if stage['stage'] != 'current':
            continue
        for change in stage['changes'].get('hard', []):
            for rule in change.get('hard_rules', []):
                if rule.get('rule') != 'verified_inline_row_index_unique_calendar_date':
                    continue
                identity, evidence = rule['id'], rule.get('evidence') or {}
                prefix, suffix = str(evidence.get('prefix') or ''), str(evidence.get('suffix') or '')
                raw, value = str(rule.get('raw') or ''), str(rule.get('after') or '')
                method = evidence.get('method')
                if method == 'two_ocr_1_glyphs_as_date_separators':
                    candidates = _one_glyph_slash_dates(suffix)
                elif method == 'unique_compact_month_day_two_digit_year':
                    candidates = _compact_strict_dates(suffix)
                else:
                    parsed, reason = parse_value(identity['column'], suffix)
                    candidates = {parsed} if reason == 'explicit_date' else set()
                parsed, reason = parse_value(identity['column'], value)
                if (not evidence.get('layout', {}).get('verified') or prefix != str(identity['row'])
                        or re.sub(r'\s+', '', raw) != prefix + re.sub(r'\s+', '', suffix)
                        or evidence.get('candidates') != [value] or candidates != {value}
                        or parsed != value or reason != 'explicit_date'):
                    continue
                key = (identity['page'], identity['table'], str(identity['row']), identity['physical_col'], identity['column'])
                proofs[key] = {'rule': rule['rule'], 'raw': raw, 'value': value, 'prefix': prefix, 'suffix': suffix,
                               'source_bbox': evidence.get('stock_box', {}).get('bbox'),
                               'trace': 'latest_w8/trace.json'}
    return proofs


def protect_inline_dates(page, unit, requests, decisions, staged, proofs):
    remaining, audit = [], []
    for request in requests:
        source = request.get('evidence') or {}
        field = request.get('field')
        key = (page, source.get('table'), str(source.get('row')), source.get('col'), field)
        proof = proofs.get(key)
        groups = staged['logical'].get((unit['table'], unit.get('panel')), [])
        group = next((g for g in groups if source.get('col') in g['columns']), None)
        same_unit = (request.get('kind') == 'cell_marker' and source.get('table') == unit['table']
                     and source.get('panel') == unit.get('panel') and str(source.get('row')) == str(unit['row'])
                     and (not group or group['id'] == unit.get('logical_panel')))
        if (proof and same_unit and request.get('page_raw') == proof['raw']
                and unit['direct'].get(field) == proof['value']):
            proposal = decisions[request['request_id']]['v3_proposal']
            audit.append({'request_id': request['request_id'], 'field': field, 'before': proof['value'],
                          'after': proof['value'], 'reason': 'retained_verified_inline_row_index_date',
                          'target_proposal': proposal, 'evidence': proof})
        else:
            remaining.append(request)
    return remaining, audit


def source_reading(staged, family, codes):
    reading = read_page(staged['page'], staged['width'], staged['height'], family, codes, staged['panels'])
    legacy = extract_page(staged['page'], staged['width'], staged['height'], family, codes, staged['panels'])
    reading, _ = supplement_headers(reading, legacy, staged, codes)
    return reading


def read_qwen_headers(run, family, corrected=None):
    run = Path(run)
    folder = run / 'w10_latest'
    folder.mkdir(parents=True, exist_ok=True)
    vocab, provenance = site_vocabulary(run)
    if corrected is None:
        receipt = run / 'latest_w8/receipt.json'
        corrected = receipt.is_file() and read_json(receipt).get('status') == 'complete'
    staged = stage_all(run, family, vocab, corrected=corrected)
    if not staged:
        raise ValueError('No source pages for W10')
    model = model_identity()
    calls, readings = [], {}
    codes = set(vocab.get(family, ()))
    for page, data in staged.items():
        base = source_reading(data, family, codes)
        call = infer_page(page, family, data, folder, model)
        attempt = {key: call.get(key) for key in ('page', 'family', 'status', 'cache_hit', 'model', 'model_digest',
                   'cache_key', 'response', 'prompt_eval_count', 'eval_count', 'done_reason', 'error')}
        with (folder / 'header_attempts.jsonl').open('ab') as stream:
            stream.write(encoded(attempt) + b'\n')
        if call['status'] == 'ok':
            nominated, decisions = source_candidates(call, data, base, codes)
            call['decisions'] = decisions
            entries = [dict(e) for e in base['entries']]
            for entry in nominated:
                match = [i for i, e in enumerate(entries) if e['field'] == entry['field'] and
                         e['label_bbox'] == entry['label_bbox'] and e['evidence_bbox'] == entry['evidence_bbox']]
                if match:
                    entries[match[0]] = entry
                else:
                    entries.append(entry)
            base = {**base, 'entries': scope_headers(entries, data['width'], data['height'], data['panels'])}
            readings[page] = base
        calls.append(call)
        write_lines(folder / 'header_calls.jsonl', calls)
        if call['status'] != 'ok':
            raise RuntimeError(f'Local header inference failed for {page}: {call.get("error", "invalid response")}')
    write_json(folder / 'qwen_readings.json', readings)
    write_json(folder / 'site_vocabulary.json', {'vocabulary': vocab, 'provenance': provenance})
    return [c['status'] for c in calls]


def read_headers(run, family):
    from .latest_header_readings import read_targeted

    run = Path(run)
    folder = run / 'w10_latest'
    write_json(folder / 'header_receipt.json', {'status': 'running', 'family': family})
    try:
        statuses = prepare_headers(run, family, read_targeted)
        write_json(folder / 'header_receipt.json', {'status': 'complete', 'family': family, 'version': VERSION,
            'files': {name: digest(folder / name) for name in ('header_calls.jsonl', 'qwen_readings.json',
                      'site_vocabulary.json', 'input_binding.json', 'target_decisions.json')}})
        return statuses
    except Exception as error:
        write_json(folder / 'header_receipt.json', {'status': 'failed', 'family': family,
                   'error': f'{type(error).__name__}: {error}'})
        raise


def prepare_headers(run, family, read_targeted):
    statuses = read_qwen_headers(run, family, corrected=True)
    vocab = read_json(run / 'w10_latest/site_vocabulary.json')['vocabulary']
    staged = stage_all(run, family, vocab, corrected=True)
    codes = set(vocab.get(family, ()))
    calls = {c['page']: c for c in (json.loads(line) for line in
             (run / 'w10_latest/header_calls.jsonl').read_text(encoding='utf-8').splitlines())}
    if set(staged) != set(calls):
        raise ValueError('Qwen source pages differ from corrected W8 pages')
    readings = {}
    for page, data in staged.items():
        base = source_reading(data, family, codes)
        nominated, _ = source_candidates(calls[page], data, base, codes)
        entries = [dict(e) for e in base['entries']]
        for entry in nominated:
            match = [i for i, e in enumerate(entries) if e['field'] == entry['field'] and
                     e['label_bbox'] == entry['label_bbox'] and e['evidence_bbox'] == entry['evidence_bbox']]
            if match:
                entries[match[0]] = entry
            else:
                entries.append(entry)
        readings[page] = {**base, 'entries': scope_headers(entries, data['width'], data['height'], data['panels'])}
    write_json(run / 'w10_latest/qwen_readings.json', readings)
    write_json(run / 'w10_latest/input_binding.json', stage_binding(run))
    read_targeted(run, family, staged, readings)
    return statuses


def distinct_marks(a, b):
    if len(a or []) != 4 or len(b or []) != 4:
        return False
    area = lambda box: max(0, box[2]-box[0])*max(0, box[3]-box[1])
    smallest = min(area(a), area(b))
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    return bool(smallest and overlap/smallest < .10)


def model_supported(entry, decisions):
    request_id = entry.get('target_request')
    if not request_id or request_id not in decisions:
        return False
    request, decision = decisions[request_id]
    value = str(entry.get('value') or '').upper().strip()
    if request['field'] != 'SITE' or str(request.get('page_raw') or '').upper().strip() != value:
        return False
    models = decision.get('v3_models') or []
    return len(models) == 2 and all(
        sum(str(v.get('raw') or '').upper().strip() == value and str(v.get('value') or '').upper().strip() == value
            for v in model) >= 2 and not any(v.get('value') and str(v['value']).upper().strip() != value for v in model)
        for model in models)


def site_guard(deliveries, reading, alternatives, decisions, codes):
    recipients = Counter()
    for values, audit in deliveries:
        selected = audit['SITE'].get('entries', []) if audit['SITE']['reason'] == 'unique_scoped_value' else []
        for bbox in {tuple(e['evidence_bbox']) for e in selected}:
            recipients[bbox] += 1
    results = []
    for values, audit in deliveries:
        selected = audit['SITE'].get('entries', []) if audit['SITE']['reason'] == 'unique_scoped_value' else []
        value = str(values.get('SITE') or '').upper().strip()
        decision = {'reason': 'direct_or_no_identified_scope', 'before': value, 'after': value, 'selected': selected}
        if value and selected and all(e['kind'] in ('page_header', 'table_header') for e in selected):
            point = audit.get('point')
            conflicts = []
            for entry in alternatives:
                other = str(entry.get('value') or '').upper().strip()
                if (entry['field'] != 'SITE' or entry['kind'] not in ('metadata_column', 'row_marker')
                        or not other or other == value or not inside(point, entry['scope_bbox'])
                        or not all(distinct_marks(entry['evidence_bbox'], e['evidence_bbox']) for e in selected)):
                    continue
                if (other in codes or entry.get('reason') in ('source_matched_margin_and_header',
                        'source_matched_local_label', 'supported_metadata_stroke', 'two_stock_models_read_margin',
                        'remaining_list_site_after_two_corroborated_margins') or model_supported(entry, decisions)):
                    conflicts.append(entry)
            supports = []
            for entry in selected:
                other_marks = [e['evidence_bbox'] for e in reading['entries'] if e['field'] == 'SITE'
                               and str(e.get('value') or '').upper().strip() == value
                               and inside(point, e['scope_bbox'])]
                supports.append('page_and_two_models' if model_supported(entry, decisions) else
                                'separately_written_scoped_mark' if any(distinct_marks(entry['evidence_bbox'], b)
                                                                       for b in other_marks) else None)
            broadcast = any(recipients[tuple(e['evidence_bbox'])] >= 2 for e in selected)
            decision.update(reason='unchanged', local_conflicts=conflicts, support=supports, broadcast=broadcast)
            if conflicts:
                decision.update(reason='conflicting_scoped_local_site', after='')
            elif value not in codes and broadcast and not all(supports):
                decision.update(reason='uncorroborated_unknown_site_broadcast', after='')
        results.append(decision)
    return results


def integer(value):
    try:
        number = float(value)
        return int(number) if number.is_integer() else None
    except (ValueError, TypeError, OverflowError):
        return None


def record_unit(row, staged):
    table, number = str(row.get('_table') or ''), integer(row.get('_row'))
    units = [u for u in staged['units'] if u['table'] == table and integer(u['row']) == number]
    if not units:
        return None
    point, column = None, None
    routes = as_dict(row.get('_field_source_columns'))
    for field in ('SOURCE_ENTRY', 'COUNT', 'SIZE', 'SP_CODE', 'F_1M', 'PLANT'):
        route = routes.get(field) or {}
        col = integer(route.get('grid_column')) if isinstance(route, dict) else None
        if col is not None:
            column = col
            break
    cell = next((c for c in staged['cells'] if c['table'] == table and integer(c['row']) == number
                 and c['col'] == column), None)
    if cell:
        point = center(cell['page_bbox'])
    if len(units) == 1:
        unit = units[0]
    else:
        groups = staged['logical'].get((table, units[0].get('panel')), [])
        group = next((g for g in groups if column in g['columns']), None)
        selected = [u for u in units if group and u.get('logical_panel') == group['id']]
        if len(selected) != 1 and point:
            selected = [u for u in units if u.get('bbox') and u['bbox'][0] <= point[0] < u['bbox'][2]]
        if len(selected) != 1:
            return None
        unit = selected[0]
    unit = {**unit, 'direct': dict(unit.get('direct') or {}), 'direct_evidence': dict(unit.get('direct_evidence') or {})}
    try:
        owned = set(json.loads(row.get('_authoritative_fields') or '[]'))
    except (ValueError, TypeError):
        owned = set()
    for field in FIELDS:
        route = routes.get(field) or {}
        if not isinstance(route, dict):
            continue
        physical = route.get('grid_column') is not None or route.get('source') == 'panel_header'
        if physical or (field in owned and route.get('source') not in ('page_metadata', None)):
            unit['direct'][field] = field_text(row.get(field))
            unit['direct_evidence'][field] = [{**route, 'col': route.get('grid_column')}]
            if route.get('source') == 'panel_header' or route.get('source_header_grid_column') is not None:
                unit['structural_fields'] = list(set(unit.get('structural_fields', [])) | {field})
    return unit


def unscoped_delivery(row, staged, codes):
    values = {field: '' for field in FIELDS}
    audit = {field: {'reason': 'no_unique_record_scope', 'entries': []} for field in FIELDS}
    table, number = str(row.get('_table') or ''), integer(row.get('_row'))
    routes = as_dict(row.get('_field_source_columns'))
    for field in FIELDS:
        route = routes.get(field) or {}
        if not isinstance(route, dict):
            continue
        col = integer(route.get('grid_column'))
        cell_row = integer(route.get('source_row')) if route.get('source_row') is not None else number
        cell = next((c for c in staged['cells'] if c['table'] == table and c['row'] == cell_row and c['col'] == col), None)
        if cell and cell.get('value_present'):
            value, _ = parse_value(field, field_text(row.get(field)), codes=codes)
            if value:
                values[field] = value
                audit[field] = {'reason': 'direct_observation_field', 'entries': [{**route, 'col': col,
                                'page_bbox': cell['page_bbox']}]}
        elif route.get('source') == 'panel_header':
            header = staged['structures'].get(table, {}).get('header_cells', {}).get(
                (integer(route.get('source_header_row')), integer(route.get('source_header_grid_column'))))
            if header and str(header.get('text') or '').strip() == str(route.get('source_text') or '').strip():
                values[field] = field_text(row.get(field))
                audit[field] = {'reason': 'direct_observation_field', 'entries': [route]}
    return values, audit


def merge_page(staged, reading, requests, vocab, family, image):
    decisions = {item['request']['request_id']: item['decision'] for item in requests}
    pairs = [(item['request'], item['decision']) for item in requests]
    target = targeted_improved(reading, staged, [r for r, _ in pairs], decisions)
    conflicts = []
    for entry in reading['entries']:
        if entry['kind'] in ('page_header', 'table_header'):
            conflict = hard_shape_conflict(image, entry, staged['page'].get('boxes', []))
            if conflict:
                conflicts.append({**entry, 'evidence': conflict})
    page, removed_page = guard_reading(reading, conflicts)
    target, removed_target = guard_reading(target, conflicts, pairs)
    merged, changes = merge_reading(image, staged, page, target, pairs, vocab, family)
    codes, _ = sibling_codes(family, vocab)
    guards = scope_ambiguities(image, staged, codes)
    return merged, {'merge_changes': changes, 'page_shape_removed': removed_page,
                    'target_shape_removed': removed_target, 'horizontal_guards': guards}


def apply_w10(run, family, rows_df):
    run = Path(run)
    folder = run / 'w10_latest'
    header_receipt = read_json(folder / 'header_receipt.json')
    if (header_receipt.get('status') != 'complete' or header_receipt.get('family') != family
            or header_receipt.get('version') != VERSION
            or any(digest(folder / name) != sha for name, sha in header_receipt.get('files', {}).items())):
        raise ValueError('W10 header receipts are incomplete or changed')
    readings = read_json(folder / 'qwen_readings.json')
    calls = {c['page']: c for c in (json.loads(line) for line in (folder / 'header_calls.jsonl').read_text(encoding='utf-8').splitlines())}
    if set(readings) != set(calls) or any(c['status'] != 'ok' for c in calls.values()):
        raise ValueError('W10 requires a valid header inference for every page')
    target_path = folder / 'target_decisions.json'
    if not target_path.is_file():
        raise ValueError('W10 targeted header readings are missing')
    targets = read_json(target_path)
    vocab = read_json(folder / 'site_vocabulary.json')['vocabulary']
    if read_json(folder / 'input_binding.json') != stage_binding(run):
        raise ValueError('W10 source geometry changed after header processing')
    staged = stage_all(run, family, vocab, corrected=True)
    if set(staged) != set(readings) or set(staged) != set(targets):
        raise ValueError('W10 page evidence does not match the source pages')
    output = rows_df.copy()
    if not output.index.is_unique or any(str(p) not in staged for p in output['_page']):
        raise ValueError('W10 requires unique record indices and known source pages')
    proofs = inline_date_proofs(run)
    traces, page_traces = [], {}
    for page, data in staged.items():
        pdir = run / page
        image = cv2.imread(str(pdir / 'page.png'))
        if image is None or image.shape[1] != data['width'] or image.shape[0] != data['height']:
            raise ValueError(f'W10 source image is unavailable or has changed for {page}')
        merged, page_trace = merge_page(data, readings[page], targets[page], vocab, family, image)
        page_traces[page] = page_trace
        codes, _ = sibling_codes(family, vocab)
        runs = metadata_runs(data, family, codes)
        indices = [i for i in output.index if str(output.at[i, '_page']) == page]
        deliveries, details = [], []
        for index in indices:
            row = output.loc[index].to_dict()
            unit = record_unit(row, data)
            if unit is None or not unit.get('point'):
                deliveries.append(unscoped_delivery(row, data, codes))
                details.append((row, None, [], []))
                continue
            unit, run_audit = repair_unit(unit, runs)
            pairs = targets[page]
            reqs = [item['request'] for item in pairs if item['request']['field'] not in unit.get('structural_fields', [])]
            decisions = {item['request']['request_id']: item['decision'] for item in pairs}
            reqs, protected_audit = protect_inline_dates(page, unit, reqs, decisions, data, proofs)
            unit, direct_audit = target_direct(unit, reqs, decisions, data, 'improved')
            direct_audit.extend(protected_audit)
            direct = {f: v for f, v in unit['direct'].items() if f in FIELDS}
            point = unit['point']
            values, audit = improved_delivery(merged, unit, codes)
            for f in FIELDS:
                if f in direct:
                    audit[f]['entries'] = unit['direct_evidence'].get(f, [])
            for item in direct_audit:
                if item['reason'] == 'targeted_read_not_corroborated' and not values.get(item['field']):
                    audit[item['field']] = {'reason': item['reason'], 'entries': [], 'target_decision': item}
            audit['point'] = point
            for guard in page_trace['horizontal_guards']:
                if (unit['table'], unit.get('panel'), str(unit['row'])) in {tuple(k) for k in guard['units']}:
                    for field in guard['fields']:
                        if field not in direct:
                            values[field] = ''
                            audit[field] = {'reason': 'unresolved_horizontal_panel_scope', 'entries': [], 'guard': guard}
            deliveries.append((values, audit))
            details.append((row, unit, run_audit, direct_audit))
        site_decisions = site_guard(deliveries, merged, readings[page]['entries']+merged['entries'],
                                    {x['request']['request_id']: (x['request'], x['decision']) for x in targets[page]}, codes)
        for index, (values, audit), detail, site_decision in zip(indices, deliveries, details, site_decisions, strict=True):
            row, unit, run_audit, direct_audit = detail
            if site_decision['after'] != site_decision['before']:
                values['SITE'] = site_decision['after']
                audit['SITE']['reason'] = site_decision['reason']
            routes = as_dict(row.get('_field_source_columns'))
            fields = {}
            for field in FIELDS:
                if field not in output.columns:
                    continue
                before, after = field_text(row.get(field)), str(values.get(field) or '')
                info = audit[field]
                fields[field] = {'before': before, 'after': after, **info}
                if field == 'SITE':
                    fields[field]['site_guard'] = site_decision
                output.at[index, field] = after
                entries = info.get('entries') or []
                if after and info['reason'] == 'unique_scoped_value' and entries:
                    e = entries[0]
                    routes[field] = {'source': 'page_metadata', 'method': e.get('reason', 'scoped_header'),
                                     'bbox': e.get('evidence_bbox'), 'source_text': e.get('raw', after),
                                     'label_bbox': e.get('label_bbox'), 'scope_bbox': e.get('scope_bbox'),
                                     'target_request': e.get('target_request')}
                elif after and info['reason'] == 'direct_observation_field' and entries:
                    e = entries[0]
                    if e.get('page_bbox'):
                        routes[field] = {**e, 'source': 'table_cell', 'bbox': e['page_bbox'],
                                         'source_text': e.get('value', after)}
                elif (not after and isinstance(routes.get(field), dict)
                      and (before or routes[field].get('source') == 'page_metadata')):
                    routes.pop(field, None)
            output.at[index, '_field_source_columns'] = json.dumps(routes, ensure_ascii=False)
            traces.append({'page': page, 'table': row.get('_table'), 'row': row.get('_row'), 'index': str(index),
                           'point': unit.get('point') if unit else None, 'fields': fields,
                           'metadata_runs': run_audit, 'direct_decisions': direct_audit})
    write_lines(folder / 'field_decisions.jsonl', traces)
    write_json(folder / 'merge_decisions.json', page_traces)
    write_json(folder / 'complete.json', {'status': 'complete', 'pages': len(staged), 'records': len(traces),
                                        'header_model': 'qwen2.5:7b', 'reference_labels_read': False,
                                        'header_calls_sha256': digest(folder / 'header_calls.jsonl'),
                                        'w8_trace_sha256': digest(run / 'latest_w8/trace.json'),
                                        'target_decisions_sha256': digest(target_path),
                                        'field_decisions_sha256': digest(folder / 'field_decisions.jsonl')})
    return output
