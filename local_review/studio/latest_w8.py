import copy
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ocr_pipeline.common import load_config, norm_label, page_dirs, table_dirs
from ocr_pipeline.history import KNOWN_SURVEY_FAMILIES
from ocr_pipeline.stages import s07_grid, s10_records
from ocr_pipeline.w8_hard.engine import string_value
from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _links
from ocr_pipeline.workflow import field_role
from ocr_pipeline.w8_hard.current_survey_policies import master_codes
from ocr_runtime.empty60.run import apply_proposals
from ocr_runtime.four_fixes import grid_v1, guard_v1, protect_v2, repeats_v1
from ocr_runtime.page.placement import emit_cells
from ocr_runtime.w8.current import apply_current
from ocr_runtime.w8.improved_v11 import apply_improved_v11
from ocr_runtime.w8.improved_v5 import write_link
from ocr_runtime.w8.physical import stage_values


VERSION = '20261220-w8-review-retained-ocr-v1'
FAMILIES = KNOWN_SURVEY_FAMILIES


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_value) + '\n', encoding='utf-8')


def write_lines(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'), default=json_value) + '\n')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def image_at(path, mode=cv2.IMREAD_COLOR):
    value = cv2.imread(str(path), mode)
    if value is None:
        raise ValueError(f'Cannot read W8 image {path}')
    return value


def copy_image(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def context_for(family, headers):
    family = norm_label(family).removeprefix('SBS_')
    if family not in FAMILIES:
        raise ValueError(f'Unsupported W8 survey {family}')
    fields = [norm_label(c) for c in headers if not str(c).startswith('_')]
    profiles = {}
    for field in fields:
        role = field_role(field, {})
        profiles[field] = {'column': field, 'source': 'survey_header', 'type': role, 'type_ratio': 0.0, 'vocab': {}}
    _, by_survey, master_hash = master_codes()
    codes = sorted(by_survey.get(family, set()))
    if 'SP_CODE' in profiles:
        profiles['SP_CODE']['vocab'] = {code: 1 for code in codes}
    return {'survey_family': family, 'survey': family, 'schema_header': list(headers),
            'field_roles': {c: field_role(c, p) for c, p in profiles.items()}, 'profiles': profiles,
            'codebook': {'SP_CODE': codes} if codes else {},
            'context_evidence_ids': ['survey column names', 'frozen species master:' + master_hash]}


def configuration(family):
    return dict(load_config(), survey_type=family)


def pages_at(run):
    return [page for page in page_dirs(run) if (page / 'page.png').is_file()]


def source_identity(run, family, headers):
    files = []
    for page in pages_at(run):
        files.extend((page / 'page.png', page / 'page_ocr.json'))
        for table in table_dirs(page):
            files.extend(table / name for name in ('crop.json', 'table.png', 'grid.json', 'grid_arrows.json',
                                                    'arrows.json', 'ink.png', 'ocr.json'))
    if not files:
        raise ValueError('W8 needs page images and table grids')
    return {'version': VERSION, 'family': family, 'headers': list(headers),
            'files': {str(p.relative_to(run)): digest(p) for p in files if p.is_file()},
            'implementation': implementation_identity()}


def implementation_identity():
    modules = (grid_v1, guard_v1, protect_v2, repeats_v1,
               import_module('ocr_runtime.w8.current'),
               import_module('ocr_runtime.w8.improved_v11'),
               import_module('ocr_pipeline.w8_hard.api'),
               import_module('ocr_pipeline.w8_hard.hard_rules'),
               import_module('ocr_runtime.empty60.marks'),
               import_module('ocr_runtime.empty60.direct'),
               import_module('ocr_runtime.empty60.source'))
    return {'adapter': digest(Path(__file__)), **{m.__name__: digest(m.__file__) for m in modules}}


def load_page(page, cfg, grid_name='grid_arrows.json', overlay=None):
    frames, physical, grids, arrows = [], [], {}, {}
    page_image = image_at(page / 'page.png')
    page_ocr = read_json(page / 'page_ocr.json')
    crops = {}
    for table in table_dirs(page):
        evidence = overlay / page.name / table.name if overlay else table
        crop = read_json(table / 'crop.json')['bbox']
        crops[table.name] = crop
        image = image_at(table / 'table.png')
        ink = image_at(table / 'ink.png', cv2.IMREAD_GRAYSCALE)
        base = read_json(evidence / 'grid.json')
        grid = read_json(evidence / grid_name)
        links = read_json(evidence / 'arrows.json')
        ocr = read_json(table / 'ocr.json') if (table / 'ocr.json').is_file() else {}
        _, records = s10_records.grid_to_records(grid, cfg, page.name, table.name)
        frame = pd.DataFrame(records)
        if not frame.empty:
            frames.append(frame)
        emitted = emit_cells(None, page.name, table.name, crop, base, grid, ink, frame)
        physical.extend(emitted)
        grids[page.name, table.name] = {'grid': grid, 'table_image': image, 'ocr': ocr, 'page_ocr': page_ocr,
                                       'ink': ink, 'base': base, 'crop': crop}
        arrows[page.name, table.name] = links
    combined = (pd.concat(frames, ignore_index=True, sort=False).fillna('') if frames else
                pd.DataFrame(columns=s10_records.META))
    return combined, physical, grids, arrows, page_image, page_ocr, crops


def unarrow(grid):
    base = copy.deepcopy(grid)
    for cell in base['cells']:
        if cell.get('filled_by') or cell.get('unresolved_arrow'):
            cell['text'] = cell.get('text_before_arrow', '')
            cell['conf'] = cell.get('conf_page', 0)
            cell['source'] = 'page_ocr' if cell['text'] else 'none'
        for key in ('filled_by', 'filled_from_row', 'source_recognition_confidence', 'propagation_confidence',
                    'propagation_review_required', 'unresolved_arrow', 'text_before_arrow'):
            cell.pop(key, None)
    return base


def write_view_page(destination, source, grids, arrows, physical, trace):
    destination.mkdir(parents=True, exist_ok=True)
    copy_image(source / 'page.png', destination / 'page.png')
    shutil.copyfile(source / 'page_ocr.json', destination / 'page_ocr.json')
    for (_, table), payload in grids.items():
        folder = destination / table
        folder.mkdir(parents=True, exist_ok=True)
        original = source / table
        copy_image(original / 'table.png', folder / 'table.png')
        if any(t.get('table') == table for t in trace) and 'ink' in payload:
            if not cv2.imwrite(str(folder / 'ink.png'), payload['ink']):
                raise ValueError(f'Cannot write repaired W8 ink: {folder}')
        else:
            copy_image(original / 'ink.png', folder / 'ink.png')
        shutil.copyfile(original / 'crop.json', folder / 'crop.json')
        if (original / 'ocr.json').is_file():
            shutil.copyfile(original / 'ocr.json', folder / 'ocr.json')
        write_json(folder / 'grid.json', payload['base'])
        write_json(folder / 'grid_arrows.json', payload['grid'])
        write_json(folder / 'arrows.json', arrows[(_, table)])
        write_lines(folder / 'physical_cells.jsonl', (c for c in physical if c['table'] == table))
        write_json(folder / 'w8_geometry_trace.json', [t for t in trace if t.get('table') == table])


def prepare_w8_geometry(run: Path, family: str, headers: list[str]):
    run = Path(run)
    context, cfg = context_for(family, headers), configuration(family)
    identity = source_identity(run, family, headers)
    destination = run / 'latest_w8_prepared'
    receipt = destination / 'receipt.json'
    if receipt.is_file():
        saved = read_json(receipt)
        if saved.get('status') != 'complete' or saved.get('identity') != identity:
            raise ValueError('Prepared W8 inputs changed. Start a new review job.')
        return destination
    if destination.exists():
        raise ValueError('Incomplete W8 preparation exists. Start a new review job.')
    with tempfile.TemporaryDirectory(dir=run, prefix='w8-prepare-') as temporary:
        staged = Path(temporary) / 'view'
        staged.mkdir()
        for page in pages_at(run):
            frame, physical, grids, arrows, image, ocr, crops = load_page(page, cfg)
            replay = {'page_image': image, 'page_ocr': ocr, 'table_bboxes': crops, 'cfg': cfg, 'page_root': str(run)}
            _, repaired, updated, links, changes = grid_v1.apply(frame, physical, grids, arrows,
                                                                 {**context, '_replay': replay})
            changed = {c['table'] for c in changes}
            for (_, table), payload in updated.items():
                if table in changed:
                    payload['base'] = unarrow(payload['grid'])
            write_view_page(staged / page.name, page, updated, links, repaired, changes)
        write_json(staged / 'receipt.json', {'status': 'complete', 'identity': identity})
        publish_view(staged, destination)
    return destination


def publish_view(staged, destination):
    try:
        staged.rename(destination)
    except PermissionError:
        shutil.copytree(staged, destination)


def finalized_frame(frame, physical, updated, decisions):
    output = frame.copy(deep=True)
    indices = guard_v1._indices(output)
    for index, (old, new) in enumerate(zip(physical, updated, strict=True)):
        before, after = old['stages']['improved'], new['stages']['improved']
        if before == after:
            continue
        row = indices.get((new['page'], new['table'], int(new['row'])))
        field = new['field']
        if row is None or field not in output:
            raise ValueError(f'W8 change has no output position: {index}')
        value = after.get('value') or ''
        source = after.get('source_row') if after.get('state') == 'arrow' else None
        write_link(output, row, field, source, value)
        if source is None:
            confidence = 0.0
            evidence = new.get('read_evidence') or {}
            for item in evidence.get('readings') or []:
                if item.get('value') == value:
                    confidence = max(confidence, float(item.get('confidence') or 0))
            for column, replacement in (('_raw', value), ('_states', 'accepted'), ('_confs', confidence)):
                mapping = guard_v1._mapping(output.at[row, column]) if column in output else None
                if mapping is not None:
                    mapping[field] = replacement
                    output.at[row, column] = json.dumps(mapping, ensure_ascii=False, sort_keys=True)
    return output


def carry_w8_reviews(frame, physical, hard_trace, original):
    output = frame.copy(deep=True)
    indices = guard_v1._indices(output)
    original_indices = guard_v1._indices(original)
    cells = {(str(c['page']), str(c['table']), int(c['row']), int(c['col']), c['field']): c for c in physical}
    counts = Counter((str(c['page']), str(c['table']), int(c['row']), c['field']) for c in physical)
    candidates, retained, changes, unsafe, affected, protected = [], [], [], {}, set(), set()
    for entry in hard_trace:
        identity = entry['id']
        try:
            key = str(identity['page']), str(identity['table']), int(identity['row'])
        except (KeyError, TypeError, ValueError):
            continue
        index, field = indices.get(key), identity.get('column')
        if index is None or field not in output:
            continue
        before = string_value(output.at[index, field])
        if any(event.get('child_value_valid') and event.get('child_value_direct_support') and
               event.get('after') == before and event.get('rule') == 'unreliable_arrow_source_preserve_link_keep_valid_child'
               for event in entry.get('hard_rules', [])):
            protected.add((*key, field))
        review = entry.get('w8_review')
        if not isinstance(review, dict) or not review.get('rules'):
            continue
        raw = review.get('raw')
        if not isinstance(raw, str) or not raw.strip() or raw.strip() in '-‐‑‒–—―−﹘﹣－':
            continue
        candidates.append((key, index, field, identity.get('physical_col'), review))
        if before == raw and field not in _links(output.loc[index]):
            unsafe[(*key, field)] = raw
    links = []
    for key, index in indices.items():
        for field, source in _links(output.loc[index]).items():
            if field not in output:
                continue
            try:
                source_key = key[0], key[1], int(source), field
            except (TypeError, ValueError):
                continue
            links.append(((*key, field), source_key, index))
    while True:
        expanded = dict(unsafe)
        for target, source, index in links:
            if (source in unsafe and target not in protected and target not in unsafe and
                    string_value(output.at[index, target[3]]) in ('', unsafe[source])):
                expanded[target] = unsafe[source]
        if expanded == unsafe:
            break
        unsafe = expanded
    for target, source, index in links:
        if source not in unsafe or target in protected:
            continue
        page, table, row, field = target
        before = string_value(output.at[index, field])
        if not before or before != unsafe[source]:
            continue
        prior_index = original_indices.get((page, table, row))
        prior = original.loc[prior_index] if prior_index is not None else None
        prior_link = _links(prior).get(field) if prior is not None else None
        prior_value = string_value(prior.get(field)) if prior is not None else ''
        same_link = prior_link is not None and str(prior_link) == str(source[2])
        value = prior_value if prior_link is None else ''
        write_link(output, index, field, source[2] if same_link else None, value)
        for column in (('_states',) if same_link else ('_raw', '_states', '_confs')):
            mapping = guard_v1._mapping(output.at[index, column]) if column in output else None
            previous = guard_v1._mapping(prior.get(column)) if prior is not None else None
            if mapping is not None:
                mapping[field] = ('arrow_unresolved' if same_link else
                                  (previous or {}).get(field, '') if prior_link is None else
                                  'blank' if column == '_states' else 0 if column == '_confs' else '')
                output.at[index, column] = json.dumps(mapping, ensure_ascii=False, sort_keys=True)
        affected.add(target)
        changes.append({'page': page, 'table': table, 'row': row, 'column': field, 'before': before,
                        'after': value, 'rule': 'avoid_copy_from_w8_review', 'source_row': source[2]})
    for key, index, field, col, review in candidates:
        raw = review['raw']
        if string_value(output.at[index, field]) != raw or field in _links(output.loc[index]):
            continue
        if '_states' in output:
            states = guard_v1._mapping(output.at[index, '_states'])
            if states is not None:
                states[field] = 'review'
                output.at[index, '_states'] = json.dumps(states, ensure_ascii=False, sort_keys=True)
        cell = cells.get((*key, col, field)) if isinstance(col, int) and counts[(*key, field)] == 1 else None
        if cell is not None:
            cell['w8_review'] = copy.deepcopy(review)
            retained.append(cell)
        changes.append({'page': key[0], 'table': key[1], 'row': key[2], 'column': field,
                        'physical_col': col, 'before': raw, 'after': raw, 'rule': 'retain_w8_review',
                        'w8_review': copy.deepcopy(review)})
    if retained or affected:
        values = stage_values(physical, output)
        for cell, value in zip(physical, values, strict=True):
            if 'w8_review' in cell:
                cell['stages']['final'] = {**value, 'w8_review': copy.deepcopy(cell['w8_review'])}
            elif (str(cell['page']), str(cell['table']), int(cell['row']), cell['field']) in affected:
                cell['stages']['final'] = value
    return output, changes


def sync_grid_values(grids, physical, final):
    by_key = {(c['page'], c['table'], int(c['row']), int(c['col'])): c for c in physical}
    for (page, table), payload in grids.items():
        for cell in payload['grid']['cells']:
            item = by_key.get((page, table, int(cell['row']), int(cell['col'])))
            if not item:
                continue
            stage = item['stages']['final']
            value = (stage.get('value') or '') if stage.get('present') else ''
            source = stage.get('source_row') if stage.get('state') == 'arrow' else None
            review = item.get('w8_review')
            if review:
                cell['w8_review'] = copy.deepcopy(review)
            else:
                cell.pop('w8_review', None)
            cell['w8_accepted'] = bool(value and not review and stage.get('state') in ('direct', 'arrow'))
            cell['w8_stage'] = copy.deepcopy(stage)
            stale_arrow = bool(review and source is None and (cell.get('filled_by') or cell.get('unresolved_arrow')))
            if cell.get('text', '') == value and cell.get('filled_from_row') == source and not stale_arrow:
                continue
            cell['w8_before'] = {k: copy.deepcopy(cell.get(k)) for k in ('text', 'conf', 'source', 'filled_by',
                                                                       'filled_from_row')}
            cell['text'] = value
            readings = [(float(cell.get('conf_' + name) or 0), name) for name in ('page', 'cell', 'row')
                        if str(cell.get('text_' + name) or '').strip() == value and value]
            confidence, reader = max(readings, default=(0., 'corrected'))
            cell['conf'] = confidence
            cell['source'] = 'w8_corrected'
            for key in ('filled_by', 'filled_from_row', 'unresolved_arrow'):
                cell.pop(key, None)
            if stale_arrow:
                for key in ('source_recognition_confidence', 'propagation_confidence',
                            'propagation_review_required', 'text_before_arrow'):
                    cell.pop(key, None)
            if source is not None:
                cell.update(filled_by='arrow', filled_from_row=source)
            if reader != 'corrected' and source is None:
                cell['source'] = reader + '_w8_corrected'


def sync_arrow_evidence(arrows, physical):
    for key, evidence in arrows.items():
        decisions = {(d.get('row'), d.get('col')): d for d in evidence.get('decisions', [])}
        for cell in physical:
            if (cell['page'], cell['table']) != key:
                continue
            stage = cell['stages']['final']
            coord = int(cell['row']), int(cell['col'])
            source = stage.get('source_row') if stage.get('state') == 'arrow' else None
            value = stage.get('value') or '' if stage.get('present') else ''
            old = decisions.get(coord)
            if old is None and source is None:
                continue
            if old is None:
                old = {'row': coord[0], 'col': coord[1]}
                evidence.setdefault('decisions', []).append(old)
                decisions[coord] = old
            if ((old.get('state') == 'arrow' and old.get('source_row') == source and
                 old.get('filled_value') == value) or (source is None and old.get('state') != 'arrow')):
                continue
            old['w8_before'] = copy.deepcopy(old)
            for name in ('filled_value', 'source_row', 'unresolved_reason'):
                old.pop(name, None)
            old.update(state='arrow' if source is not None else 'value', text='' if source is not None else value,
                       w8_accepted=bool(value))
            if source is not None:
                old.update(source_row=source, filled_value=value)
        evidence['n_filled'] = sum('filled_value' in d for d in evidence.get('decisions', []))


def matching_baseline_readings(grids, arrows, readings, cfg):
    if readings is None:
        return
    for key, payload in grids.items():
        page, table = key
        target_path = readings / page / table / 'grid.json'
        if not target_path.is_file():
            continue
        base, target = copy.deepcopy(payload['base']), read_json(target_path)
        targets = {tuple(c['bbox']): c for c in target['cells'] if c.get('bbox')}
        changed = False
        for cell in base['cells']:
            candidate = targets.get(tuple(cell.get('bbox') or ()))
            if not candidate:
                continue
            old_ev = cell.get('reading_evidence') or {}
            new_ev = candidate.get('reading_evidence') or {}
            if (cell.get('text_page') != candidate.get('text_page') or
                    cell.get('conf_page') != candidate.get('conf_page') or
                    old_ev.get('page_box_ids') != new_ev.get('page_box_ids') or
                    old_ev.get('crossing_box_ids') != new_ev.get('crossing_box_ids')):
                continue
            cell_read = 'text_cell' in candidate and 'reread' in new_ev
            same_row = (grid_v1.row_span(base, cell) is not None and
                        grid_v1.row_span(base, cell) == grid_v1.row_span(target, candidate))
            row_read = same_row and 'text_row' in candidate and 'row_reread' in new_ev
            if not cell_read and not row_read:
                continue
            evidence = cell.setdefault('reading_evidence', {})
            if cell_read:
                for name in ('text_cell', 'conf_cell', 'reocr_attempted'):
                    if name in candidate:
                        cell[name] = copy.deepcopy(candidate[name])
                evidence['reread'] = copy.deepcopy(new_ev['reread'])
            if row_read:
                for name in ('text_row', 'conf_row', 'row_attempted', 'row_reader', 'row_characters'):
                    if name in candidate:
                        cell[name] = copy.deepcopy(candidate[name])
                evidence['row_reread'] = copy.deepcopy(new_ev['row_reread'])
            if candidate.get('source') != 'row_ctc' or row_read:
                for name in ('text', 'conf', 'source'):
                    cell[name] = copy.deepcopy(candidate.get(name))
            changed = True
        if changed:
            grid, links = grid_v1.arrow_grid(base, payload['table_image'], payload['ink'], cfg)
            payload['base'], payload['grid'], arrows[key] = base, grid, links


def records_and_cells(grids, cfg):
    frames, cells = [], []
    for (page, table), payload in grids.items():
        grid = payload['grid']
        _, records = s10_records.grid_to_records(grid, cfg, page, table)
        frame = pd.DataFrame(records)
        if not frame.empty:
            frames.append(frame)
        cells.extend(emit_cells(None, page, table, payload['crop'], payload['base'], grid, payload['ink'], frame))
    return pd.concat(frames, ignore_index=True, sort=False).fillna('') if frames else pd.DataFrame(), cells


def run_page(page, prepared, readings, cfg, context):
    original, original_cells, original_grids, original_arrows, _, _, _ = load_page(page, cfg)
    matching_baseline_readings(original_grids, original_arrows, readings, cfg)
    if readings:
        baseline_input, original_cells = records_and_cells(original_grids, cfg)
    else:
        baseline_input = original
    if baseline_input.empty:
        baseline, baseline_cells = baseline_input.copy(), original_cells
    else:
        baseline_current, _ = apply_current(baseline_input, original_grids, original_arrows, context)
        baseline, _ = apply_improved_v11(baseline_current, baseline_current, original_grids, context)
        baseline_cells = copy.deepcopy(original_cells)
        for cell, value in zip(baseline_cells, stage_values(baseline_cells, baseline), strict=True):
            cell['stages'] = {'improved': value}
    _, _, grids, arrows, _, _, _ = load_page(prepared / page.name, cfg, 'grid_arrows.json', readings)
    frames, cells = [], []
    for (_, table), payload in grids.items():
        grid = payload['grid']
        _, records = s10_records.grid_to_records(grid, cfg, page.name, table)
        frame = pd.DataFrame(records)
        if not frame.empty:
            frames.append(frame)
        cells.extend(emit_cells(None, page.name, table, payload['crop'], payload['base'], grid, payload['ink'], frame))
    w7 = pd.concat(frames, ignore_index=True, sort=False).fillna('') if frames else pd.DataFrame()
    trace = []
    if w7.empty:
        for cell, value in zip(cells, stage_values(cells, w7), strict=True):
            cell['stages'] = {'current': value, 'improved': value, 'final': value}
        return original, w7, grids, arrows, cells, trace
    enabled = frozenset({'agreement', 'numeric'})
    w7, cells, grids, arrows, changes = guard_v1.prepare(w7, cells, grids, arrows, context, enabled)
    trace.append({'stage': 'before_w8', 'changes': changes})
    current, changes = apply_current(w7, grids, arrows, context)
    trace_hard = changes['hard']
    trace.append({'stage': 'current', 'changes': changes})
    improved, changes = apply_improved_v11(current, current, grids, context)
    trace.append({'stage': 'v11', 'changes': changes})
    improved, changes = guard_v1.finish(improved, cells, grids, context, enabled)
    trace.append({'stage': 'agreement_numeric', 'changes': changes})
    improved, changes = repeats_v1.apply(improved, cells, grids, context)
    trace.append({'stage': 'repeats', 'changes': changes})
    improved, changes = guard_v1.finish(improved, cells, grids, context, enabled)
    trace.append({'stage': 'after_repeats', 'changes': changes})
    for cell, a, b in zip(cells, stage_values(cells, current), stage_values(cells, improved), strict=True):
        cell['stages'] = {'current': a, 'improved': b}
    improved, changes = protect_v2.apply(improved, cells, baseline, baseline_cells,
                                        grid_v1_table_loader(grids), context)
    trace.append({'stage': 'protect_written_numbers_v2', 'changes': changes})
    for cell, value in zip(cells, stage_values(cells, improved), strict=True):
        cell['stages']['improved'] = value
    tables = {key: {'grid': value['grid'], 'image': cv2.cvtColor(value['table_image'], cv2.COLOR_BGR2GRAY),
                    'ocr': value['ocr'], 'page_ocr': value['page_ocr']} for key, value in grids.items()}
    providers = {name: import_module('ocr_runtime.empty60.' + name).propose
                 for name in ('marks', 'direct', 'source')}
    final_cells = copy.deepcopy(cells)
    initial = [(family, proposal) for family in ('marks', 'direct')
               for proposal in providers[family](copy.deepcopy(final_cells), tables, context)]
    decisions = apply_proposals(final_cells, initial)
    source = [('source', proposal) for proposal in providers['source'](copy.deepcopy(final_cells), tables, context)]
    decisions.extend(apply_proposals(final_cells, source, corrections=True))
    trace.append({'stage': 'combined_corroborated', 'changes': decisions})
    for cell in final_cells:
        cell['stages']['final'] = copy.deepcopy(cell['stages']['improved'])
    final = finalized_frame(improved, cells, final_cells, decisions)
    final, reviews = carry_w8_reviews(final, final_cells, trace_hard, w7)
    trace.append({'stage': 'retain_w8_reviews', 'changes': reviews})
    sync_grid_values(grids, final_cells, final)
    sync_arrow_evidence(arrows, final_cells)
    return original, final, grids, arrows, final_cells, trace


def grid_v1_table_loader(grids):
    def load(key):
        payload = grids[key]
        gray = cv2.cvtColor(payload['table_image'], cv2.COLOR_BGR2GRAY)
        cells = {(c['row'], c['col']): c for c in payload['grid']['cells']}
        return gray, cells
    return load


def validate_readings(run, prepared, family):
    readings = run / 'latest_w8_readings'
    receipt = readings / 'receipt.json'
    if not receipt.is_file():
        raise ValueError('W8 targeted reading receipt is missing. Complete targeted processing first.')
    data = read_json(receipt)
    identity = data.get('identity') or {}
    prepared_grids = {str(p.relative_to(prepared)): digest(p)
                      for p in sorted(prepared.glob('page_*/table_*/grid.json'))}
    if (data.get('status') != 'complete' or identity.get('family') != family or
            identity.get('version') != 'review-targeted-20261220-v1' or
            identity.get('prepared_receipt_sha256') != digest(prepared / 'receipt.json') or
            identity.get('prepared_grid_sha256') != prepared_grids):
        raise ValueError('W8 targeted readings do not match the prepared pages.')
    for relative, expected in (data.get('output_sha256') or {}).items():
        path = (readings / relative).resolve()
        if not path.is_relative_to(readings.resolve()) or not path.is_file() or digest(path) != expected:
            raise ValueError('W8 targeted reading files changed or are incomplete.')
    for page in pages_at(prepared):
        for table in table_dirs(page):
            for name in ('grid.json', 'grid_arrows.json', 'arrows.json'):
                path = readings / page.name / table.name / name
                if not path.is_file() or str(path.relative_to(readings)).replace('\\', '/') not in {
                        str(k).replace('\\', '/') for k in (data.get('output_sha256') or {})}:
                    raise ValueError('W8 targeted readings are missing a table.')
    return readings


def apply_w8(run: Path, family: str, headers: list[str]):
    from .latest_w8_profiles import build_context

    run = Path(run)
    context, profile_evidence = build_context(run, family, headers)
    cfg = configuration(family)
    prepared = prepare_w8_geometry(run, family, headers)
    readings = validate_readings(run, prepared, family)
    identity = source_identity(run, family, headers)
    identity['prepared_receipt_sha256'] = digest(prepared / 'receipt.json')
    identity['readings_receipt_sha256'] = digest(readings / 'receipt.json') if readings else None
    identity['profile_evidence_sha256'] = hashlib.sha256(json.dumps(
        [context, profile_evidence], sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
    destination = run / 'latest_w8'
    receipt = destination / 'receipt.json'
    if receipt.is_file():
        if read_json(receipt).get('identity') != identity:
            raise ValueError('W8 output inputs changed. Start a new review job.')
        return (pd.read_csv(destination / 'records_w7.csv', dtype=str, keep_default_na=False),
                pd.read_csv(destination / 'records_corrected.csv', dtype=str, keep_default_na=False))
    if destination.exists():
        raise ValueError('Incomplete W8 output exists. Start a new review job.')
    originals, corrected, all_cells, traces = [], [], [], []
    with tempfile.TemporaryDirectory(dir=run, prefix='w8-output-') as temporary:
        staged = Path(temporary) / 'view'
        staged.mkdir()
        for page in pages_at(run):
            original, final, grids, arrows, cells, trace = run_page(page, prepared, readings, cfg, context)
            if not original.empty:
                originals.append(original)
            if not final.empty:
                corrected.append(final)
            all_cells.extend(cells)
            traces.extend({'page': page.name, **t} for t in trace)
            write_view_page(staged / page.name, prepared / page.name, grids, arrows, cells,
                            [change for stage in trace for change in stage.get('changes', []) if isinstance(change, dict)]
                            if all(isinstance(stage.get('changes'), list) for stage in trace) else [])
        w7 = pd.concat(originals, ignore_index=True, sort=False).fillna('') if originals else pd.DataFrame(columns=s10_records.META)
        result = pd.concat(corrected, ignore_index=True, sort=False).fillna('') if corrected else pd.DataFrame(columns=s10_records.META)
        w7.to_csv(staged / 'records_w7.csv', index=False, encoding='utf-8')
        result.to_csv(staged / 'records_corrected.csv', index=False, encoding='utf-8')
        write_json(staged / 'context.json', context)
        write_json(staged / 'profile_evidence.json', profile_evidence)
        write_lines(staged / 'physical_cells.jsonl', all_cells)
        write_json(staged / 'trace.json', traces)
        write_json(staged / 'receipt.json', {'status': 'complete', 'identity': identity, 'rows_w7': len(w7),
                                             'rows_corrected': len(result), 'physical_cells': len(all_cells),
                                             'accepted_missing_value_changes': sum(
                                                 bool(d.get('accepted')) for t in traces if t['stage'] == 'combined_corroborated'
                                                 for d in t['changes'])})
        publish_view(staged, destination)
    return w7, result
