import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

from .propagation import attach_propagation, native_edges, row_number
from .sheets import normalized_name, source_columns


STAGES = (
    ('W7', 'records_2_grid_v2.csv'),
    ('W8', 'records_4_corrected.csv'),
    ('W9', 'records_5_expanded.csv'),
    ('W10', 'records_6_aux.csv'),
)


def read_json(path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def object_value(value, default):
    if isinstance(value, type(default)):
        return value
    try:
        parsed = json.loads(value or '')
        return parsed if isinstance(parsed, type(default)) else default
    except (ValueError, TypeError):
        return default


def read_records(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if 0 <= value <= 1 else None


def bbox(value, offset=(0, 0)):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = map(float, value)
        dx, dy = map(float, offset)
    except (ValueError, TypeError):
        return None
    return [x1 + dx, y1 + dy, x2 + dx, y2 + dy] if x2 > x1 and y2 > y1 else None


def reading(name, value, confidence=None, detail=None):
    result = {'name': name, 'value': '' if value is None else str(value), 'confidence': number(confidence)}
    if detail:
        result['detail'] = detail
    return result


def w8_review(value):
    if not isinstance(value, dict):
        return None
    raw, rules = value.get('raw'), value.get('rules')
    if (not isinstance(raw, str) or raw.strip() in ('', '-', '.', ',', '–', '—', '−')
            or not isinstance(rules, list) or not rules
            or any(not isinstance(rule, str) or not rule.strip() for rule in rules)):
        return None
    return {'raw': raw, 'rules': list(dict.fromkeys(rules))}


def grid_names(grid):
    cells = {(cell['row'], cell['col']): cell for cell in grid.get('cells', [])}
    names, seen = {}, defaultdict(int)
    for col in range(grid.get('n_cols', 0)):
        name = normalized_name(str(cells.get((grid.get('header_row', 0), col), {}).get('text') or '')) or f'COL_{col}'
        seen[name] += 1
        names[name if seen[name] == 1 else f'{name}_{seen[name]}'] = col
    return names


def cell_id(page, table, row, col):
    return f'p{page}_{table}_r{row}_c{col}'


def grid_readings(cell):
    if cell.get('source') == 'shared_printed_header':
        return [reading('Shared printed header', cell.get('text'), detail='Copied from another section of this page')]
    stages = []
    if 'text_page' in cell:
        stages.append(reading('Page OCR', cell.get('text_page'), cell.get('conf_page') if cell.get('text_page') else None))
    if 'text_cell' in cell:
        stages.append(reading('Cell reread', cell.get('text_cell'), cell.get('conf_cell') if cell.get('text_cell') else None))
    selected = str(cell.get('text') or '')
    if 'text' in cell and not cell.get('filled_by'):
        conf = cell.get('conf') if selected else None
        stages.append(reading('Grid selection', selected, conf, cell.get('source')))
    if cell.get('filled_by'):
        source = cell.get('filled_from_row')
        detail = f'Copied from grid row {source}' if source is not None else 'Copied by arrow'
        stages.append(reading('Arrow propagation', selected, detail=detail))
    return stages


def union_box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def intersection_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def word_cell(box, table_cells, cells):
    area = (box[2] - box[0]) * (box[3] - box[1])
    found = [identifier for identifier in table_cells
             if intersection_area(box, cells[identifier]['box']) / area >= .8]
    return found[0] if len(found) == 1 else None


def page_number(name):
    try:
        return int(str(name).split('_')[-1])
    except (ValueError, TypeError):
        return None


def printed_geometry(table_dir, grid, offset):
    unified = read_json(table_dir / 'w8_geometry_trace.json', [])
    plans = [entry.get('evidence', {}).get('plan') for entry in unified
             if isinstance(entry, dict) and entry.get('rule') == 'printed_rulings_and_sections']
    if not plans and table_dir.parents[1].name == 'latest_w8':
        prepared = table_dir.parents[2] / 'latest_w8_prepared' / table_dir.parent.name / table_dir.name
        unified = read_json(prepared / 'w8_geometry_trace.json', [])
        plans = [entry.get('evidence', {}).get('plan') for entry in unified
                 if isinstance(entry, dict) and entry.get('rule') == 'printed_rulings_and_sections']
    if len(plans) == 1 and isinstance(plans[0], dict):
        plan = plans[0]
        columns, groups = plan.get('columns', []), plan.get('header_groups', [])
        panels = plan.get('panels', [])
        heading = grid.get('header_row', 0)
        header_cells = [cell for cell in grid['cells'] if cell['row'] == heading]
        rows = [row for panel in panels for row in panel.get('rows', [])]
        sections = [panel.get('section', {}) for panel in panels]
        if (len(columns) != grid.get('n_cols', 0) + 2 or not groups or not rows
                or len(rows) != grid.get('n_rows', 0) - 1 or not header_cells
                or any(cell.get('source') != 'printed_header_role' for cell in header_cells)
                or any(len(section.get('bounds', [])) != 2 for section in sections)):
            return None
        for cell in grid['cells']:
            row, col = cell['row'], cell['col']
            if row == heading:
                continue
            if not (1 <= row <= len(rows) and 0 <= col < len(columns) - 2):
                return None
            actual = bbox(cell.get('bbox'), offset)
            expected = [columns[col + 1], rows[row - 1][0], columns[col + 2], rows[row - 1][1]]
            if not actual or any(abs(a - b) > 1 for a, b in zip(actual, expected)):
                return None
        return {'panel': 0, 'columns': columns, 'groups': groups, 'rows': rows, 'sections': sections,
                'heading': heading, 'indices': plan.get('printed_index', []), 'unified': True}
    trace = read_json(table_dir / 'geometry_trace.json', {})
    if not trace or not grid.get('removed_printed_index'):
        return None
    plan, panel = trace.get('plan', {}), trace.get('panel')
    columns, groups = plan.get('columns', []), plan.get('header_groups', [])
    panels = plan.get('panels', [])
    if (not isinstance(panel, int) or not 0 <= panel < len(panels) or not groups
            or len(columns) != grid.get('n_cols', 0) + 2):
        return None
    heading = grid.get('header_row', 0)
    header_cells = [cell for cell in grid['cells'] if cell['row'] == heading]
    if not header_cells or any(cell.get('source') != 'shared_printed_header' for cell in header_cells):
        return None
    rows, section = panels[panel].get('rows', []), panels[panel].get('section', {})
    if not rows or len(rows) != grid.get('n_rows', 0) - 1 or len(section.get('bounds', [])) != 2:
        return None
    for cell in grid['cells']:
        row, col = cell['row'], cell['col']
        if row == heading:
            continue
        if not (1 <= row <= len(rows) and 0 <= col < len(columns) - 2):
            return None
        actual = bbox(cell.get('bbox'), offset)
        expected = [columns[col + 1], rows[row - 1][0], columns[col + 2], rows[row - 1][1]]
        if not actual or any(abs(a - b) > 1 for a, b in zip(actual, expected)):
            return None
    return {'panel': panel, 'columns': columns, 'groups': groups, 'rows': rows, 'section': section,
            'heading': heading, 'indices': grid['removed_printed_index']}


def printed_cell(page, table, row, col, box, box_ids, words):
    items = [words[index] for index in box_ids if isinstance(index, int) and 0 <= index < len(words)
             and words[index]['text']]
    text = ' '.join(item['text'] for item in items)
    confidence = number(items[0].get('conf')) if len(items) == 1 else None
    stages = [reading('Page OCR', text, confidence)] if items else []
    if len(items) > 1:
        stages.extend(reading(f'Page OCR part {index + 1}', item['text'], item.get('conf'))
                      for index, item in enumerate(items))
    return {'page': page, 'table': table, 'row': row, 'col': col, 'box': box, 'text': text,
            'confidence': confidence, 'stages': stages, 'targets': []}


def printed_display_cells(page, table, geometry, words):
    columns = geometry['columns']
    result = {}
    if geometry['panel'] == 0:
        for group in geometry['groups']:
            box = bbox(group.get('bbox'))
            first = group.get('first_col')
            if not box or not isinstance(first, int):
                continue
            identifier = f'p{page}_{table}_printed_header_{first}'
            result[identifier] = printed_cell(page, table, 0, first - 1, box, group.get('box_ids', []), words)
    for section_index, section in enumerate(geometry.get('sections', [geometry.get('section', {})])):
        prefix = section.get('merged_heading', {}).get('missing_prefix', [])
        merged_end = len(prefix) + 1 if prefix == list(range(1, len(prefix) + 1)) else 1
        merged_end = min(merged_end, len(columns) - 1)
        section_groups = [(0, merged_end)] + [(col, col + 1) for col in range(merged_end, len(columns) - 1)]
        y1, y2 = section['bounds']
        for first, end in section_groups:
            ids = []
            for index in section.get('box_ids', []):
                if not isinstance(index, int) or not 0 <= index < len(words):
                    continue
                box = bbox(words[index].get('bbox'))
                if box and columns[first] <= (box[0] + box[2]) / 2 < columns[end]:
                    ids.append(index)
            suffix = f'{section_index}_{first}' if geometry.get('unified') else str(first)
            identifier = f'p{page}_{table}_printed_section_{suffix}'
            result[identifier] = printed_cell(page, table, -1, first - 1,
                [columns[first], y1, columns[end], y2], ids, words)
    index_ids = defaultdict(set)
    for group in geometry['indices']:
        for item in group.get('rows', []):
            index = item.get('box_id')
            if not isinstance(index, int) or not 0 <= index < len(words):
                continue
            box = bbox(words[index].get('bbox'))
            if not box:
                continue
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if not columns[0] <= x < columns[1]:
                continue
            for row, (top, bottom) in enumerate(geometry['rows']):
                if top <= y < bottom:
                    index_ids[row].add(index)
    for row, (top, bottom) in enumerate(geometry['rows']):
        ids = sorted(index_ids[row])
        identifier = f'p{page}_{table}_printed_index_{row}'
        result[identifier] = printed_cell(page, table, row + 1, -1,
            [columns[0], top, columns[1], bottom], ids if len(ids) == 1 else [], words)
    return result


def load_pages(run):
    pages, cells, tables, raw_cells = [], {}, {}, {}
    directories = sorted((p for p in run.glob('page_*') if p.is_dir()), key=lambda p: page_number(p.name))
    for page_dir in directories:
        page = page_number(page_dir.name)
        image_path = page_dir / 'page.png'
        if image_path.is_file():
            with Image.open(image_path) as image:
                width, height = image.size
            with image_path.open('rb') as handle:
                image_digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        else:
            orientation = read_json(page_dir / 'orientation.json', {})
            width, height = orientation.get('width'), orientation.get('height')
            image_digest = None
        if not width or not height:
            raise ValueError(f'Missing oriented page size for {page_dir}')
        page_tables, identifiers = [], []
        page_words = read_json(page_dir / 'page_ocr.json', {}).get('boxes', [])
        for table_dir in sorted((p for p in page_dir.glob('table_*') if p.is_dir()), key=lambda p: page_number(p.name)):
            grid = read_json(table_dir / 'grid.json', {})
            if not grid.get('cells'):
                continue
            arrows = read_json(table_dir / 'grid_arrows.json', grid)
            crop = read_json(table_dir / 'crop.json', {})
            offset = crop.get('offset') or crop.get('bbox', [0, 0])[:2]
            geometry = printed_geometry(table_dir, grid, offset)
            arrow_cells = {(c['row'], c['col']): c for c in arrows.get('cells', [])}
            physical = {(c['row'], c['col']): c for c in read_jsonl(table_dir / 'physical_cells.jsonl')}
            names = grid_names(arrows)
            positions, boxes = {}, []
            for original in grid['cells']:
                row, col = original['row'], original['col']
                if geometry and row == geometry['heading']:
                    continue
                cell = arrow_cells.get((row, col), original)
                box = bbox(original.get('bbox'), offset)
                if not box:
                    continue
                identifier = cell_id(page, table_dir.name, row, col)
                original_stages = grid_readings(original)
                stages = list(original_stages)
                physical_cell = physical.get((row, col), {})
                saved = physical_cell.get('stages', {})
                for stage, label in (('current', 'W8 current rules'), ('improved', 'W8 revised rules'),
                                     ('final', 'W8 missing-value fixes')):
                    result = saved.get(stage)
                    if isinstance(result, dict):
                        detail = result.get('state', '')
                        if result.get('source_row') is not None:
                            detail += f", source grid row {result['source_row']}"
                        stages.append(reading(label, result.get('value') if result.get('present') else '', detail=detail))
                if cell.get('filled_by'):
                    source = cell.get('filled_from_row')
                    detail = f'Copied from grid row {source}' if source is not None else 'Copied by arrow'
                    stages.append(reading('W6 arrow propagation' if not saved else 'Arrow propagation',
                                          cell.get('text'), detail=detail))
                cells[identifier] = {'page': page, 'table': table_dir.name, 'row': row, 'col': col,
                                     'box': box, 'text': str(original.get('text') or ''),
                                     'confidence': original_stages[-1]['confidence'] if original_stages else None,
                                     'stages': stages, 'targets': [],
                                     'sharedHeader': original.get('source') == 'shared_printed_header'}
                review = w8_review(cell.get('w8_review') or physical_cell.get('w8_review'))
                if review and not cell.get('filled_by') and (saved.get('final') or {}).get('state') != 'arrow':
                    cells[identifier]['w8Review'] = review
                if saved.get('final'):
                    final = saved['final']
                    value = str(final.get('value') or '') if final.get('present') else ''
                    confidence = cell.get('conf') if value and cell.get('source') in (
                        'page_w8_corrected', 'cell_w8_corrected', 'row_w8_corrected') else None
                    if confidence is None and value:
                        matching = [stage['confidence'] for stage in original_stages
                                    if stage['value'] == value and stage['confidence'] is not None]
                        confidence = max(matching) if matching else None
                    cells[identifier].update(currentText=value, currentConfidence=number(confidence))
                positions[row, col] = identifier
                raw_cells[identifier] = {**cell, '_physical_final': saved['final']} if saved.get('final') else cell
                identifiers.append(identifier)
                boxes.append(box)
            if geometry:
                display_cells = printed_display_cells(page, table_dir.name, geometry, page_words)
                cells.update(display_cells)
                identifiers.extend(display_cells)
                boxes.extend(cell['box'] for cell in display_cells.values())
                display_ids = list(display_cells)
            else:
                display_ids = []
            if boxes:
                page_tables.append({'id': table_dir.name, 'box': union_box(boxes),
                                    'cells': list(positions.values()) + display_ids})
                tables[page_dir.name, table_dir.name] = {'positions': positions, 'names': names,
                    'header': arrows.get('header_row', 0), 'cells': arrow_cells}
        words = []
        for item in page_words:
            box = bbox(item.get('bbox'))
            if box:
                words.append({'box': box, 'text': str(item.get('text') or ''),
                              'confidence': number(item.get('conf')), 'cell': word_cell(box, identifiers, cells)})
        pages.append({'width': width, 'height': height, 'imageDigest': image_digest,
                      'tables': page_tables, 'words': words})
    return pages, cells, tables, raw_cells


def stage_records(run):
    result = {}
    for stage, filename in STAGES:
        latest_file = run / 'latest_w8' / {'W7': 'records_w7.csv', 'W8': 'records_corrected.csv'}.get(stage, '')
        path = latest_file if latest_file.is_file() else run / filename
        index = defaultdict(list)
        for record in read_records(path):
            key = (record.get('_page'), record.get('_table'), record.get('_row'))
            index[key].append(record)
        result[stage] = index
    return result


def record_source(record, table, cells, mapping, headers, group_count):
    explicit = object_value(record.get('_source_record_anchor'), {})
    if explicit:
        if (isinstance(explicit.get('page'), int) and bbox(explicit.get('bbox'))
                and explicit['page'] == page_number(record.get('_page'))):
            expansion = explicit.get('expansion')
            if expansion and not isinstance(expansion, dict):
                return None
            return {'box': explicit['bbox'], 'panel': None, 'expansion': expansion}
        return None
    if '_source_record_anchor' in record:
        return None
    if not table:
        return None
    try:
        row = int(record['_row'])
    except (ValueError, TypeError, KeyError):
        return None
    names = {normalized_name(header) for header in headers}
    fields = (('PLANT', 'F_1M', 'NEW') if 'PLANT' in names else
              ('QUAD', 'SP_CODE', 'WET_WT') if 'WET_WT' in names else
              ('DIST', 'C_P_T', 'F_1M', 'F_SFC', 'SFC_LONG', 'MEAN_F', 'DEPTH') if 'C_P_T' in names else
              ('COUNT', 'SIZE') if {'COUNT', 'SIZE'} <= names else ())
    boxes = []
    for field in fields:
        for r, col, kind in source_routes(field, record, table, mapping):
            identifier = table['positions'].get((r, col))
            if kind == 'cell' and identifier:
                boxes.append(cells[identifier]['box'])
    if not boxes:
        return None
    expanded = str(record.get('_expanded_from') or '')
    expansion = None
    if expanded:
        field, separator, _ = expanded.partition('=')
        if not separator or field not in record or not str(record[field]).strip():
            return None
        expansion = {'field': field, 'value': str(record[field]).strip().casefold(), 'source': expanded}
    elif group_count > 1 and not record.get('_panel_column') and record.get('SOURCE_ENTRY'):
        expansion = {'field': 'COUNT/SIZE', 'literal': str(record['SOURCE_ENTRY']),
                     'value': f"{record.get('COUNT') or ''}({record.get('SIZE') or ''})"}
    return {'box': union_box(boxes), 'panel': None, 'expansion': expansion}


def stage_record(index, record, final_group, ordinal):
    key = (record.get('_page'), record.get('_table'), record.get('_row'))
    matches = index.get(key, [])
    if len(matches) == 1:
        return matches[0]
    panel = record.get('_panel_column')
    if panel:
        matches = [item for item in matches if item.get('_panel_column') == panel]
        if len(matches) == 1:
            return matches[0]
    matches = index.get(key, [])
    expanded = record.get('_expanded_from')
    if expanded and len(matches) == len(final_group) and all(item.get('_expanded_from') == expanded for item in matches):
        return matches[ordinal]
    return {}


def date_parts(value):
    for fmt in ('%m/%d/%Y', '%m/%d/%y', '%Y-%m-%d'):
        try:
            result = datetime.strptime(str(value).strip(), fmt).date()
            return result.year, result.month, result.day
        except ValueError:
            pass
    return None


def same_value(field, left, right):
    if field == 'DATE':
        a, b = date_parts(left), date_parts(right)
        return bool(a and b and a == b)
    return str(left or '').strip().casefold() == str(right or '').strip().casefold()


def recorded_changes(run):
    changes = read_json(run / 'established_rule_audit.json', [])
    corrections = read_json(run / 'corrections.json', {})
    if not isinstance(changes, list):
        changes = []
    if isinstance(corrections, dict):
        changes += corrections.get('changes', [])
    return changes


def metadata_change(changes, record, field, before, after):
    found = []
    for change in changes:
        if change.get('page', change.get('_page')) != record.get('_page'):
            continue
        table = change.get('table', change.get('_table'))
        row = change.get('row', change.get('_row'))
        if table not in (None, '', record.get('_table')) or row not in (None, '', record.get('_row'), int(record['_row'])):
            continue
        if change.get('column') != field:
            continue
        if same_value(field, change.get('before'), before) and same_value(field, change.get('after'), after):
            found.append(change)
    return found[-1] if found else None


def change_index(changes):
    result = defaultdict(list)
    for item in changes:
        page = item.get('page', item.get('_page'))
        table = item.get('table', item.get('_table'))
        row = item.get('row', item.get('_row'))
        field = item.get('column')
        if page is not None and table and row is not None and field:
            result[page, table, str(row), field, item.get('W')].append(item)
    return result


def stage_reading(stage, stage_row, stage_field, raw, changes, record, label):
    value = stage_row[stage_field]
    confidence, detail = None, None
    if stage == 'W7':
        state = object_value(stage_row.get('_states'), {}).get(stage_field, '')
        detail = state.replace('_', ' ') if state else None
        if value and not raw.get('filled_by'):
            if state.startswith('accepted_table') and value == raw.get('text_page'):
                confidence = raw.get('conf_page')
            elif state.startswith('accepted_cell') and value == raw.get('text_cell'):
                confidence = raw.get('conf_cell')
            elif value == raw.get('text'):
                confidence = raw.get('conf')
    if stage == 'W8':
        key = (record.get('_page'), record.get('_table'), record.get('_row'), stage_field, 'W8')
        matching = [item for item in changes.get(key, []) if same_value(stage_field, item.get('after'), value)]
        if matching:
            change = matching[-1]
            detail = f"{change.get('before', '')} → {value} · {change.get('rule', '').replace('_', ' ')}"
    if stage == 'W9' and stage_row.get('_expanded_from'):
        detail = 'Expanded from ' + stage_row['_expanded_from']
    return reading(label, value, confidence, detail)


def metadata_evidence(run, pages, cells):
    by_page = defaultdict(dict)
    entries = read_json(run / 'record_interpretation.json', [])
    if not isinstance(entries, list):
        return by_page
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('evidence'), list):
            continue
        page = page_number(entry.get('page'))
        if page is None or not 0 <= page < len(pages):
            continue
        for item in entry.get('evidence', []):
            if not isinstance(item, dict):
                continue
            field, accepted = item.get('field'), item.get('accepted')
            if not field or not accepted or item.get('ambiguous'):
                continue
            ids = []
            for candidate in item.get('candidates', []):
                box = bbox(candidate.get('bbox'))
                if not box or not same_value(field, candidate.get('value'), accepted):
                    continue
                identifier = f'p{page}_meta_{field}_{len(ids)}'
                if identifier in cells and cells[identifier]['box'] != box:
                    continue
                source_text = str(candidate.get('source_text') or '')
                conf = None
                matching_words = [word for word in pages[page]['words']
                                  if word['box'] == box and word['text'] == source_text]
                if len(matching_words) == 1:
                    conf = matching_words[0]['confidence']
                stages = [reading('Page OCR', source_text, conf),
                          reading('Page metadata', accepted, detail=candidate.get('method'))]
                cells[identifier] = {'page': page, 'table': 'page_text', 'row': -1, 'col': -1,
                    'box': box, 'text': source_text, 'confidence': conf, 'stages': stages, 'targets': []}
                ids.append(identifier)
            if ids:
                by_page[page][field] = (accepted, ids)
    return by_page


def anchored_source(anchor, route, pages, cells):
    if not isinstance(anchor, dict):
        return None
    page, box = anchor.get('page'), bbox(anchor.get('bbox'))
    if not isinstance(page, int) or not 0 <= page < len(pages) or not box:
        return None
    if not (0 <= box[0] < box[2] <= pages[page]['width'] and 0 <= box[1] < box[3] <= pages[page]['height']):
        return None
    table, row, col = anchor.get('table'), anchor.get('row'), anchor.get('col')
    if table and isinstance(row, int) and isinstance(col, int):
        identifier = cell_id(page, table, row, col)
        if identifier in cells and cells[identifier]['box'] == box:
            return identifier
    words = [word for word in pages[page]['words']
             if intersection_area(box, word['box']) >= .8 * (word['box'][2] - word['box'][0]) *
             (word['box'][3] - word['box'][1])]
    words.sort(key=lambda word: (word['box'][1], word['box'][0]))
    text = ' '.join(word['text'] for word in words)
    confidence = words[0]['confidence'] if len(words) == 1 and words[0]['box'] == box else None
    identity = hashlib.sha256(json.dumps(box, separators=(',', ':')).encode()).hexdigest()[:16]
    identifier = f'p{page}_source_{identity}'
    if identifier not in cells:
        stages = [reading('Page OCR', text, confidence)]
        if isinstance(route, dict) and route.get('method'):
            stages.append(reading('Header source', route.get('source_text'), detail=route['method'].replace('_', ' ')))
        cells[identifier] = {'page': page, 'table': table or 'page_text', 'row': row if row is not None else -1,
                             'col': col if col is not None else -1, 'box': box, 'text': text,
                             'confidence': confidence, 'stages': stages, 'targets': []}
    return identifier


def model_evidence(run):
    result = {}
    for call in read_jsonl(run / 'w10_latest' / 'header_calls.jsonl'):
        page = page_number(call.get('page'))
        if page is None:
            continue
        sources = {s['id']: s for s in call.get('sources', []) if isinstance(s, dict) and 'id' in s}
        decisions = []
        for decision in call.get('decisions', []):
            candidate = decision.get('candidate') or {}
            label = sources.get(candidate.get('label_id'), {})
            values = [sources.get(key, {}) for key in candidate.get('value_ids', [])]
            decisions.append({'field': candidate.get('field'), 'reason': decision.get('reason'),
                              'label': label.get('text'), 'labelBox': bbox(label.get('bbox')),
                              'values': [value.get('text') for value in values],
                              'valueBoxes': [bbox(value.get('bbox')) for value in values],
                              'accepted': (decision.get('entry') or {}).get('value')})
        result[str(page)] = {'model': call.get('model'), 'status': call.get('status'),
                             'cacheHit': call.get('cache_hit'), 'promptTokens': call.get('prompt_eval_count'),
                             'responseTokens': call.get('eval_count'), 'response': call.get('response'),
                             'decisions': decisions}
    return result


def source_routes(field, record, table, mapping):
    if not table:
        return []
    try:
        row = int(record['_row'])
    except (ValueError, TypeError, KeyError):
        return []
    names, positions, header = table['names'], table['positions'], table['header']
    explicit = object_value(record.get('_field_source_columns'), {}).get(field)
    if isinstance(explicit, dict):
        col = explicit.get('grid_column')
        source = explicit.get('source_column')
        if not isinstance(col, int) and isinstance(source, int):
            col = source
        if not isinstance(col, int) and isinstance(source, str):
            col = names.get(source)
        source_row = explicit.get('source_row', row)
        if explicit.get('source') == 'panel_header':
            source_row = explicit.get('source_header_row', source_row)
            col = explicit.get('source_header_grid_column', col)
        elif (source_row != row and row_number(source_row) is not None and
              row_number(object_value(record.get('_filled_from'), {}).get(field)) == row_number(source_row)):
            source_row = row
        if isinstance(col, int) and isinstance(source_row, int) and (source_row, col) in positions:
            return [(source_row, col, 'header' if source_row != row else 'cell')]
        return []
    sources = object_value(record.get('_source_columns'), [])
    panel = record.get('_panel_column')
    if panel and len(sources) >= 3 and panel in names:
        panel_col = names[panel]
        size_col = names.get(sources[2])
        if field == 'SP_CODE' and sources[0] in names:
            return [(row, names[sources[0]], 'cell')]
        if field == 'COUNT':
            return [(row, panel_col, 'cell')]
        if field == 'SIZE' and size_col is not None:
            return [(row, size_col, 'cell')]
        if field in ('QUAD', 'SIDE') and header > 0:
            col = panel_col if field == 'QUAD' else size_col
            candidate = table['cells'].get((header - 1, col), {})
            text = str(candidate.get('text') or '').strip().upper()
            pattern = r'Q\s*\d+' if field == 'QUAD' else r'(OFF|ON|IN|OUT|I|O)'
            if col is not None and re.fullmatch(pattern, text):
                return [(header - 1, col, 'header')]
    source_map = mapping.get('source_column_mappings', {})
    field_map = mapping.get('mapping', {})
    scope = record.get('_page', '') + '/' + record.get('_table', '') + '/'
    if len(sources) == 2 and source_map.get(scope + sources[1]) == 'SOURCE_ENTRY':
        if field == 'SP_CODE' and sources[0] in names:
            return [(row, names[sources[0]], 'cell')]
        if field in ('COUNT', 'SIZE') and sources[1] in names:
            return [(row, names[sources[1]], 'cell')]
        if field == 'TRANSECT' and sources[1] in names:
            return [(header, names[sources[1]], 'header')]
        return []
    matches = []
    for source in sources or names:
        if source not in names:
            continue
        mapped = source_map.get(scope + source)
        hand = (field_map.get(source) or {}).get('hand')
        if field in (source, mapped, hand):
            matches.append(names[source])
    if not matches and field in names and (not sources or field in sources):
        matches.append(names[field])
    return [(row, matches[0], 'cell')] if len(set(matches)) == 1 else []


def historical_references(run, headers, records, columns):
    result = defaultdict(list)
    for item in read_json(run / 'comparison_rows.json', []):
        if not str(item.get('status', '')).startswith('manually_linked'):
            continue
        try:
            row = int(item['extracted_source_row']) - 4
            source_row = int(item['reference_source_row'])
        except (ValueError, TypeError, KeyError):
            continue
        if not 0 <= row < len(records) or source_row < 2:
            continue
        record = records[row]
        if any(str(item.get('ext_' + key, '')) != str(record.get(key, ''))
               for key in ('_page', '_table', '_row')):
            continue
        for col, (header, source_index) in enumerate(zip(headers, columns)):
            key = 'hand_' + normalized_name(header)
            extracted_key = 'ext_' + normalized_name(header)
            if key not in item or extracted_key not in item or source_index is None:
                continue
            field = list(record)[source_index]
            if same_value(normalized_name(header), item[extracted_key], record.get(field)):
                result[f'{row}:{col}'].append({'value': str(item[key] or ''), 'sourceRow': source_row,
                    'detail': 'Historical manually linked reference row'})
    return dict(result)


def build_evidence(run: Path, headers: list[str], rows: list[list[str]]) -> dict:
    run = Path(run)
    records = read_records(run / 'records_7_final.csv')
    if len(records) != len(rows):
        raise ValueError('Final records and worksheet rows differ')
    source_headers = list(records[0]) if records else []
    columns = source_columns(headers, source_headers) if records else [None] * len(headers)
    view = run / 'latest_w8' if (run / 'latest_w8' / 'page_0').is_dir() else run
    pages, cells, tables, raw_cells = load_pages(view)
    metadata = metadata_evidence(run, pages, cells)
    mapping = read_json(run / 'column_map.json', {})
    stages = stage_records(run)
    edges = native_edges(tables, raw_cells, cells, stages['W8'])
    changes = recorded_changes(run)
    changes_by_cell = change_index(changes)
    decisions = {}
    for decision in read_jsonl(run / 'w10_latest' / 'field_decisions.jsonl'):
        try:
            decisions[int(decision['index'])] = decision
        except (ValueError, TypeError, KeyError):
            continue
    final_groups = defaultdict(list)
    for record in records:
        group_key = (record.get('_page'), record.get('_table'), record.get('_row'))
        final_groups[group_key].append(record)
    ordinals = defaultdict(int)
    links, history, row_pages, row_sources, candidates, overridden = {}, {}, [], [], {}, set()
    for row_index, record in enumerate(records):
        page = page_number(record.get('_page'))
        if page is None or not 0 <= page < len(pages):
            page = None
        row_pages.append(page)
        table_name = record.get('_table')
        table = tables.get((record.get('_page'), table_name))
        group_key = (record.get('_page'), table_name, record.get('_row'))
        row_sources.append(record_source(record, table, cells, mapping, headers, len(final_groups[group_key])))
        ordinal = ordinals[group_key]
        ordinals[group_key] += 1
        stage_rows = {stage: stage_record(index, record, final_groups[group_key], ordinal)
                      for stage, index in stages.items()}
        anchors = object_value(record.get('_source_anchor'), {})
        has_anchors = '_source_anchor' in record
        for col_index, source_index in enumerate(columns):
            key = f'{row_index}:{col_index}'
            field = source_headers[source_index] if source_index is not None else normalized_name(headers[col_index])
            value = rows[row_index][col_index]
            routes = [] if has_anchors else source_routes(field, record, table, mapping)
            source_field = field
            if not has_anchors and not routes and field in ('YEAR', 'MONTH'):
                parts = date_parts(record.get('DATE', ''))
                if parts and str(value).isdigit() and int(value) == parts[0 if field == 'YEAR' else 1]:
                    source_field = 'DATE'
                    routes = source_routes(source_field, record, table, mapping)
            source_ids = []
            route_kind = None
            if has_anchors:
                selected_anchor = anchors.get(field) or anchors.get(normalized_name(headers[col_index]))
                if not selected_anchor and field in ('YEAR', 'MONTH'):
                    parts = date_parts(record.get('DATE', ''))
                    if parts and str(value).isdigit() and int(value) == parts[0 if field == 'YEAR' else 1]:
                        selected_anchor = anchors.get('DATE')
                        source_field = 'DATE'
                routes_by_field = object_value(record.get('_field_source_columns'), {})
                identifier = anchored_source(selected_anchor, routes_by_field.get(field), pages, cells)
                if identifier:
                    source_ids.append(identifier)
                    route_kind = {'cell': 'cell', 'panel_header': 'header', 'page_metadata': 'metadata'}.get(
                        selected_anchor.get('kind'))
                    if route_kind == 'cell' and table and selected_anchor.get('table') == table_name:
                        routes = [(selected_anchor['row'], selected_anchor['col'], 'cell')]
                if not source_ids and table:
                    w8 = stage_rows.get('W8') or {}
                    native_links = object_value(w8.get('_filled_from'), {})
                    col = table['names'].get(field)
                    row = row_number(record.get('_row'))
                    identifier = table['positions'].get((row, col))
                    if (field in native_links and identifier in edges and
                            same_value(field, w8.get(field), record.get(field))):
                        source_ids.append(identifier)
                        routes = [(row, col, 'cell')]
                        route_kind = 'cell'
            for source_row, source_col, kind in routes:
                identifier = table['positions'].get((source_row, source_col))
                if identifier:
                    source_ids.append(identifier)
                    route_kind = kind
            change = None
            if not has_anchors and not source_ids and page is not None:
                meta_field = source_field
                meta = metadata.get(page, {}).get(meta_field)
                if field in ('YEAR', 'MONTH') and source_field == field:
                    meta_field = 'DATE'
                    meta = metadata.get(page, {}).get(meta_field)
                    parts = date_parts(meta[0]) if meta else None
                    if not parts or not str(value).isdigit() or int(value) != parts[0 if field == 'YEAR' else 1]:
                        meta = None
                elif meta and not same_value(meta_field, meta[0], record.get('DATE') if source_field != field else value):
                    change = metadata_change(changes, record, meta_field, meta[0], value)
                    if not change:
                        meta = None
                if meta:
                    source_ids.extend(meta[1])
                    route_kind = 'metadata'
            source_ids = list(dict.fromkeys(source_ids))
            if source_ids:
                links[key] = source_ids
                for identifier in source_ids:
                    if key not in cells[identifier]['targets']:
                        cells[identifier]['targets'].append(key)
            events = []
            if source_ids:
                primary = cells[source_ids[0]]
                events.extend(primary['stages'])
                if source_ids[0] in edges:
                    edge = edges[source_ids[0]]
                    source_cell = cells.get(edge['sourceId'])
                    if source_cell:
                        source_text = source_cell.get('currentText', source_cell.get('text'))
                        events.append(reading('Arrow source', source_text,
                                              detail=f"Copied from grid row {source_cell['row']}"))
            if route_kind == 'cell' and routes and table:
                names = table['names']
                source_col = routes[0][1]
                source_name = next((name for name, index in names.items() if index == source_col), None)
                for stage, stage_row in stage_rows.items():
                    if not stage_row or not source_name:
                        continue
                    stage_field = source_name if source_name in stage_row else field if field in stage_row else None
                    if not stage_field:
                        continue
                    label = f'{stage} · {source_field}' if source_field != field else stage
                    raw = raw_cells.get(source_ids[0], {}) if source_ids else {}
                    events.append(stage_reading(stage, stage_row, stage_field, raw, changes_by_cell, record, label))
            elif route_kind == 'header':
                events.append(reading('Panel heading', cells[source_ids[0]]['text'], detail='Value derived from the printed panel heading'))
            if change:
                events.append(reading(change.get('W') or 'Recorded change', change.get('after'),
                                      detail=f"{change.get('before')} → {change.get('after')} · {change.get('rule', '')}"))
            if source_field != field or field in ('YEAR', 'MONTH') and route_kind == 'metadata':
                if source_ids:
                    events.append(reading('Date component', value, detail='Derived from DATE'))
            if not source_ids:
                events.append(reading('Source link', '', detail='No unique detected source is recorded for this field'))
            decision = decisions.get(row_index, {})
            if (decision.get('page') == record.get('_page') and decision.get('table') == table_name
                    and str(decision.get('row')) == str(record.get('_row'))):
                info = decision.get('fields', {}).get(field)
                if isinstance(info, dict):
                    if (info.get('before') != info.get('after') and
                            not same_value(field, info.get('before'), info.get('after'))):
                        overridden.add(key)
                    detail = str(info.get('reason') or '').replace('_', ' ')
                    site_guard = info.get('site_guard') or {}
                    if site_guard.get('reason') not in (None, 'unchanged', 'direct_or_no_identified_scope'):
                        detail += ' · Site safeguard: ' + site_guard['reason'].replace('_', ' ')
                    events.append(reading('W10 field decision', info.get('after'), detail=detail))
                    considered = []
                    for entry in [*(info.get('entries') or []), *(site_guard.get('local_conflicts') or [])]:
                        if isinstance(entry, dict) and bbox(entry.get('evidence_bbox')):
                            considered.append({'page': page, 'box': bbox(entry['evidence_bbox']),
                                               'value': entry.get('value'), 'reason': entry.get('reason') or entry.get('kind')})
                    if considered:
                        candidates[key] = considered
            events.append(reading('W11', value, detail='Final worksheet value'))
            history[key] = events
    propagation = attach_propagation(edges, cells, links, overridden)
    return {'pages': pages, 'cells': cells, 'links': links, 'history': history, 'rowPages': row_pages,
            'rowSources': row_sources, 'pageModels': model_evidence(run), 'outputCandidates': candidates,
            'references': historical_references(run, headers, records, columns), 'propagation': propagation}
