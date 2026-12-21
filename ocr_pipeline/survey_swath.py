import json

import re

from collections import defaultdict

from .confidence_policy import decide as confidence_decide

from .null_policy import is_null

from .common import load_json, norm_label

from .survey_kelp import _overlap_fraction

SPECIES_HEADERS = {'SP_CODE', 'SPECIES_CODE', 'SPECIESCODE'}


TRANSECT_HEADERS = {'TR', 'TRANSECT', 'TRANSECT_NUMBER'}


LEGEND_VALUES = {
    'CODE', 'COUNT', 'COUNTS', 'LEGEND', 'NOTE', 'NOTES', 'OFFSHORE', 'INSHORE',
    'SIZE', 'SPECIES', 'SPECIESCODE', 'SPECIES_CODE', 'SP_CODE', 'SUBTOTAL', 'TOTAL',
    'TOTAL_COUNT', 'TOTAL_COUNTS',
}


def _source_column(names, accepted_names):
    matches = [(column, name) for column, name in names.items()
               if norm_label(name) in accepted_names]
    return matches[0] if len(matches) == 1 else (None, '')


def _species_source_column(names, info):
    matches = [(column, name) for column, name in names.items()
               if norm_label(name) in SPECIES_HEADERS]
    cells = info.get('cells') or {}
    header_row = int((info.get('grid') or {}).get('header_row', 0) or 0)
    for column, name in names.items():
        if norm_label(name) != 'CODE':
            continue
        upper_text = ' '.join(str(cells.get((row, column), {}).get('text') or '')
                              for row in range(max(0, header_row)))
        if re.search(r'\bSPECIES\b', upper_text, re.I):
            matches.append((column, name))
    return matches[0] if len(matches) == 1 else (None, '')


def _transect_source_column(names, info):
    column, name = _source_column(names, TRANSECT_HEADERS)
    if column is not None:
        return column, name
    cells = info['cells']
    candidates = [(col, label) for col, label in names.items() if label.startswith('COL_') and any(
        norm_label(cells.get((row, col), {}).get('text', '')) in TRANSECT_HEADERS
        for row in range(info['grid']['header_row']))]
    return candidates[0] if len(candidates) == 1 else (None, '')


def _legend_evidence(info, row, species_key):
    if species_key not in {'KELPS', 'MOLLUSCS'}:
        return []
    source_texts = [str(info['cells'].get((row, col), {}).get('text_page') or '').strip()
                    for col in sorted(info['names'])]
    text = ' '.join(source_texts)
    has_categories = all(re.search(rf'\b{label}\b', text, re.I) for label in ('KELPS', 'MOLLUSCS'))
    has_instructions = re.search(r'\bcount\s+diseased\b.*\brecord\s+separately\b', text, re.I)
    return [source for source in source_texts if source] if has_categories or has_instructions else []


def deduplicate_swath_observations(records, tables):
    page_tables = defaultdict(set)
    for record in records:
        page_tables[record['_page']].add(record['_table'])
    geometry = {}
    groups = defaultdict(list)
    for index, record in enumerate(records):
        page, table, row = record['_page'], record['_table'], int(record['_row'])
        if len(page_tables[page]) < 2:
            continue
        key = (page, table)
        info = tables[key]
        if key not in geometry:
            crop = load_json(info['table_dir'] / 'crop.json')
            x1, y1, x2, y2 = crop['bbox']
            geometry[key] = crop['offset'], (x2-x1)*(y2-y1)
        (ox, oy), area = geometry[key]
        panel = json.loads(record['_panel_side_route'])
        heading = re.sub(r'[^A-Z0-9]', '', panel['source_panel_heading'].upper())
        if not heading:
            continue
        sources = json.loads(record['_field_source_columns'])
        boxes = {}
        for field in ('SP_CODE', 'COUNT', 'SIZE'):
            cell = info['cells'].get((row, sources[field]['grid_column']), {})
            bbox = cell.get('bbox') or []
            if len(bbox) == 4:
                boxes[field] = [coord + shift for coord, shift in zip(bbox, (ox, oy, ox, oy))]
        if len(boxes) == 3:
            groups[page, heading, record['SIDE']].append((area, index, table, row, boxes))
    excluded, audit = set(), []
    for (page, heading, side), group in groups.items():
        retained = []
        for _, index, table, row, boxes in sorted(group):
            for kept_table, kept_row, kept_boxes in retained:
                if table == kept_table:
                    continue
                overlaps = {field: _overlap_fraction(box, kept_boxes[field]) for field, box in boxes.items()}
                if all(value >= .8 for value in overlaps.values()):
                    excluded.add(index)
                    audit.append({'page': page, 'table': table, 'row': row,
                                  'issue': 'overlapping_swath_panel_observation_deduplicated',
                                  'reason': 'same_physical_species_and_panel_cells',
                                  'kept_table': kept_table, 'kept_row': kept_row,
                                  'panel_heading': heading, 'side': side, 'overlap_fractions': overlaps,
                                  'source_page_boxes': boxes, 'kept_page_boxes': kept_boxes})
                    break
            else:
                retained.append((table, row, boxes))
    return [record for index, record in enumerate(records) if index not in excluded], audit


def _panel_pairs(names):
    pairs = []
    for column, name in sorted(names.items()):
        count = re.fullmatch(r'COUNT(?:_(\d+))?', norm_label(name))
        if not count:
            continue
        size_column = column + 1
        size_name = names.get(size_column, '')
        size = re.fullmatch(r'SIZE(?:_(\d+))?', norm_label(size_name))
        if size and count.group(1) == size.group(1):
            pairs.append((column, size_column, name, size_name))
    return pairs


def _panel_heading(info, columns):
    grid = info.get('grid') or {}
    header_row = int(grid.get('header_row', 0) or 0)
    cells = info.get('cells') or {}
    values = []
    for row in range(max(0, header_row)):
        for column in columns:
            value = str(cells.get((row, column), {}).get('text') or '').strip()
            if value and value not in values:
                values.append(value)
    return ' '.join(values)


def _panel_side(heading):
    text = str(heading or '').upper().replace('\u2010', '-').replace('\u2011', '-')
    text = text.replace('\u2012', '-').replace('\u2013', '-').replace('\u2014', '-')
    compact = re.sub(r'[^A-Z0-9]+', '', text)
    explicit = {
        'IN20': 'IN 20', 'INSHORE20': 'IN 20',
        'IN40': 'IN 40', 'INSHORE40': 'IN 40',
        'OFF20': 'OFF 20', 'OFFSHORE20': 'OFF 20',
        'OFF40': 'OFF 40', 'OFFSHORE40': 'OFF 40',
    }
    for token, side in explicit.items():
        if token in compact:
            return side
    inshore = bool(re.search(r'\bINSHORE\b', text))
    offshore = bool(re.search(r'\bOFFSHORE\b', text))
    ranges = {
        'IN 20': r'(?<!\d)0\s*[-/]\s*20\s*M?(?!\d)',
        'IN 40': r'(?<!\d)20\s*[-/]\s*40\s*M?(?!\d)',
        'OFF 40': r'(?<!\d)40\s*[-/]\s*20\s*M?(?!\d)',
        'OFF 20': r'(?<!\d)20\s*[-/]\s*0\s*M?(?!\d)',
    }
    matches = [side for side, pattern in ranges.items() if re.search(pattern, text)]
    if len(matches) != 1:
        return ''
    side = matches[0]
    if side.startswith('IN') and inshore and not offshore:
        return side
    if side.startswith('OFF') and offshore and not inshore:
        return side
    return ''


def _cell_value(base, info, row, column, name, original_export_policy):
    cell = (info.get('cells') or {}).get((row, column))
    if cell is None:
        text = str(base.get(name, '') or '')
        cell = {'text': text}
    else:
        text = str(cell.get('text') or '')
    if not text.strip():
        return '', 'blank', cell
    if original_export_policy is None:
        return text.strip(), 'accepted', cell
    accepted, status, _ = confidence_decide(cell, original_export_policy)
    return str(accepted or '').strip(), status, cell


def _shaft_transcript_evidence(info, row, column, value, cell):
    if not re.fullmatch(r'[0-9]+-?', value) or cell.get('filled_by'):
        return {}
    if str(cell.get('text_page') or '').strip() == value and float(cell.get('conf_page') or 0) >= .5:
        return {}
    table_dir = info.get('table_dir')
    bbox = cell.get('bbox') or []
    if table_dir is None or len(bbox) != 4:
        return {}
    if '_swath_arrow_evidence' not in info:
        path = table_dir / 'arrows.json'
        info['_swath_arrow_evidence'] = load_json(path) if path.is_file() else {}
    arrows = info['_swath_arrow_evidence']
    decision = next((item for item in arrows.get('decisions', []) if item.get('row') == row and item.get('col') == column), {})
    if (decision.get('state') != 'barrier' or
            decision.get('unresolved_reason') != 'low_confidence_non_arrow_reading_blocks_value_inheritance' or
            str(decision.get('source_text') or decision.get('text') or '').strip() != value):
        return {}
    top, bottom = float(bbox[1]), float(bbox[3])
    shaft_runs = [run for run in arrows.get('runs', []) if run.get('col') == column and
                  min(bottom, run['y2']) - max(top, run['y1']) >= .2*(bottom-top)]
    if not shaft_runs:
        return {}
    reliable_body_transects = sorted({str(entry.get('text_page') or '').strip()
                                    for (r, c), entry in info['cells'].items()
                                    if c == column and r > info['grid']['header_row'] and
                                    not entry.get('filled_by') and float(entry.get('conf_page') or 0) >= .5 and
                                    re.fullmatch(r'[0-9]+', str(entry.get('text_page') or '').strip())})
    return {'raw_transect': value, 'raw_cell': cell, 'arrow_barrier': decision,
            'same_column_shaft_runs': shaft_runs, 'reliable_body_transects': reliable_body_transects}


def _count_value(value):
    text = str(value or '').strip()
    if re.fullmatch(r'\d+', text):
        return text
    match = re.fullmatch(r'\(\s*(\d+)\s*\)', text)
    return match.group(1) if match else ''


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def interpret_swath_row(base, info, page_metadata, original_export_policy):
    names = info.get('names') or {}
    grid = info.get('grid') or {}
    page = str(base.get('_page') or (info.get('page_dir').name if info.get('page_dir') else ''))
    table = str(base.get('_table') or (info.get('table_dir').name if info.get('table_dir') else ''))
    routes = {}
    audit = []
    observations = []
    row_text = base.get('_row')
    try:
        row = int(row_text)
    except (TypeError, ValueError):
        return observations, routes, [{'page': page, 'table': table,
                                       'issue': 'non_observation_swath_row',
                                       'reason': 'missing_or_invalid_source_row',
                                       'source_row': row_text}]
    if info.get('metadata_only'):
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'non_observation_swath_table', 'reason': 'metadata_only_table'})
        return observations, routes, audit
    species_column, species_name = _species_source_column(names, info)
    transect_column, transect_name = _transect_source_column(names, info)
    pairs = _panel_pairs(names)
    if species_column is None:
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'non_observation_swath_row',
                      'reason': 'missing_or_ambiguous_species_code_column'})
    else:
        routes[f'{page}/{table}/{species_name}'] = 'SP_CODE'
    if transect_column is not None:
        routes[f'{page}/{table}/{transect_name}'] = 'TRANSECT'
    elif len([name for name in names.values() if norm_label(name) in TRANSECT_HEADERS]) > 1:
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'unresolved_swath_transect_source',
                      'reason': 'ambiguous_physical_transect_column'})
    if not pairs:
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'non_observation_swath_table',
                      'reason': 'no_adjacent_count_size_pairs'})
    panel_routes = []
    for count_column, size_column, count_name, size_name in pairs:
        routes[f'{page}/{table}/{count_name}'] = 'COUNT'
        routes[f'{page}/{table}/{size_name}'] = 'SIZE'
        heading = _panel_heading(info, (count_column, size_column))
        side = _panel_side(heading)
        panel_routes.append({'count_source_column': count_name,
                             'count_grid_column': count_column,
                             'size_source_column': size_name,
                             'size_grid_column': size_column,
                             'source_panel_heading': heading,
                             'SIDE': side,
                             'status': 'mapped' if side else 'unknown_panel_heading'})
    if panel_routes:
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'swath_panel_side_routes', 'routes': panel_routes})
    if species_column is None:
        return observations, routes, audit
    species, species_status, species_cell = _cell_value(
        base, info, row, species_column, species_name, original_export_policy)
    source_texts = {}
    has_measurement = False
    parsed = []
    for count_column, size_column, count_name, size_name in pairs:
        count_raw, count_status, count_cell = _cell_value(
            base, info, row, count_column, count_name, original_export_policy)
        size_raw, size_status, size_cell = _cell_value(
            base, info, row, size_column, size_name, original_export_policy)
        count_present = bool(count_raw) and not is_null(count_raw)
        size_present = bool(size_raw) and not is_null(size_raw)
        has_measurement = has_measurement or count_present or size_present
        parsed.append((count_column, size_column, count_name, size_name,
                       count_raw if count_present else '', size_raw if size_present else '',
                       count_status, size_status, count_cell, size_cell))
        source_texts[count_name] = count_raw
        source_texts[size_name] = size_raw
    species_key = norm_label(species)
    legend = _legend_evidence(info, row, species_key)
    if not species or is_null(species):
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'non_observation_swath_row',
                      'reason': 'missing_species_code_with_entries' if has_measurement else 'blank_row',
                      'source_values': source_texts,
                      'species_policy_status': species_status})
        return observations, routes, audit
    if legend or species_key in LEGEND_VALUES or species_key.startswith('TOTAL_'):
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'non_observation_swath_row', 'reason': 'legend_or_header_row',
                      'species_text': species, 'legend_page_readings': legend})
        return observations, routes, audit
    if not pairs:
        return observations, routes, audit
    transect = ''
    transect_status = 'not_available'
    shaft_evidence = {}
    if transect_column is not None:
        transect, transect_status, transect_cell = _cell_value(
            base, info, row, transect_column, transect_name, original_export_policy)
        shaft_evidence = _shaft_transcript_evidence(info, row, transect_column, transect, transect_cell)
        if shaft_evidence:
            transect = ''
    if not transect or is_null(transect):
        page_transect = str((page_metadata or {}).get('TRANSECT') or '').strip()
        if shaft_evidence:
            transect = page_transect if shaft_evidence['reliable_body_transects'] == [page_transect] else ''
            audit.append({'page': page, 'table': table, 'row': row,
                          'issue': 'rejected_swath_transect_shaft_reading', 'source_column': transect_name,
                          'page_transect': page_transect, 'resolved_transect': transect, **shaft_evidence})
        else:
            transect = page_transect
        transect_status = 'explicit_page_header' if transect else 'unresolved'
    site = str((page_metadata or {}).get('SITE') or '').strip()
    emitted = False
    for (count_column, size_column, count_name, size_name, count_raw, size_raw,
         count_status, size_status, count_cell, size_cell), panel in zip(parsed, panel_routes):
        if not count_raw and not size_raw:
            audit.append({'page': page, 'table': table, 'row': row,
                          'issue': 'non_observation_swath_panel_entry',
                          'reason': 'blank_count_and_size', 'count_column': count_name,
                          'size_column': size_name, 'source_panel_heading': panel['source_panel_heading']})
            continue
        count = _count_value(count_raw)
        count_parse_status = 'literal_integer' if count else ('blank' if not count_raw else 'unparsed_literal')
        field_sources = {
            'SITE': {'source': 'page_metadata', 'field': 'SITE'},
            'TRANSECT': ({'source_column': transect_name, 'grid_column': transect_column}
                         if transect_column is not None and transect_status not in {
                             'blank', 'rejected', 'rejected_arrow', 'explicit_page_header', 'unresolved'}
                         else {'source': 'page_metadata' if transect else 'unresolved'}),
            'SP_CODE': {'source_column': species_name, 'grid_column': species_column},
            'SIDE': {'source_panel_heading': panel['source_panel_heading'],
                     'value': panel['SIDE'], 'status': panel['status']},
            'COUNT': {'source_column': count_name, 'grid_column': count_column},
            'SIZE': {'source_column': size_name, 'grid_column': size_column},
        }
        source_columns = [species_name]
        if transect_column is not None:
            source_columns.append(transect_name)
        source_columns.extend([count_name, size_name])
        item = base.copy()
        item.update({
            'SITE': site,
            'TRANSECT': transect,
            'SP_CODE': species,
            'SIDE': panel['SIDE'],
            'COUNT': count,
            'SIZE': size_raw,
            'SOURCE_ENTRY': count_raw,
            '_source_columns': _json(source_columns),
            '_field_source_columns': _json(field_sources),
            '_panel_side_route': _json(panel),
            '_authoritative_fields': _json(['SITE', 'TRANSECT', 'SP_CODE', 'SIDE', 'COUNT', 'SIZE',
                                             'SOURCE_ENTRY']),
            '_suppress_page_metadata': _json(['SITE', 'TRANSECT']),
            '_panel_column': count_name,
            '_count_parse_status': count_parse_status,
            '_transect_source_status': transect_status,
        })
        if not panel['SIDE']:
            item['_interpretation_status'] = 'unresolved_swath_panel_heading'
        elif count_raw and not count:
            item['_interpretation_status'] = 'unparsed_swath_count_entry'
        observations.append(item)
        emitted = True
        if count_raw and not count:
            audit.append({'page': page, 'table': table, 'row': row,
                          'issue': 'unparsed_swath_count_entry', 'source_column': count_name,
                          'value': count_raw, 'count_policy_status': count_status,
                          'source_panel_heading': panel['source_panel_heading'],
                          'SIDE': panel['SIDE']})
        if count_status.startswith('rejected') or size_status.startswith('rejected'):
            audit.append({'page': page, 'table': table, 'row': row,
                          'issue': 'swath_entry_excluded_by_confidence_policy',
                          'count_column': count_name, 'size_column': size_name,
                          'count_policy_status': count_status, 'size_policy_status': size_status})
    if not emitted:
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'non_observation_swath_row',
                      'reason': 'species_code_without_measurement_entries',
                      'species_text': species})
    if transect_column is None and not transect:
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'unresolved_swath_transect_source',
                      'reason': 'no_physical_or_explicit_page_transect'})
    if not site:
        audit.append({'page': page, 'table': table, 'row': row,
                      'issue': 'unresolved_swath_site_source',
                      'reason': 'no_explicit_page_site'})
    return observations, routes, audit

