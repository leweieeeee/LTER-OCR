import json

import re

from collections import Counter, defaultdict

from decimal import Decimal, InvalidOperation

from .common import norm_label

from .confidence_policy import decide as confidence_decide

from .null_policy import is_null

DISTANCE_HEADERS = {'DIST', 'DISTANCE', 'DISTANCE_M'}


SIDE_HEADERS = {'SIDE'}


SPECIES_HEADERS = {'SP_CODE', 'SPECIES', 'SPECIES_CODE', 'SPECIESCODE'}


SUBSTRATE_HEADERS = {'SUBSTRTE', 'SUBSTRATE'}


DEPTH_HEADERS = {'SAND_DEPTH'}


POSITION_HEADERS = {'POSITION'}


LEGEND_VALUES = {
    'CODE', 'DIST', 'DISTANCE', 'INSHORE', 'NOTES', 'NOTE', 'OFFSHORE', 'POSITION',
    'SAND_DEPTH', 'SIDE', 'SP_CODE', 'SPECIES', 'SPECIESCODE', 'SPECIES_CODE',
    'SUBSTRATE', 'SUBSTRTE', 'TOTAL', 'TOTALS', 'TRANSECT', 'TR',
}


AUTHORITATIVE_FIELDS = ['SITE', 'TRANSECT', 'DISTANCE', 'SIDE', 'SP_CODE', 'POSITION',
                        'SUBSTRTE', 'SAND_DEPTH', 'SOURCE_ENTRY']


def _text(info, row, column):
    return str((info.get('cells') or {}).get((row, column), {}).get('text') or '')


def _source_value(base, info, row, column, name, original_export_policy):
    cell = (info.get('cells') or {}).get((row, column))
    if cell is None:
        cell = {'text': base.get(name, '')}
    raw = str(cell.get('text') or '')
    if not raw.strip():
        return '', 'blank', cell
    if original_export_policy is None:
        return raw.strip(), 'accepted', cell
    accepted, status, _ = confidence_decide(cell, original_export_policy)
    return str(accepted or '').strip(), status, cell


def _source_name(cells, header_row, column):
    return str(cells.get((header_row, column), {}).get('text') or '').strip()


def _names_for_header(info, header_row):
    grid = info.get('grid') or {}
    cells = info.get('cells') or {}
    names = {}
    seen = {}
    for column in range(int(grid.get('n_cols') or 0)):
        text = _source_name(cells, header_row, column)
        name = norm_label(text) or f'COL_{column}'
        seen[name] = seen.get(name, 0) + 1
        names[column] = name if seen[name] == 1 else f'{name}_{seen[name]}'
    return names


def _header_field_columns(info, header_row):
    names = _names_for_header(info, header_row)
    columns = {}
    for field, accepted in (
        ('DISTANCE', DISTANCE_HEADERS), ('SIDE', SIDE_HEADERS),
        ('SP_CODE', SPECIES_HEADERS), ('SUBSTRTE', SUBSTRATE_HEADERS),
        ('SAND_DEPTH', DEPTH_HEADERS), ('POSITION', POSITION_HEADERS),
    ):
        matches = [(column, name) for column, name in names.items()
                   if norm_label(name) in accepted]
        if len(matches) == 1:
            columns[field] = matches[0]
    code_columns = [(column, name) for column, name in names.items()
                    if norm_label(name) == 'CODE']
    for column, name in code_columns:
        upper = ' '.join(_text(info, row, column) for row in range(max(0, header_row)))
        if re.search(r'\bSPECIES\b', upper, re.I):
            if 'SP_CODE' not in columns:
                columns['SP_CODE'] = (column, name)
            else:
                columns['SP_CODE'] = (None, '')
    return names, columns


def _panel_sides(text):
    value = str(text or '').upper()
    sides = set()
    if re.search(r'\bINSHORE\b', value):
        sides.add('I')
    if re.search(r'\bOFFSHORE\b', value):
        sides.add('O')
    return sides


def _panel_side(text):
    sides = _panel_sides(text)
    return next(iter(sides)) if len(sides) == 1 else ''


def _mixed_panel_headers(info, header_row):
    grid = info.get('grid') or {}
    cells = info.get('cells') or {}
    substrates = [column for column in range(int(grid.get('n_cols') or 0))
                  if norm_label(_text(info, header_row, column)) in SUBSTRATE_HEADERS]
    if not substrates:
        return []
    return [(column, _text(info, header_row, column).strip())
            for column in range(int(grid.get('n_cols') or 0))
            if len(_panel_sides(_text(info, header_row, column))) > 1]


def _horizontal_layout(info):
    grid = info.get('grid') or {}
    cells = info.get('cells') or {}
    n_rows = int(grid.get('n_rows') or 0)
    n_cols = int(grid.get('n_cols') or 0)
    candidates = []
    for header_row in range(n_rows):
        titles = [(column, _text(info, header_row, column).strip())
                  for column in range(n_cols)]
        panels = [(column, text, _panel_side(text)) for column, text in titles if _panel_side(text)]
        mixed_headers = _mixed_panel_headers(info, header_row)
        substrates = [column for column, text in titles
                      if norm_label(text) in SUBSTRATE_HEADERS]
        if not panels and not mixed_headers:
            continue
        paired = []
        used = set()
        for column, title, side in panels:
            nearby = [substrate for substrate in substrates
                      if substrate not in used and substrate == column + 1]
            if not nearby:
                nearby = [substrate for substrate in substrates
                          if substrate not in used and abs(substrate - column) == 1]
            if len(nearby) != 1:
                paired = []
                break
            substrate_column = nearby[0]
            used.add(substrate_column)
            paired.append({'side': side, 'title': title, 'species_column': column,
                           'substrate_column': substrate_column,
                           'species_header': title,
                           'substrate_header': _source_name(cells, header_row, substrate_column)})
        if len(paired) >= 2 or mixed_headers:
            names = _names_for_header(info, header_row)
            for panel in paired:
                panel['species_header'] = names.get(panel['species_column'], panel['species_header'])
                panel['substrate_header'] = names.get(panel['substrate_column'], panel['substrate_header'])
            candidates.append((header_row, paired))
    if not candidates:
        return None
    return max(candidates, key=lambda item: (len(item[1]), item[0]))


def _adjacent_point_indices(info, header_row, panels, policy):
    grid, cells = info['grid'], info['cells']
    columns, rows = grid.get('col_bounds', []), grid.get('row_bounds', [])
    if len(rows) != grid.get('n_rows') or len(columns) != grid.get('n_cols'):
        return {}
    reserved = {panel[field] for panel in panels for field in ('species_column', 'substrate_column')}
    evidence = {}
    for panel in panels:
        species_column = panel['species_column']
        column = species_column - 1
        if column < 0 or column in reserved:
            continue
        label = norm_label(_source_name(cells, header_row, column))
        if label and label not in DISTANCE_HEADERS | {'POINT', 'POINT_NO', 'POINT_NUMBER'}:
            continue
        left, right = columns[column]
        species_left, species_right = columns[species_column]
        if not (abs(right - species_left) <= 2 and 0 < right-left <= .28*(species_right-species_left)):
            continue
        values = defaultdict(list)
        for row in range(header_row+1, len(rows)):
            cell = cells.get((row, column), {})
            if cell.get('filled_by') or cell.get('frame_only_blank'):
                continue
            text = str(cell.get('text') or '').strip()
            if policy is not None:
                text, _, _ = confidence_decide(cell, policy)
            if re.fullmatch(r'[0-9]+', str(text or '')):
                values[row].append({'literal_index': str(text), 'source': 'observed_index_cell', 'bbox': cell.get('bbox', [])})
        for action in grid.get('index_actions', []):
            text = str(action.get('text') or '').strip()
            bbox = action.get('bbox') or []
            if action.get('action') != 'removed_index' or not re.fullmatch(r'[0-9]+', text) or len(bbox) != 4:
                continue
            center_x, center_y = (bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2
            if not left <= center_x < right:
                continue
            row = next((r for r in range(header_row+1, len(rows)) if rows[r][0] <= center_y < rows[r][1]), None)
            if row is not None:
                values[row].append({'literal_index': text, 'source': 's07_removed_index_box', 'bbox': bbox})
        unique = {row: entries[0] for row, entries in values.items()
                  if len({entry['literal_index'] for entry in entries}) == 1}
        sequence = Counter(int(entry['literal_index'])-row for row, entry in unique.items()).most_common(2)
        if not sequence:
            continue
        offset, support = sequence[0]
        if support < max(4, .35*(len(rows)-header_row-1), .7*len(unique)):
            continue
        evidence[species_column] = {'column': column, 'supporting_rows': support,
                                    'rows': {r: item for r, item in unique.items() if int(item['literal_index'])-r == offset}}
    return evidence


def _long_layout(info):
    grid = info.get('grid') or {}
    row_count = int(grid.get('n_rows') or 0)
    preferred = int(grid.get('header_row', 0) or 0)
    rows = sorted(range(row_count), key=lambda row: (row != preferred, row))
    candidates = []
    for header_row in rows:
        names, fields = _header_field_columns(info, header_row)
        if all(field in fields and fields[field][0] is not None
               for field in ('DISTANCE', 'SIDE', 'SP_CODE')):
            candidates.append((header_row, names, fields))
    return candidates[0] if candidates else None


def _parse_codes(value):
    text = str(value or '').strip()
    if text in {'.', '-', '\u2013', '\u2014', '\u2212'}:
        return [], True
    if not text:
        return None, False
    if not re.fullmatch(r'[A-Za-z]+(?:[\s,]+[A-Za-z]+)*', text):
        return None, False
    return re.split(r'[\s,]+', text), False


def _substrate_depth_marker(value):
    text = str(value or '').strip()
    match = re.fullmatch(r'S(?:\s*-\s*|\s+)(\d+(?:\.\d*)?|\.\d+)', text)
    if not match:
        return ''
    try:
        if Decimal(match.group(1)) <= 0:
            return ''
    except InvalidOperation:
        return ''
    return match.group(1)


def _same_depth(first, second):
    try:
        return Decimal(str(first).strip()) == Decimal(str(second).strip())
    except (InvalidOperation, ValueError):
        return False


def _parse_panel_entry(value):
    raw = str(value or '').strip()
    match = re.match(r'^(\d+)[\s,]+(.+)$', raw)
    if match:
        return match.group(1), match.group(2).strip(), 'separated'
    match = re.match(r'^(\d+)(?=[A-Za-z.\-\u2013\u2014\u2212])(.+)$', raw)
    if match:
        return match.group(1), match.group(2).strip(), 'concatenated'
    return '', raw, ''


def _metadata_value(page_metadata, field):
    return str((page_metadata or {}).get(field) or '').strip()


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _legend(value):
    return norm_label(value) in LEGEND_VALUES


def _audit_row(page, table, row, issue, **fields):
    return {'page': page, 'table': table, 'row': row, 'issue': issue, **fields}


def _emit_panel_observations(base, info, page_metadata, original_export_policy, page, table,
                             row, layout, panel, distance, distance_source, distance_status,
                             panel_value, substrate_value, depth_value='',
                             depth_source=None, position_value=''):
    observations = []
    audit = []
    raw, panel_status, panel_cell = panel_value
    raw = str(raw or '').strip()
    substrate, substrate_policy, substrate_cell = substrate_value
    substrate = str(substrate or '').strip()
    depth_value = str(depth_value or '').strip()
    code_source = panel.get('species_header') or panel.get('species_source_column', '')
    substrate_source = panel.get('substrate_header') or panel.get('substrate_source_column', '')
    raw_substrate = str(substrate_cell.get('text_before_arrow') or substrate_cell.get('text') or substrate).strip()
    marker_depth = (_substrate_depth_marker(substrate)
                    if panel.get('substrate_column') is not None else '')
    if marker_depth:
        substrate = 'S'
        if depth_value:
            if not _same_depth(depth_value, marker_depth):
                audit.append(_audit_row(page, table, row, 'conflicting_upc_substrate_depth_marker',
                                        substrate_source_text=raw_substrate,
                                        marker_depth=marker_depth, explicit_depth=depth_value,
                                        explicit_depth_source=depth_source))
        elif depth_source and depth_source.get('status') == 'unparsed_explicit_depth':
            audit.append(_audit_row(page, table, row, 'conflicting_upc_substrate_depth_marker',
                                    substrate_source_text=raw_substrate,
                                    marker_depth=marker_depth,
                                    explicit_depth=depth_source.get('literal', ''),
                                    explicit_depth_source=depth_source))
        else:
            depth_value = marker_depth
            depth_source = {
                'source_column': substrate_source,
                'grid_column': panel.get('substrate_column'),
                'method': 'literal_substrate_S_depth_marker',
                'source_text': raw_substrate,
                'parsed_value': marker_depth,
            }
    elif (substrate and re.search(r'\d', substrate) and re.search(r'[-\s]', substrate)):
        audit.append(_audit_row(page, table, row, 'unparsed_upc_substrate_depth_entry',
                                value=substrate, source_column=substrate_source,
                                grid_column=panel.get('substrate_column')))
    field_sources = {
        'SITE': {'source': 'page_metadata', 'field': 'SITE'},
        'TRANSECT': {'source': 'page_metadata', 'field': 'TRANSECT'},
        'DISTANCE': distance_source,
        'SIDE': ({'source_column': panel['side_source_column'],
                  'grid_column': panel.get('side_column'), 'literal': panel.get('title', ''),
                  'value': panel.get('side', '')}
                 if panel.get('side_source_column') else
                 {'source_panel_heading': panel.get('title') or panel.get('side_source_value', ''),
                  'value': panel.get('side', '')}),
        'SP_CODE': {'source_column': code_source,
                    'grid_column': panel.get('species_column')},
        'SUBSTRTE': {'source_column': substrate_source,
                     'grid_column': panel.get('substrate_column'),
                     'raw_text': raw_substrate},
    }
    if marker_depth:
        field_sources['SUBSTRTE'].update({'method': 'literal_substrate_S_depth_marker',
                                          'source_text': raw_substrate,
                                          'parsed_substrate': 'S'})
    source_columns = [value for value in (code_source, substrate_source) if value]
    if panel.get('distance_source_column'):
        source_columns.append(panel['distance_source_column'])
    if panel.get('side_source_column'):
        source_columns.append(panel['side_source_column'])
    if depth_source:
        field_sources['SAND_DEPTH'] = depth_source
        if depth_source.get('source_column'):
            source_columns.append(depth_source['source_column'])
    if panel.get('position_source_column'):
        field_sources['POSITION'] = {'source_column': panel['position_source_column'],
                                     'grid_column': panel.get('position_column')}
        source_columns.append(panel['position_source_column'])
    source_entry = raw
    site = _metadata_value(page_metadata, 'SITE')
    transect = _metadata_value(page_metadata, 'TRANSECT')
    parsed_index, code_text, index_method = _parse_panel_entry(raw)
    if panel.get('long_form'):
        code_text = raw
        index_method = ''
        parsed_index = ''
    if _legend(code_text):
        return observations, [_audit_row(page, table, row, 'non_observation_upc_panel_entry',
                                         reason='legend_or_header_entry', side=panel.get('side', ''),
                                         value=source_entry)]
    codes, explicit_null = _parse_codes(code_text)
    explicit_position = str(position_value or '').strip()
    if not raw:
        return observations, [_audit_row(page, table, row, 'non_observation_upc_panel_entry',
                                         reason='blank_species_cell', side=panel.get('side', ''),
                                         species_source_column=code_source)]
    raw_distance = str(distance or '').strip()
    if raw_distance:
        distance_digits = raw_distance.lstrip('0') or '0'
        valid_distance = (re.fullmatch(r'[0-9]+', raw_distance) is not None and
                          distance_digits != '0' and len(distance_digits) <= 2 and
                          int(distance_digits) <= 40)
        if not valid_distance:
            field_sources['DISTANCE'] = {**dict(distance_source or {}),
                                         'source_literal': raw_distance,
                                         'canonical_status': 'outside_supported_distance_domain'}
            distance = ''
            distance_status = 'invalid_explicit_distance_value'
            audit.append(_audit_row(page, table, row, 'invalid_upc_distance_value',
                                    reason='distance_not_integer_in_range_1_to_40',
                                    source_literal=raw_distance, side=panel.get('side', ''),
                                    source=field_sources['DISTANCE'],
                                    species_source_column=code_source,
                                    species_grid_column=panel.get('species_column')))
    if codes is None:
        item = base.copy()
        item.update({
            'SITE': site, 'TRANSECT': transect, 'DISTANCE': distance,
            'SIDE': panel.get('side', ''), 'SP_CODE': '', 'SOURCE_ENTRY': source_entry,
            'POSITION': str(position_value or '').strip(),
            'SUBSTRTE': substrate, 'SAND_DEPTH': depth_value,
            '_interpretation_status': 'unparsed_upc_species_list',
            '_source_columns': _json(source_columns),
            '_field_source_columns': _json(field_sources),
            '_authoritative_fields': _json(AUTHORITATIVE_FIELDS),
            '_suppress_page_metadata': _json(['SITE', 'TRANSECT']),
            '_distance_source_status': distance_status,
            '_substrate_source_status': 'arrow_filled' if substrate_cell.get('filled_by') == 'arrow' else substrate_policy,
        })
        observations.append(item)
        audit.append(_audit_row(page, table, row, 'unparsed_upc_species_list',
                                value=source_entry, side=panel.get('side', ''),
                                distance=distance, source_column=code_source))
        return observations, audit
    if explicit_null:
        if not distance and is_null(substrate):
            return observations, [_audit_row(page, table, row,
                                             'non_observation_upc_panel_entry',
                                             reason='explicit_null_without_distance_or_substrate',
                                             side=panel.get('side', ''), value=source_entry)]
        codes = ['.']
    for index, code in enumerate(codes):
        item = base.copy()
        position = (explicit_position if explicit_null else
                    str(len(codes) - index) if len(codes) > 1 or not explicit_position else explicit_position)
        item.update({
            'SITE': site,
            'TRANSECT': transect,
            'DISTANCE': distance,
            'SIDE': panel.get('side', ''),
            'SP_CODE': code,
            'POSITION': position,
            'SUBSTRTE': substrate,
            'SAND_DEPTH': depth_value,
            'SOURCE_ENTRY': source_entry,
            '_source_columns': _json(source_columns),
            '_field_source_columns': _json(field_sources),
            '_authoritative_fields': _json(AUTHORITATIVE_FIELDS),
            '_suppress_page_metadata': _json(['SITE', 'TRANSECT']),
            '_distance_source_status': distance_status,
            '_substrate_source_status': 'arrow_filled' if substrate_cell.get('filled_by') == 'arrow' else substrate_policy,
        })
        if not panel.get('side'):
            item['_interpretation_status'] = 'unresolved_upc_side'
        elif not distance:
            item['_interpretation_status'] = 'unresolved_upc_distance'
        observations.append(item)
    return observations, audit


def _interpret_horizontal(base, info, page_metadata, original_export_policy, header_row, panels, row):
    grid = info.get('grid') or {}
    names, _ = _header_field_columns(info, header_row)
    cells = info.get('cells') or {}
    depth_columns = [(column, _source_name(cells, header_row, column))
                     for column in range(int(grid.get('n_cols') or 0))
                     if norm_label(_source_name(cells, header_row, column)) in DEPTH_HEADERS]
    page = str(base.get('_page') or (info.get('page_dir').name if info.get('page_dir') else ''))
    table = str(base.get('_table') or (info.get('table_dir').name if info.get('table_dir') else ''))
    if row <= header_row:
        return [], {}, [_audit_row(page, table, row, 'non_observation_upc_row',
                                   reason='header_or_legend_row')]
    dedicated = _adjacent_point_indices(info, header_row, panels, original_export_policy)
    routes = {f'{page}/{table}/{names[entry["column"]]}': 'DISTANCE' for entry in dedicated.values()}
    parsed_panels = []
    audit = []
    for column, title in _mixed_panel_headers(info, header_row):
        source_cell = cells.get((row, column), {})
        header_cell = cells.get((header_row, column), {})
        bounds = (grid.get('col_bounds') or [])
        audit.append(_audit_row(page, table, row, 'unresolved_upc_mixed_panel_source_column',
                                reason='header_contains_both_inshore_and_offshore',
                                header_row=header_row, header_column=column,
                                header_text=title, header_bbox=header_cell.get('bbox'),
                                source_column=names.get(column, f'COL_{column}'),
                                source_grid_column=column,
                                source_column_bounds=bounds[column] if column < len(bounds) else None,
                                source_text=str(source_cell.get('text') or '').strip(),
                                source_text_page=str(source_cell.get('text_page') or '').strip(),
                                source_text_cell=str(source_cell.get('text_cell') or '').strip(),
                                source_bbox=source_cell.get('bbox'),
                                source_origin=source_cell.get('source'),
                                source_confidence=source_cell.get('conf')))
    for panel in panels:
        code_name = panel['species_header']
        substrate_name = panel['substrate_header']
        routes[f'{page}/{table}/{code_name}'] = 'SP_CODE'
        routes[f'{page}/{table}/{substrate_name}'] = 'SUBSTRTE'
        nearby_depth = [(column, name) for column, name in depth_columns
                        if abs(column - panel['substrate_column']) == 1]
        if len(nearby_depth) == 1:
            panel = {**panel, 'depth_column': nearby_depth[0][0],
                     'depth_header': names.get(nearby_depth[0][0], nearby_depth[0][1])}
            routes[f'{page}/{table}/{panel["depth_header"]}'] = 'SAND_DEPTH'
        elif len(nearby_depth) > 1:
            audit.append(_audit_row(page, table, row, 'ambiguous_upc_explicit_depth_route',
                                    substrate_column=panel['substrate_column'],
                                    depth_columns=[column for column, _ in nearby_depth]))
        raw, status, cell = _source_value(base, info, row, panel['species_column'],
                                          code_name, original_export_policy)
        substrate, substrate_status, substrate_cell = _source_value(
            base, info, row, panel['substrate_column'], substrate_name, original_export_policy)
        depth_value = ''
        depth_source = None
        if panel.get('depth_column') is not None:
            depth_raw, depth_status, _ = _source_value(
                base, info, row, panel['depth_column'], panel['depth_header'], original_export_policy)
            if re.fullmatch(r'\d+(?:\.\d+)?', depth_raw):
                depth_value = depth_raw
                depth_source = {'source_column': panel['depth_header'],
                                'grid_column': panel['depth_column']}
            elif depth_raw and not is_null(depth_raw):
                depth_source = {'source_column': panel['depth_header'],
                                'grid_column': panel['depth_column'],
                                'status': 'unparsed_explicit_depth', 'literal': depth_raw,
                                'policy_status': depth_status}
        index, code_text, index_method = _parse_panel_entry(raw)
        parsed_panels.append({**panel, 'raw': raw, 'status': status, 'cell': cell,
                              'substrate': substrate, 'substrate_status': substrate_status,
                              'substrate_cell': substrate_cell, 'depth_value': depth_value,
                              'depth_source': depth_source, 'index': index,
                              'code_text': code_text, 'index_method': index_method})
    visible_indices = {panel['index'] for panel in parsed_panels if panel['index']}
    distance_conflict = len(visible_indices) > 1
    audit.extend({**_audit_row(page, table, row, 'upc_panel_route'),
                  'SIDE': panel['side'], 'species_column': panel['species_header'],
                  'substrate_column': panel['substrate_header'], 'heading': panel['title']}
                 for panel in panels)
    if distance_conflict and not dedicated:
        audit.append(_audit_row(page, table, row, 'conflicting_upc_panel_indices',
                                panel_indices=sorted(visible_indices)))
    observations = []
    for panel in parsed_panels:
        raw = panel['raw']
        if not raw:
            audit.append(_audit_row(page, table, row, 'non_observation_upc_panel_entry',
                                    reason='blank_species_cell', side=panel['side'],
                                    substrate=panel['substrate']))
            continue
        if re.fullmatch(r'\d+', raw):
            audit.append(_audit_row(page, table, row, 'non_observation_upc_panel_entry',
                                    reason='index_without_species_entry', side=panel['side'],
                                    value=raw))
            continue
        if panel['index'] and not panel['code_text']:
            audit.append(_audit_row(page, table, row, 'non_observation_upc_panel_entry',
                                    reason='index_without_species_entry', side=panel['side'],
                                    value=raw))
            continue
        separate = dedicated.get(panel['species_column'])
        if separate is not None:
            own_index = separate['rows'].get(row)
            distance = own_index['literal_index'] if own_index else ''
            if distance and panel['index'] and panel['index'] != distance:
                audit.append(_audit_row(page, table, row, 'conflicting_upc_dedicated_and_inline_index',
                                        side=panel['side'], dedicated_index=distance, inline_index=panel['index']))
                own_index, distance = None, ''
            distance_source = ({'source_column': names[separate['column']], 'grid_column': separate['column'],
                                'method': 'dedicated_adjacent_printed_panel_index',
                                'supporting_rows': separate['supporting_rows'], **own_index}
                               if own_index else {'source': 'unresolved_dedicated_panel_index'})
            distance_status = 'printed_index_in_dedicated_panel_column' if own_index else 'unresolved_dedicated_panel_index'
        elif distance_conflict and not dedicated:
            distance = ''
            distance_source = {'source': 'conflicting_panel_indices',
                               'indices': sorted(visible_indices)}
            distance_status = 'conflicting_same_row_panel_indices'
        elif panel['index']:
            distance = panel['index']
            distance_source = {'source_column': panel['species_header'],
                               'grid_column': panel['species_column'], 'literal_index': panel['index'],
                               'index_token_format': panel['index_method']}
            distance_status = ('printed_index_concatenated_with_species'
                               if panel['index_method'] == 'concatenated'
                               else 'printed_index_in_panel_cell')
        elif visible_indices and not dedicated:
            distance = next(iter(visible_indices))
            index_source = next(item for item in parsed_panels if item['index'])
            distance_source = {'source_column': index_source['species_header'],
                               'grid_column': index_source['species_column'],
                               'literal_index': distance,
                               'index_token_format': index_source['index_method'],
                               'method': 'same_physical_row_aligned_panel_index'}
            distance_status = 'shared_same_row_panel_index'
        else:
            distance = ''
            distance_source = {'source': 'unresolved'}
            distance_status = 'no_explicit_panel_index'
        panel_info = {
            **panel,
            'distance_source_column': distance_source.get('source_column', ''),
            'position_source_column': '',
            'long_form': False,
        }
        panel_value = (raw, panel['status'], panel['cell'])
        substrate_value = (panel['substrate'], panel['substrate_status'], panel['substrate_cell'])
        emitted, panel_audit = _emit_panel_observations(
            base, info, page_metadata, original_export_policy, page, table, row, names,
            panel_info, distance, distance_source, distance_status, panel_value,
            substrate_value, depth_value=panel['depth_value'], depth_source=panel['depth_source'])
        observations.extend(emitted)
        audit.extend(panel_audit)
    if not observations and not any(item.get('issue') == 'non_observation_upc_panel_entry'
                                    for item in audit):
        audit.append(_audit_row(page, table, row, 'non_observation_upc_row',
                                reason='no_supported_panel_entries'))
    for field in ('SITE', 'TRANSECT'):
        if not _metadata_value(page_metadata, field):
            audit.append(_audit_row(page, table, row, 'unresolved_upc_page_metadata',
                                    field=field, reason='no_explicit_page_header'))
    return observations, routes, audit


def _interpret_long_form(base, info, page_metadata, original_export_policy, layout, row):
    header_row, names, fields = layout
    page = str(base.get('_page') or (info.get('page_dir').name if info.get('page_dir') else ''))
    table = str(base.get('_table') or (info.get('table_dir').name if info.get('table_dir') else ''))
    if row <= header_row:
        return [], {}, [_audit_row(page, table, row, 'non_observation_upc_row',
                                   reason='header_or_legend_row')]
    routes = {}
    for field, (column, name) in fields.items():
        routes[f'{page}/{table}/{name}'] = field
    distance_column, distance_name = fields['DISTANCE']
    side_column, side_name = fields['SIDE']
    code_column, code_name = fields['SP_CODE']
    distance, distance_status, _ = _source_value(
        base, info, row, distance_column, distance_name, original_export_policy)
    audit = []
    if is_null(distance):
        distance = ''
        distance_status = 'explicit_null_distance'
    elif distance and not re.fullmatch(r'\d+', distance):
        audit.append(_audit_row(page, table, row, 'unparsed_upc_distance',
                                value=distance, source_column=distance_name))
        distance = ''
        distance_status = 'unparsed_explicit_distance'
    side_text, side_status, _ = _source_value(
        base, info, row, side_column, side_name, original_export_policy)
    species, code_status, code_cell = _source_value(
        base, info, row, code_column, code_name, original_export_policy)
    side_token = norm_label(side_text)
    side = {'I': 'I', 'IN': 'I', 'INSHORE': 'I', 'IN_SHORE': 'I',
            'O': 'O', 'OFF': 'O', 'OFFSHORE': 'O', 'OFF_SHORE': 'O'}.get(side_token, '')
    substrate = ''
    substrate_cell = {}
    substrate_status = 'not_available'
    substrate_column, substrate_name = fields.get('SUBSTRTE', (None, ''))
    if substrate_column is not None:
        substrate, substrate_status, substrate_cell = _source_value(
            base, info, row, substrate_column, substrate_name, original_export_policy)
    depth_value = ''
    depth_source = None
    depth_column, depth_name = fields.get('SAND_DEPTH', (None, ''))
    if depth_column is not None:
        candidate, depth_status, _ = _source_value(
            base, info, row, depth_column, depth_name, original_export_policy)
        if re.fullmatch(r'\d+(?:\.\d+)?', candidate):
            depth_value = candidate
            depth_source = {'source_column': depth_name, 'grid_column': depth_column}
        elif candidate and not is_null(candidate):
            depth_source = {'source_column': depth_name, 'grid_column': depth_column,
                            'status': 'unparsed_explicit_depth', 'literal': candidate}
    position_column, position_name = fields.get('POSITION', (None, ''))
    position_value = ''
    if position_column is not None:
        position_value, _, _ = _source_value(
            base, info, row, position_column, position_name, original_export_policy)
    panel = {
        'side': side,
        'title': side_text,
        'side_source_column': side_name,
        'side_column': side_column,
        'species_column': code_column,
        'species_header': code_name,
        'substrate_column': substrate_column,
        'substrate_header': substrate_name,
        'distance_source_column': distance_name,
        'position_source_column': position_name if position_column is not None else '',
        'position_column': position_column,
        'long_form': True,
    }
    field_sources = {
        'DISTANCE': {'source_column': distance_name, 'grid_column': distance_column},
        'SIDE': {'source_column': side_name, 'grid_column': side_column,
                 'literal': side_text, 'value': side},
    }
    distance_source = {'source_column': distance_name, 'grid_column': distance_column}
    panel_value = (species, code_status, code_cell)
    substrate_value = (substrate, substrate_status, substrate_cell)
    observations, emit_audit = _emit_panel_observations(
        base, info, page_metadata, original_export_policy, page, table, row, layout,
        panel, distance, distance_source, distance_status, panel_value, substrate_value,
        depth_value=depth_value, depth_source=depth_source, position_value=position_value)
    audit.extend(emit_audit)
    if not observations:
        audit.append(_audit_row(page, table, row, 'non_observation_upc_row',
                                reason='blank_or_unsupported_species_entry'))
    if not side:
        audit.append(_audit_row(page, table, row, 'unresolved_upc_side',
                                value=side_text, policy_status=side_status))
    if depth_source and depth_source.get('status') == 'unparsed_explicit_depth':
        audit.append(_audit_row(page, table, row, 'unparsed_upc_sand_depth',
                                value=depth_source.get('literal'), source_column=depth_name))
    for field in ('SITE', 'TRANSECT'):
        if not _metadata_value(page_metadata, field):
            audit.append(_audit_row(page, table, row, 'unresolved_upc_page_metadata',
                                    field=field, reason='no_explicit_page_header'))
    return observations, routes, audit


def interpret_upc_row(base, info, page_metadata, original_export_policy):
    page = str(base.get('_page') or (info.get('page_dir').name if info.get('page_dir') else ''))
    table = str(base.get('_table') or (info.get('table_dir').name if info.get('table_dir') else ''))
    try:
        row = int(base.get('_row'))
    except (TypeError, ValueError):
        return [], {}, [_audit_row(page, table, base.get('_row'),
                                   'non_observation_upc_row',
                                   reason='missing_or_invalid_source_row')]
    if info.get('metadata_only'):
        return [], {}, [_audit_row(page, table, row, 'non_observation_upc_table',
                                   reason='metadata_only_table')]
    horizontal = _horizontal_layout(info)
    if horizontal:
        return _interpret_horizontal(base, info, page_metadata, original_export_policy,
                                     horizontal[0], horizontal[1], row)
    long_form = _long_layout(info)
    if long_form:
        return _interpret_long_form(base, info, page_metadata, original_export_policy,
                                    long_form, row)
    return [], {}, [_audit_row(page, table, row, 'non_observation_upc_table',
                               reason='no_supported_upc_header_layout')]

