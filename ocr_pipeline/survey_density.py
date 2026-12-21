import json

import re

from .common import norm_label

from .confidence_policy import decide as confidence_decide

from .null_policy import is_null

FIELD_ALIASES = {
    'SITE': {'SITE'},
    'TRANSECT': {'TRANSECT', 'TR'},
    'SIDE': {'SIDE', 'SIDE_N_S', 'SIDE_N_OR_S'},
    'DIST': {'DIST', 'DISTANCE', 'DISTANCE_M', 'ISCE', 'ICE'},
    'C_P_T': {'C_P_T', 'CP_T'},
    'F_1M': {'F_1M', 'F1M', 'FRONDS_1M', 'RO1M'},
    'F_SFC': {'F_SFC', 'FROND_SFC', 'FRONDS_SFC', 'FRDS_SFC'},
    'SFC_LONG': {'SFC_LONG', 'FCLONG'},
    'MEAN_F': {'MEAN_F', 'MEAN_FROND', 'ENF'},
    'DEPTH': {'DEPTH', 'DEPTH_M', 'DEPT_M'},
    'NOTES': {'NOTE', 'NOTES'},
}


OUTPUT_ALIASES = {'MEAN_F': ('MEAN_F', 'MEAN_FROND')}


PRESENCE_FIELDS = {'DIST', 'C_P_T', 'F_1M', 'F_SFC', 'SFC_LONG', 'MEAN_F', 'DEPTH'}


AUTHORITATIVE_FIELDS = ['SITE', 'TRANSECT', 'SIDE', 'DIST', 'C_P_T', 'F_1M', 'F_SFC',
                        'SFC_LONG', 'MEAN_F', 'DEPTH', 'NOTES']


NO_KELP_VALUES = {'NO_KELP', 'NOKELP'}


CROSSOUT_NOTE = re.compile(r'\b(?:CROSS(?:ED)?\s*OUT|NO\s+ENTRY|VOID|CANCELLED)\b', re.I)


def _rows(value):
    if hasattr(value, 'iterrows'):
        return [row.to_dict() for _, row in value.iterrows()]
    return [dict(row) for row in (value or [])]


def _table_entries(tables):
    result = []
    if not isinstance(tables, dict):
        return result
    for key, value in tables.items():
        if isinstance(key, tuple) and len(key) == 2 and isinstance(value, dict):
            result.append((str(key[0]), str(key[1]), value))
        elif isinstance(value, dict) and 'grid' in value:
            page, table = str(value.get('page') or ''), str(value.get('table') or '')
            if page and table:
                result.append((page, table, value))
        elif isinstance(value, dict):
            page = str(key)
            for table, info in value.items():
                if isinstance(info, dict) and 'grid' in info:
                    result.append((page, str(table), info))
    return result


def _cell_map(info):
    cells = info.get('cells')
    if isinstance(cells, dict):
        return {(int(row), int(col)): value for (row, col), value in cells.items()}
    return {(int(cell['row']), int(cell['col'])): cell
            for cell in (info.get('grid') or {}).get('cells', [])}


def _header_texts(grid, cells):
    header_row = int(grid.get('header_row', 0) or 0)
    result = {}
    for column in range(int(grid.get('n_cols') or 0)):
        texts = []
        for row in range(header_row + 1):
            text = str(cells.get((row, column), {}).get('text') or '').strip()
            if text and text not in texts:
                texts.append(text)
        result[column] = ' '.join(texts)
    return result


def has_repeated_density_panels(grid):
    if not isinstance(grid, dict) or not grid.get('cells'):
        return False
    cells = _cell_map({'grid': grid})
    headers = _header_texts(grid, cells)
    field_hits = {column: _header_fields(text) for column, text in headers.items()}
    anchors = [column for column, fields in field_hits.items() if 'C_P_T' in fields]
    if len(anchors) < 2:
        return False
    anchors.sort()
    for index, anchor in enumerate(anchors):
        stop = anchors[index + 1] if index + 1 < len(anchors) else int(grid.get('n_cols') or 0)
        if not any('DEPTH' in field_hits.get(column, [])
                   for column in range(anchor + 1, stop)):
            return False
    return True


def _header_fields(text):
    normalized = norm_label(text)
    if normalized in {'TR_SIDE', 'TR_SIDE_N_S', 'TRANSECT_SIDE', 'TRANSECT_SIDE_N_S'}:
        return ['TRANSECT_SIDE']
    exact = [field for field, aliases in FIELD_ALIASES.items() if normalized in aliases]
    if exact:
        return exact
    hits = []
    for field, aliases in FIELD_ALIASES.items():
        if field == 'SIDE':
            continue
        for alias in aliases:
            if len(alias) >= 4 and re.search(rf'(?<![A-Z0-9]){re.escape(alias)}(?![A-Z0-9])', normalized):
                hits.append(field)
                break
    return sorted(set(hits))


def _map_panel_fields(header_texts, start, end):
    candidates = {}
    ambiguous = []
    for column in range(max(0, start), min(end + 1, len(header_texts))):
        fields = _header_fields(header_texts.get(column, ''))
        if len(fields) == 1:
            candidates.setdefault(fields[0], []).append((column, header_texts[column]))
        elif len(fields) > 1:
            ambiguous.append({'column': column, 'header_text': header_texts[column],
                              'fields': fields})
    mapped = {}
    duplicate = {}
    for field, values in candidates.items():
        if len(values) == 1:
            mapped[field] = values[0]
        else:
            duplicate[field] = [column for column, _ in values]
    return mapped, ambiguous, duplicate


def _panels(page, table, grid, header_texts, audit):
    n_cols = int(grid.get('n_cols') or 0)
    field_hits = {column: _header_fields(text) for column, text in header_texts.items()}
    anchors = [column for column, fields in field_hits.items() if 'C_P_T' in fields]
    if not anchors:
        fields, ambiguous, duplicate = _map_panel_fields(header_texts, 0, n_cols - 1)
        has_context = {'TRANSECT', 'SIDE'}.issubset(fields) or 'TRANSECT_SIDE' in fields
        has_data = 'DIST' in fields and bool(set(fields) & PRESENCE_FIELDS - {'DIST'})
        if has_context and has_data:
            panel = {'start': 0, 'end': n_cols - 1, 'fields': fields, 'panel_index': 0}
            return [panel], ambiguous, duplicate
        audit.append({'page': page, 'table': table, 'issue': 'density_table_without_supported_panel_anchor',
                      'recognized_fields': sorted(fields)})
        return [], ambiguous, duplicate
    anchors.sort()
    panels = []
    ambiguous = []
    duplicate = {}
    prior_depth = None
    for anchor_index, cpt_column in enumerate(anchors):
        next_anchor = anchors[anchor_index + 1] if anchor_index + 1 < len(anchors) else n_cols
        depths = [column for column in range(cpt_column + 1, next_anchor)
                  if 'DEPTH' in field_hits.get(column, [])]
        if depths:
            end = depths[0]
        elif len(anchors) == 1:
            end = n_cols - 1
        else:
            audit.append({'page': page, 'table': table, 'issue': 'density_panel_missing_trailing_depth_anchor',
                          'panel_index': anchor_index, 'c_p_t_column': cpt_column})
            prior_depth = None
            continue
        start = 0 if len(anchors) == 1 else max(cpt_column - 2, (prior_depth + 1) if prior_depth is not None else 0)
        fields, header_ambiguities, duplicate_fields = _map_panel_fields(header_texts, start, end)
        ambiguous.extend(header_ambiguities)
        for field, columns in duplicate_fields.items():
            duplicate.setdefault(field, []).extend(columns)
        fields['C_P_T'] = (cpt_column, header_texts.get(cpt_column, ''))
        if len(anchors) == 1 and end < n_cols - 1:
            for column in range(end + 1, n_cols):
                if _header_fields(header_texts.get(column, '')) == ['NOTES']:
                    if 'NOTES' not in fields:
                        fields['NOTES'] = (column, header_texts[column])
                    else:
                        duplicate.setdefault('NOTES', []).append(column)
        panels.append({'start': start, 'end': end, 'fields': fields,
                       'panel_index': anchor_index})
        prior_depth = end
    return panels, ambiguous, duplicate


def _page_metadata(page, pages):
    raw_page = (pages or {}).get(page, {})
    if not isinstance(raw_page, dict):
        return {}, {}
    metadata = raw_page.get('metadata') if isinstance(raw_page.get('metadata'), dict) else raw_page
    raw_site = str(metadata.get('SITE') or '').strip()
    candidates = set()
    if raw_site:
        candidates.update(part.strip().upper() for part in re.split(r'[/,;|]', raw_site) if part.strip())
    evidence = raw_page.get('evidence', [])
    if isinstance(evidence, list):
        for item in evidence:
            if not isinstance(item, dict) or item.get('field') != 'SITE':
                continue
            for candidate in item.get('candidates', []):
                if candidate.get('value'):
                    candidates.add(str(candidate['value']).strip().upper())
    if len(candidates) == 1:
        candidate = next(iter(candidates))
        valid = bool(re.fullmatch(r'[A-Za-z]{2,8}', candidate)) and (
            not raw_site or candidate in {part.strip().upper()
                                          for part in re.split(r'[/,;|]', raw_site) if part.strip()})
        site = candidate if valid else ''
    else:
        valid = bool(re.fullmatch(r'[A-Za-z]{2,8}', raw_site)) and not candidates
        site = raw_site.upper() if valid else ''
    evidence_record = ({'source': 'page_metadata', 'value': site} if site else
                       {'source': 'unresolved_page_metadata', 'raw_value': raw_site,
                        'candidates': sorted(candidates)})
    return metadata, evidence_record


def _read_value(cell, policy):
    text = str(cell.get('text') or '').strip()
    if not text:
        return '', 'blank'
    if is_null(text):
        return '', 'explicit_null_mark'
    value, status, _ = confidence_decide(cell, policy)
    return str(value or '').strip(), status


def _output_name(field, header_names):
    candidates = OUTPUT_ALIASES.get(field, (field,))
    return next((header_names[norm_label(candidate)] for candidate in candidates
                 if norm_label(candidate) in header_names), candidates[0])


def _single_context(field, value):
    text = str(value or '').strip()
    if field == 'TRANSECT':
        return text if re.fullmatch(r'\d+(?:\.\d+)?', text) else ''
    if field == 'SIDE':
        token = norm_label(text)
        return token if token in {'N', 'S'} else ''
    if field == 'SITE':
        return text.upper() if re.fullmatch(r'[A-Za-z]{2,8}', text) else ''
    return text


def _supports_presence(field, value):
    text = str(value or '').strip()
    if field == 'C_P_T':
        return norm_label(text) in {'C', 'P', 'T'}
    if field in {'DIST', 'F_1M', 'F_SFC', 'SFC_LONG', 'MEAN_F', 'DEPTH'}:
        return bool(re.fullmatch(r'(?:\d+(?:\.\d*)?|\.\d+)', text))
    return False


def _explicit_combined_context(value):
    text = re.sub(r'\s+', ' ', str(value or '').strip())
    match = re.fullmatch(r'(?:TR|TRANSECT)\s*[:=]?\s*(\d+(?:\.\d+)?)\s+SIDE\s*[:=]?\s*([NS])',
                         text, re.I)
    if not match:
        return '', ''
    return match.group(1), match.group(2).upper()


def _base_rows_by_key(rows):
    result = {}
    for row in rows:
        page, table = str(row.get('_page') or ''), str(row.get('_table') or '')
        try:
            row_index = int(row.get('_row'))
        except (TypeError, ValueError):
            continue
        result.setdefault((page, table, row_index), []).append(row)
    return result


def interpret_density_records(df, tables, pages, header, original_export_policy):
    source_rows = _rows(df)
    rows_by_key = _base_rows_by_key(source_rows)
    header_values = header.get('headers', []) if isinstance(header, dict) else (header or [])
    header_names = {norm_label(value): str(value) for value in header_values}
    policy = original_export_policy or {'conf_pass_rate': 0.5}
    observations = []
    routes = {}
    audit = []
    for page, table, info in _table_entries(tables):
        grid = info.get('grid')
        if not isinstance(grid, dict) or not grid.get('cells') or info.get('metadata_only'):
            audit.append({'page': page, 'table': table, 'issue': 'missing_or_excluded_density_grid'})
            continue
        cells = _cell_map(info)
        header_texts = _header_texts(grid, cells)
        panels, header_ambiguities, duplicate_fields = _panels(page, table, grid, header_texts, audit)
        for item in header_ambiguities:
            audit.append({'page': page, 'table': table, 'issue': 'ambiguous_density_header', **item})
        for field, columns in duplicate_fields.items():
            audit.append({'page': page, 'table': table, 'issue': 'duplicate_density_field_header',
                          'field': field, 'columns': sorted(set(columns))})
        names = info.get('names') or {}
        names = {int(column): str(name) for column, name in names.items()}
        if not names:
            names = {column: norm_label(text) or f'COL_{column}'
                     for column, text in header_texts.items()}
        metadata, page_site_evidence = _page_metadata(page, pages)
        global_site_columns = [(column, header_texts.get(column, ''))
                               for column in range(int(grid.get('n_cols') or 0))
                               if _header_fields(header_texts.get(column, '')) == ['SITE']]
        global_site_field = global_site_columns[0] if len(global_site_columns) == 1 else None
        page_site = str(metadata.get('SITE') or '').strip()
        if page_site and not page_site_evidence.get('value'):
            audit.append({'page': page, 'table': table, 'issue': 'ambiguous_density_site_suppressed',
                          'metadata': page_site, 'candidates': page_site_evidence.get('candidates', [])})
        for panel in panels:
            for field, (column, source_header) in panel['fields'].items():
                target = _output_name(field, header_names)
                routes[f'{page}/{table}/{names.get(column, source_header or f"COL_{column}")}'] = target
        if global_site_field:
            column, source_header = global_site_field
            routes[f'{page}/{table}/{names.get(column, source_header or f"COL_{column}")}'] = _output_name('SITE', header_names)
        for row_index in range(int(grid.get('header_row', 0)) + 1, int(grid.get('n_rows') or 0)):
            base_candidates = rows_by_key.get((page, table, row_index), [])
            base = dict(base_candidates[0]) if base_candidates else {
                '_page': page, '_table': table, '_row': str(row_index)}
            row_emitted = False
            for panel in panels:
                values = {}
                field_sources = {}
                source_columns = []
                presence = []
                for field, (column, source_header) in panel['fields'].items():
                    if field == 'TRANSECT_SIDE':
                        continue
                    cell = cells.get((row_index, column), {})
                    value, status = _read_value(cell, policy)
                    if field in {'SITE', 'TRANSECT', 'SIDE'}:
                        value = _single_context(field, value)
                    target = _output_name(field, header_names)
                    values[target] = value
                    field_sources[target] = {'source_column': names.get(column, source_header),
                                             'grid_column': column, 'policy_status': status,
                                             'raw_text': str(cell.get('text_before_arrow') or cell.get('text') or '')}
                    source_columns.append(names.get(column, source_header or f'COL_{column}'))
                    if field in PRESENCE_FIELDS and value:
                        if _supports_presence(field, value):
                            presence.append(field)
                        else:
                            audit.append({'page': page, 'table': table, 'row': row_index,
                                          'issue': 'unparsed_density_presence_value',
                                          'field': field, 'value': value,
                                          'source_column': names.get(column, source_header),
                                          'panel_index': panel['panel_index']})
                site_field = panel['fields'].get('SITE') or global_site_field
                if site_field:
                    column, source_header = site_field
                    cell = cells.get((row_index, column), {})
                    site_value, site_status = _read_value(cell, policy)
                    site_value = _single_context('SITE', site_value)
                    source_site = {'source_column': names.get(column, source_header),
                                   'grid_column': column, 'policy_status': site_status}
                else:
                    site_value = page_site_evidence.get('value', '')
                    source_site = dict(page_site_evidence)
                values[_output_name('SITE', header_names)] = site_value
                field_sources[_output_name('SITE', header_names)] = source_site
                context_columns = [panel['fields'].get(field) for field in ('TRANSECT', 'SIDE')]
                transect_value = ''
                side_value = ''
                if all(context_columns):
                    for field, column_info in zip(('TRANSECT', 'SIDE'), context_columns):
                        column, source_header = column_info
                        cell = cells.get((row_index, column), {})
                        raw_value, status = _read_value(cell, policy)
                        canonical = _single_context(field, raw_value)
                        values[_output_name(field, header_names)] = canonical
                        field_sources[_output_name(field, header_names)] = {
                            'source_column': names.get(column, source_header),
                            'grid_column': column, 'policy_status': status,
                            'raw_text': str(cell.get('text_before_arrow') or cell.get('text') or '')}
                        if field == 'TRANSECT':
                            transect_value = canonical
                        else:
                            side_value = canonical
                        source_columns.append(names.get(column, source_header or f'COL_{column}'))
                combined_context = next((column_info for field, column_info in panel['fields'].items()
                                         if field == 'TRANSECT_SIDE'), None)
                if combined_context:
                    column, source_header = combined_context
                    cell = cells.get((row_index, column), {})
                    raw_value, status = _read_value(cell, policy)
                    transect_value, side_value = _explicit_combined_context(raw_value)
                    values[_output_name('TRANSECT', header_names)] = transect_value
                    values[_output_name('SIDE', header_names)] = side_value
                    field_sources[_output_name('TRANSECT', header_names)] = {
                        'source_column': names.get(column, source_header), 'grid_column': column,
                        'policy_status': status, 'raw_text': raw_value, 'method': 'explicit_labeled_combined_context'}
                    field_sources[_output_name('SIDE', header_names)] = {
                        'source_column': names.get(column, source_header), 'grid_column': column,
                        'policy_status': status, 'raw_text': raw_value, 'method': 'explicit_labeled_combined_context'}
                    source_columns.append(names.get(column, source_header or f'COL_{column}'))
                note_value = str(values.get(_output_name('NOTES', header_names), '') or '').strip()
                explicit_no_kelp = norm_label(note_value) in NO_KELP_VALUES
                if not presence and not explicit_no_kelp:
                    if note_value and CROSSOUT_NOTE.search(note_value):
                        audit.append({'page': page, 'table': table, 'row': row_index,
                                      'issue': 'density_non_observation_note', 'reason': 'crossout_or_no_entry_note',
                                      'value': note_value, 'panel_index': panel['panel_index']})
                    audit.append({'page': page, 'table': table, 'row': row_index,
                                  'issue': 'density_panel_without_supported_data',
                                  'reason': 'no_supported_field_beyond_context_or_index',
                                  'panel_index': panel['panel_index']})
                    continue
                for field in AUTHORITATIVE_FIELDS:
                    target = _output_name(field, header_names)
                    values.setdefault(target, '')
                    field_sources.setdefault(target, {'source': 'unmapped_or_unavailable_in_panel',
                                                      'status': 'no_unambiguous_source_header'})
                values.update({
                    '_source_columns': json.dumps(sorted(set(source_columns)), ensure_ascii=False),
                    '_field_source_columns': json.dumps(field_sources, ensure_ascii=False),
                    '_authoritative_fields': json.dumps(
                        sorted({_output_name(field, header_names) for field in AUTHORITATIVE_FIELDS}),
                        ensure_ascii=False),
                    '_suppress_page_metadata': json.dumps(
                        [_output_name(field, header_names) for field in ('SITE', 'TRANSECT')],
                        ensure_ascii=False),
                    '_density_panel': json.dumps({'panel_index': panel['panel_index'],
                                                  'start_column': panel['start'],
                                                  'end_column': panel['end']}, ensure_ascii=False),
                    '_density_presence_basis': json.dumps(
                        ['explicit_no_kelp_note'] if explicit_no_kelp and not presence else sorted(presence),
                        ensure_ascii=False),
                })
                if explicit_no_kelp and not presence:
                    values['_interpretation_status'] = 'explicit_no_kelp_row'
                elif not transect_value or not side_value:
                    values['_interpretation_status'] = 'unresolved_density_context'
                else:
                    values['_interpretation_status'] = 'source_density_row'
                values['_density_context_status'] = ('resolved' if transect_value and side_value
                                                     else 'unresolved')
                observations.append({**base, **values, '_page': page, '_table': table,
                                     '_row': str(row_index)})
                row_emitted = True
                if explicit_no_kelp and not presence:
                    audit.append({'page': page, 'table': table, 'row': row_index,
                                  'issue': 'explicit_density_no_kelp_row', 'value': note_value,
                                  'panel_index': panel['panel_index']})
            if not row_emitted:
                audit.append({'page': page, 'table': table, 'row': row_index,
                              'issue': 'density_row_without_supported_data',
                              'reason': 'no_supported_field_beyond_context_or_index'})
    return observations, routes, audit

