import json

import re

from decimal import Decimal

from .common import norm_label

from .confidence_policy import decide as confidence_decide

from .null_policy import is_null

from .recognition_policies import strict_date

_CANONICAL_FIELDS = [
    'COLLECTION_YEAR', 'COLLECTION_MONTH', 'DATE_COLLECTED', 'SITE', 'BRUSH_NUMBER',
    'TREATMENT', 'SAMPLING_ROUND', 'COMPOSITE_NUMBER', 'SAMPLING_PROPORTION',
    'COMMON_NAME', 'COUNT', 'SORTED_BY', 'DATE_SORTED', 'SOURCE_ENTRY',
]


def _as_rows(df):
    if hasattr(df, 'iterrows'):
        return [row.to_dict() for _, row in df.iterrows()]
    return [dict(row) for row in (df or [])]


def _table_entries(tables):
    result = []
    if not isinstance(tables, dict):
        return result
    for key, value in tables.items():
        if isinstance(key, tuple) and len(key) == 2:
            page, table = map(str, key)
            info = value if isinstance(value, dict) else {'grid': value}
            result.append((page, table, info))
        elif isinstance(value, dict) and 'grid' in value:
            page, table = str(value.get('page', '')), str(value.get('table', ''))
            if page and table:
                result.append((page, table, value))
        elif isinstance(value, dict):
            page = str(key)
            for table, info in value.items():
                if isinstance(info, dict) and 'grid' in info:
                    result.append((page, str(table), info))
    return result


def _cells(grid):
    return {(int(cell['row']), int(cell['col'])): cell for cell in grid.get('cells', [])}


def _header_role(text):
    token = norm_label(text)
    if token in {'SPECIES', 'COMMON_NAME', 'COMMON_NAMES'}:
        return 'COMMON_NAME'
    if token in {'PARTIAL_COUNT', 'PARTIAL_COUNTS'}:
        return 'SOURCE_ENTRY'
    if token in {'TOTAL', 'TOTALS'}:
        return 'COUNT'
    return None


def _body_header(grid):
    cells = _cells(grid)
    rows = sorted({row for row, _ in cells})
    candidates = []
    for row in rows:
        roles = {}
        for (r, col), cell in cells.items():
            if r != row:
                continue
            role = _header_role(cell.get('text', ''))
            if role:
                roles.setdefault(role, []).append(col)
        if len(roles) >= 2 and len({col for cols in roles.values() for col in cols}) == sum(map(len, roles.values())):
            candidates.append((row, roles))
    complete = [candidate for candidate in candidates
                if set(candidate[1]) == {'COMMON_NAME', 'SOURCE_ENTRY', 'COUNT'}]
    if len(complete) == 1:
        return complete[0][0], {field: cols[0] for field, cols in complete[0][1].items()}, cells, []
    if len(complete) > 1:
        return None, {}, cells, [{'issue': 'ambiguous_brush_body_header',
                                  'candidate_rows': [row for row, _ in complete]}]
    if candidates:
        return None, {}, cells, [{'issue': 'incomplete_brush_body_header',
                                  'candidate_rows': [row for row, _ in candidates]}]
    return None, {}, cells, []


def _body_names(grid, row, inherited_schema=None):
    if inherited_schema:
        return {col: field for col, field in enumerate(inherited_schema)}
    cells = _cells(grid)
    names = {}
    seen = {}
    for col in range(int(grid.get('n_cols', 0))):
        text = str(cells.get((int(row), col), {}).get('text') or '').strip()
        name = norm_label(text) or f'COL_{col}'
        seen[name] = seen.get(name, 0) + 1
        names[col] = name if seen[name] == 1 else f'{name}_{seen[name]}'
    return names


def _read_direct(cell, policy):
    raw = str(cell.get('text') or '').strip()
    if not raw:
        return '', 'blank', raw
    if is_null(raw):
        return '', 'explicit_null_mark', raw
    if cell.get('filled_by') == 'arrow':
        return '', 'arrow_not_direct', raw
    selected, state, threshold = confidence_decide(cell, policy)
    if not selected:
        return '', state, raw
    ink = cell.get('ink')
    if ink is not None:
        try:
            if float(ink) <= 0:
                return '', 'no_visible_body_ink', raw
        except (TypeError, ValueError):
            return '', 'invalid_body_ink', raw
    return str(selected).strip(), state, raw


def _parse_total(value):
    text = str(value or '').strip()
    if re.fullmatch(r'\d+(?:\.\d+)?', text):
        return text
    match = re.fullmatch(r'\(\s*(\d+(?:\.\d+)?)\s*\)', text)
    return match.group(1) if match else ''


def _literal_common_name(value):
    text = str(value or '').strip()
    return re.sub(r'\s*\([A-Z][A-Z0-9]{0,7}\)\s*$', '', text).strip()


def _explicit_date(raw):
    value = str(raw or '').strip()
    return value if strict_date(value) else ''


def _proportion_kind(text):
    fraction = re.fullmatch(r'([0-9]+)\s*/\s*([0-9]+)', text)
    if fraction:
        numerator, denominator = map(Decimal, fraction.groups())
        return 'explicit_fraction' if denominator > 0 and numerator <= denominator else ''
    if re.fullmatch(r'(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)', text) and Decimal(text) <= 1:
        return 'explicit_decimal_proportion'
    return ''


def _metadata_evidence(grid, page, table, body_header_row, names, policy):
    cells = _cells(grid)
    evidence = []
    accepted = {}
    start_rows = sorted({row for row, _ in cells if row < body_header_row})
    for row in start_rows:
        row_cells = [cells.get((row, col), {}) for col in range(int(grid.get('n_cols', 0)))]
        row_text = ' '.join(str(cell.get('text') or '').strip() for cell in row_cells).strip()
        if not row_text:
            continue
        label_values = []
        for col, cell in enumerate(row_cells):
            text = str(cell.get('text') or '').strip()
            if not text:
                continue
            normalized = norm_label(text)
            if (normalized in {'SITE_BRUSH', 'SITE_AND_BRUSH'} or
                    re.search(r'\bSITE\s*(?:&|AND)\s*BRUSH\s*#?', text, re.I)):
                label_values.append(('SITE_BRUSH', col, cell))
            if normalized in {'DATE_COLLECTED', 'DATECOLLECTED'}:
                label_values.append(('DATE_COLLECTED', col, cell))
            if normalized in {'DATE_SORTED', 'DATESORTED'}:
                label_values.append(('DATE_SORTED', col, cell))
            if normalized in {'SAMPLING_ROUND', 'SAMPLINGROUND'}:
                label_values.append(('SAMPLING_ROUND', col, cell))
        for field, col, label_cell in label_values:
            label_text = str(label_cell.get('text') or '').strip()
            value_cells = [(next_col, row_cells[next_col]) for next_col in range(col + 1, len(row_cells))
                           if str(row_cells[next_col].get('text') or '').strip()]
            value_col, value_cell = value_cells[0] if value_cells else (None, {})
            selected_label, label_state, _ = _read_direct(label_cell, policy)
            selected_value, value_state, value_raw = _read_direct(value_cell, policy) if value_col is not None else ('', 'blank', '')
            record = {'page': page, 'table': table, 'row': row, 'field': field,
                      'label_text': label_text, 'label_column': col,
                      'label_source_column': names.get(col, f'COL_{col}'),
                      'label_bbox': label_cell.get('bbox', []),
                      'value_text': value_raw, 'value_column': value_col,
                      'value_source_column': names.get(value_col, f'COL_{value_col}') if value_col is not None else '',
                      'value_bbox': value_cell.get('bbox', []) if value_cell else [],
                      'label_policy_state': label_state, 'value_policy_state': value_state}
            if not selected_label:
                record['reason'] = 'metadata_label_not_source_supported'
                evidence.append(record)
                continue
            if field == 'SITE_BRUSH':
                match = re.match(r'^\s*([A-Za-z]{2,8})\s*#?\s*(\d+)\b', selected_value)
                if match:
                    record.update(site=match.group(1).upper(), brush_number=match.group(2),
                                  value_method='explicit_site_brush_label_and_adjacent_code')
                    accepted.setdefault('SITE', []).append((match.group(1).upper(), record))
                    accepted.setdefault('BRUSH_NUMBER', []).append((match.group(2), record))
                    evidence.extend([
                        {**record, 'field': 'SITE', 'value': match.group(1).upper()},
                        {**record, 'field': 'BRUSH_NUMBER', 'value': match.group(2)},
                    ])
                    sorter = re.search(r'\bSORTER\s+(.+?)\s*$', selected_value, re.I)
                    if sorter:
                        record['sorter'] = sorter.group(1).strip()
                        accepted.setdefault('SORTED_BY', []).append((record['sorter'], record))
                        evidence.append({**record, 'field': 'SORTED_BY', 'value': record['sorter']})
                else:
                    record['reason'] = 'site_brush_code_not_unambiguously_parsed'
            elif field in {'DATE_COLLECTED', 'DATE_SORTED'}:
                row_source_text = row_text
                if field == 'DATE_COLLECTED':
                    match = re.search(r'\bDATE\s+COLLECTED\b\s*(.*?)(?=\bDATE\s+SORTED\b|$)', row_source_text, re.I)
                else:
                    match = re.search(r'\bDATE\s+SORTED\b\s*(.*?)(?=\b(?:SAMPLING\s+ROUND|COMPOSITE\s*#|SPLITTING\s+PROPORTION)\b|$)', row_source_text, re.I)
                raw_date = match.group(1).strip() if match else selected_value
                parsed = _explicit_date(raw_date)
                record.update(raw_date=raw_date, parsed_date=parsed,
                              value_method='strict_explicit_date' if parsed else 'unresolved_date_not_strictly_parseable')
                if parsed:
                    accepted.setdefault(field, []).append((parsed, record))
                else:
                    record['reason'] = 'date_not_strictly_parseable'
            elif field == 'SAMPLING_ROUND':
                match = re.match(r'^\s*(\d+)\b', selected_value)
                if match:
                    record.update(sampling_round=match.group(1), value_method='leading_numeric_value_after_label')
                    accepted.setdefault('SAMPLING_ROUND', []).append((match.group(1), record))
                else:
                    record['reason'] = 'sampling_round_not_leading_numeric_value'
            evidence.append(record)
        if not any(field == 'DATE_SORTED' for field, _, _ in label_values):
            sorted_match = re.search(
                r'\bDATE\s+SORTED\b\s*(.*?)(?=\b(?:SAMPLING\s+ROUND|COMPOSITE\s*#|SPLITTING\s+PROPORTION)\b|$)',
                row_text, re.I)
            if sorted_match:
                raw_date = sorted_match.group(1).strip()
                parsed = _explicit_date(raw_date)
                source_cell = next((cell for cell in row_cells
                                    if re.search(r'\bDATE\s+SORTED\b', str(cell.get('text') or ''), re.I)), {})
                col = int(source_cell.get('col', -1)) if source_cell else -1
                record = {'page': page, 'table': table, 'row': row, 'field': 'DATE_SORTED',
                          'raw_date': raw_date, 'parsed_date': parsed,
                          'value_method': 'strict_explicit_date' if parsed else 'unresolved_date_not_strictly_parseable',
                          'value_column': col if col >= 0 else None,
                          'value_source_column': names.get(col, f'COL_{col}') if col >= 0 else '',
                          'value_bbox': source_cell.get('bbox', [])}
                if parsed:
                    accepted.setdefault('DATE_SORTED', []).append((parsed, record))
                else:
                    record['reason'] = 'date_not_strictly_parseable'
                evidence.append(record)
        composite = re.search(r'\bCOMPOSITE\s*#\s*(C-\s*\d+|\d+)\b', row_text, re.I)
        if composite:
            raw_composite = composite.group(1).replace(' ', '')
            value = re.sub(r'^C-', '', raw_composite, flags=re.I)
            source_cell = next((cell for cell in row_cells
                                if composite.group(0).casefold() in str(cell.get('text') or '').casefold()), {})
            col = int(source_cell.get('col', -1)) if source_cell else -1
            record = {'page': page, 'table': table, 'row': row, 'field': 'COMPOSITE_NUMBER',
                      'raw_text': composite.group(0), 'value': value,
                      'value_method': 'explicit_composite_number_prefix_removed',
                      'value_column': col, 'value_source_column': names.get(col, f'COL_{col}') if col >= 0 else '',
                      'value_bbox': source_cell.get('bbox', [])}
            accepted.setdefault('COMPOSITE_NUMBER', []).append((value, record))
            evidence.append(record)
        if re.search(r'\bSPLITTING\s+PROPORTION\b', row_text, re.I):
            label_col = next((col for col, cell in enumerate(row_cells)
                              if re.search(r'\bSPLITTING\s+PROPORTION\b', str(cell.get('text') or ''), re.I)), None)
            value_cells = [(col, cell) for col, cell in enumerate(row_cells)
                           if label_col is not None and col > label_col and str(cell.get('text') or '').strip()]
            value_col, value_cell = value_cells[0] if value_cells else (None, {})
            label_cell = row_cells[label_col] if label_col is not None else {}
            selected_label, label_state, label_raw = _read_direct(label_cell, policy)
            selected_value, value_state, value_raw = _read_direct(value_cell, policy) if value_col is not None else ('', 'blank', '')
            kind = _proportion_kind(selected_value) if selected_label else ''
            record = {'page': page, 'table': table, 'row': row, 'field': 'SAMPLING_PROPORTION',
                      'raw_text': value_raw, 'value': selected_value if kind else '',
                      'label_text': label_raw, 'label_column': label_col,
                      'label_bbox': label_cell.get('bbox', []), 'label_policy_state': label_state,
                      'value_column': value_col,
                      'value_source_column': names.get(value_col, f'COL_{value_col}') if value_col is not None else '',
                      'value_bbox': value_cell.get('bbox', []) if value_cell else [],
                      'policy_state': value_state,
                      'value_method': kind or 'unresolved'}
            if kind:
                accepted.setdefault('SAMPLING_PROPORTION', []).append((selected_value, record))
            else:
                record['reason'] = ('metadata_label_not_source_supported' if not selected_label else
                                    'proportion_value_not_source_supported' if not selected_value else
                                    'proportion_literal_not_in_fraction_or_decimal_domain')
            evidence.append(record)
        sorter = re.search(r"\bSORTER\s+([A-Za-z][A-Za-z .'-]*)", row_text, re.I)
        if sorter and not any(record.get('field') == 'SITE_BRUSH' and record.get('sorter') for record in evidence if record.get('page') == page and record.get('row') == row):
            value = sorter.group(1).strip()
            source_cell = next((cell for cell in row_cells if sorter.group(0).casefold() in str(cell.get('text') or '').casefold()), {})
            col = int(source_cell.get('col', -1)) if source_cell else -1
            record = {'page': page, 'table': table, 'row': row, 'field': 'SORTED_BY',
                      'raw_text': sorter.group(0), 'value': value,
                      'value_method': 'explicit_sorter_label', 'value_column': col,
                      'value_source_column': names.get(col, f'COL_{col}') if col >= 0 else '',
                      'value_bbox': source_cell.get('bbox', [])}
            accepted.setdefault('SORTED_BY', []).append((value, record))
            evidence.append(record)
    values = {}
    conflicts = []
    for field, candidates in accepted.items():
        unique = {value for value, _ in candidates}
        if len(unique) == 1:
            values[field] = next(iter(unique))
        else:
            conflicts.append({'page': page, 'field': field, 'values': sorted(unique),
                              'candidates': [record for _, record in candidates]})
    return values, evidence, conflicts


def interpret_brush_records(df, tables, pages, header, original_export_policy):
    if isinstance(header, dict):
        header = header.get('headers', [])
    header_names = {norm_label(value): str(value) for value in (header or [])}
    policy = original_export_policy or {'conf_pass_rate': 0.5}
    entries = _table_entries(tables)
    audit = []
    tables_by_page = {}
    explicit_schemas = []
    for page, table, info in entries:
        grid = info.get('grid')
        if not isinstance(grid, dict) or not grid.get('cells'):
            audit.append({'page': page, 'table': table, 'issue': 'missing_grid_evidence'})
            continue
        names = info.get('names')
        if not isinstance(names, dict):
            cells = _cells(grid)
            seen = {}
            names = {}
            header_row = int(grid.get('header_row', 0))
            for col in range(int(grid.get('n_cols', 0))):
                text = str(cells.get((header_row, col), {}).get('text') or '').strip()
                name = norm_label(text) or f'COL_{col}'
                seen[name] = seen.get(name, 0) + 1
                names[col] = name if seen[name] == 1 else f'{name}_{seen[name]}'
        else:
            names = {int(col): str(value) for col, value in names.items()}
        info = dict(info)
        info.update(grid=grid, names=names, cells=_cells(grid))
        body_row, body_columns, cells, local_audit = _body_header(grid)
        for item in local_audit:
            audit.append({'page': page, 'table': table, **item})
        if body_row is not None:
            schema = tuple(field for field, _ in sorted(body_columns.items(), key=lambda pair: pair[1]))
            explicit_schemas.append((schema, body_columns, page, table, body_row))
        tables_by_page.setdefault(page, []).append({'table': table, 'info': info,
            'body_header_row': body_row, 'body_columns': body_columns, 'body_names': _body_names(grid, body_row) if body_row is not None else {}, 'cells': cells,
            'continued': False})
    schema_values = {schema for schema, _, _, _, _ in explicit_schemas}
    continuation_schema = next(iter(schema_values)) if len(schema_values) == 1 else None
    schema_evidence = next((item for item in explicit_schemas if item[0] == continuation_schema), None)
    for page, table_infos in tables_by_page.items():
        for item in table_infos:
            if item['body_header_row'] is not None:
                continue
            grid = item['info']['grid']
            if continuation_schema and int(grid.get('n_cols', 0)) == len(continuation_schema):
                item['body_header_row'] = int(grid.get('header_row', 0))
                item['body_columns'] = {field: col for col, field in enumerate(continuation_schema)}
                item['body_names'] = _body_names(grid, item['body_header_row'], continuation_schema)
                item['continued'] = True
                audit.append({'page': page, 'table': item['table'],
                              'issue': 'brush_continuation_columns_inherited_from_source_header',
                              'source_header_page': schema_evidence[2],
                              'source_header_table': schema_evidence[3],
                              'source_header_row': schema_evidence[4],
                              'field_order': list(continuation_schema),
                              'method': 'unique_explicit_header_schema_in_same_pdf'})
            else:
                audit.append({'page': page, 'table': item['table'],
                              'issue': 'unresolved_brush_body_header',
                              'column_count': int(grid.get('n_cols', 0)),
                              'available_document_schemas': [list(schema) for schema in schema_values]})
    page_metadata = {}
    for page, table_infos in tables_by_page.items():
        page_candidates = {}
        page_evidence = []
        for item in table_infos:
            body_row = item['body_header_row']
            if body_row is None or item['continued']:
                continue
            values, evidence, conflicts = _metadata_evidence(
                item['info']['grid'], page, item['table'], body_row,
                {col: f'COL_{col}' for col in range(int(item['info']['grid'].get('n_cols', 0)))}, policy)
            page_evidence.extend(evidence)
            for field, value in values.items():
                page_candidates.setdefault(field, []).append(value)
            audit.extend({'page': page, 'table': item['table'], 'issue': 'ambiguous_brush_page_metadata', **conflict}
                         for conflict in conflicts)
        values = {}
        for field, candidates in page_candidates.items():
            unique = set(candidates)
            if len(unique) == 1:
                values[field] = next(iter(unique))
            else:
                audit.append({'page': page, 'issue': 'ambiguous_brush_page_metadata',
                              'field': field, 'values': sorted(unique)})
        strict_collected_date = values.get('DATE_COLLECTED', '')
        if strict_collected_date:
            parsed = strict_date(strict_collected_date)
            values['COLLECTION_YEAR'] = str(parsed.year)
            values['COLLECTION_MONTH'] = str(parsed.month)
        page_metadata[page] = {'values': values, 'evidence': page_evidence}
        unresolved_proportions = [item for item in page_evidence if item.get('field') == 'SAMPLING_PROPORTION'
                                  and item.get('raw_text') and not item.get('value')]
        if unresolved_proportions:
            audit.append({'page': page, 'issue': 'unresolved_sampling_proportion',
                          'candidates': unresolved_proportions})
    output = []
    routes = {}
    df_rows = _as_rows(df)
    df_identities = set()
    for row in df_rows:
        try:
            df_identities.add((str(row.get('_page', '')), str(row.get('_table', '')), int(row.get('_row'))))
        except (TypeError, ValueError):
            continue
    for page, table_infos in tables_by_page.items():
        metadata = page_metadata.get(page, {'values': {}, 'evidence': []})
        for item in table_infos:
            body_row = item['body_header_row']
            if body_row is None:
                continue
            info = item['info']; grid = info['grid']; cells = item['cells']; names = info['names']
            body_names = item['body_names']
            columns = item['body_columns']
            name_col = columns.get('COMMON_NAME'); entry_col = columns.get('SOURCE_ENTRY'); count_col = columns.get('COUNT')
            for field, col in (('COMMON_NAME', name_col), ('SOURCE_ENTRY', entry_col), ('COUNT', count_col)):
                if col is not None:
                    routes[f'{page}/{item["table"]}/{body_names.get(col, f"COL_{col}")}'] = field
            for row in range(int(body_row) + 1, int(grid.get('n_rows', 0))):
                raw_species_cell = cells.get((row, name_col), {}) if name_col is not None else {}
                raw_entry_cell = cells.get((row, entry_col), {}) if entry_col is not None else {}
                raw_count_cell = cells.get((row, count_col), {}) if count_col is not None else {}
                species_text, species_state, species_raw = _read_direct(raw_species_cell, policy)
                partial_entry, entry_state, entry_raw = _read_direct(raw_entry_cell, policy)
                total_text, total_state, total_raw = _read_direct(raw_count_cell, policy)
                count = _parse_total(total_text)
                if total_text and not count:
                    audit.append({'page': page, 'table': item['table'], 'row': row,
                                  'issue': 'unresolved_brush_total_literal', 'raw_text': total_text,
                                  'policy_state': total_state, 'count_column': count_col})
                if (norm_label(species_text) == 'ADDITIONAL_SPECIES' or
                        norm_label(species_text) in {'SPECIES', 'TOTAL', 'TOTALS'}):
                    audit.append({'page': page, 'table': item['table'], 'row': row,
                                  'issue': 'non_observation_brush_heading', 'raw_text': species_text,
                                  'partial_counts_raw': entry_raw, 'total_raw': total_raw})
                    continue
                legend_instruction = bool(re.search(r'REMAINING\s*,?\s*UNSORTED|SINGLE\s+OT\s+GLASS\s+VIAL', entry_raw, re.I))
                if legend_instruction and not count:
                    audit.append({'page': page, 'table': item['table'], 'row': row,
                                  'issue': 'non_observation_brush_legend_instruction',
                                  'species_text': species_text, 'partial_counts_raw': entry_raw})
                    continue
                has_partial = bool(partial_entry and entry_state != 'arrow_not_direct')
                has_total = bool(count)
                if not has_partial and not has_total:
                    if species_text or total_raw or entry_raw:
                        audit.append({'page': page, 'table': item['table'], 'row': row,
                                      'issue': 'non_observation_brush_row_without_direct_count_or_tally',
                                      'species_text': species_text, 'species_state': species_state,
                                      'partial_counts_raw': entry_raw, 'partial_state': entry_state,
                                      'total_raw': total_raw, 'total_state': total_state})
                    continue
                common_name = _literal_common_name(species_text)
                if not common_name:
                    audit.append({'page': page, 'table': item['table'], 'row': row,
                                  'issue': 'brush_observation_missing_species_text',
                                  'partial_counts_raw': entry_raw, 'total_raw': total_raw})
                record = {value: '' for value in header_names.values()}
                metadata_values = metadata['values']
                for field, value in metadata_values.items():
                    target = header_names.get(norm_label(field), field)
                    if target in record or not header_names:
                        record[target] = value
                for field, value in (('COMMON_NAME', common_name), ('COUNT', count)):
                    target = header_names.get(norm_label(field), field)
                    if target in record or not header_names:
                        record[target] = value
                record['SOURCE_ENTRY'] = partial_entry if has_partial else ''
                record['SOURCE_TOTALS_RAW'] = total_raw
                record['SOURCE_SPECIES_RAW'] = species_raw
                record['TREATMENT'] = ''
                field_source_columns = {}
                for field, col, raw_cell in (
                    ('COMMON_NAME', name_col, raw_species_cell),
                    ('SOURCE_ENTRY', entry_col, raw_entry_cell),
                    ('COUNT', count_col, raw_count_cell),
                ):
                    field_source_columns[field] = {
                        'source_column': body_names.get(col, f'COL_{col}') if col is not None else '',
                        'grid_column': col, 'source': 'grid_cell',
                        'source_bbox': raw_cell.get('bbox', []),
                    }
                for field in _CANONICAL_FIELDS:
                    if field in field_source_columns:
                        continue
                    meta_candidate = next((entry for entry in metadata['evidence']
                                           if entry.get('field') == field and entry.get('value_column') is not None), None)
                    if field in {'DATE_COLLECTED', 'DATE_SORTED', 'SITE', 'BRUSH_NUMBER',
                                 'SAMPLING_ROUND', 'COMPOSITE_NUMBER', 'SAMPLING_PROPORTION', 'SORTED_BY'} and meta_candidate:
                        field_source_columns[field] = {
                            'source_column': meta_candidate.get('value_source_column', ''),
                            'grid_column': meta_candidate.get('value_column'),
                            'source': 'same_page_source_header_metadata',
                            'label_source_column': meta_candidate.get('label_source_column', ''),
                            'label_grid_column': meta_candidate.get('label_column'),
                            'raw_text': meta_candidate.get('value_text', meta_candidate.get('raw_text', '')),
                        }
                    elif field in {'COLLECTION_YEAR', 'COLLECTION_MONTH'} and metadata_values.get('DATE_COLLECTED'):
                        date_source = next((entry for entry in metadata['evidence']
                                            if entry.get('field') == 'DATE_COLLECTED' and entry.get('parsed_date')), None)
                        field_source_columns[field] = {
                            'source_column': date_source.get('value_source_column', '') if date_source else '',
                            'grid_column': date_source.get('value_column') if date_source else None,
                            'source': 'derived_from_strictly_parsed_source_date',
                        }
                    elif field == 'TREATMENT':
                        field_source_columns[field] = {'source_column': '', 'grid_column': None,
                                                       'source': 'not_written_on_form'}
                    else:
                        field_source_columns[field] = {'source_column': '', 'grid_column': None,
                                                       'source': 'no_same_page_metadata_evidence'}
                raw_evidence = {
                    'COMMON_NAME': {'raw_text': species_raw, 'formatted_value': common_name,
                                    'state': species_state, 'source_column': name_col,
                                    'bbox': raw_species_cell.get('bbox', [])},
                    'SOURCE_ENTRY': {'raw_text': entry_raw, 'formatted_value': partial_entry,
                                     'state': entry_state, 'source_column': entry_col,
                                     'bbox': raw_entry_cell.get('bbox', [])},
                    'COUNT': {'raw_text': total_raw, 'selected_text': total_text,
                              'formatted_value': count, 'state': total_state,
                              'source_column': count_col, 'bbox': raw_count_cell.get('bbox', [])},
                }
                record.update({
                    '_page': page, '_table': item['table'], '_row': row,
                    '_source_columns': json.dumps([body_names.get(col, f'COL_{col}')
                                                   for col in (name_col, entry_col, count_col) if col is not None]),
                    '_source_cell_evidence': json.dumps(raw_evidence, ensure_ascii=False),
                    '_page_metadata_evidence': json.dumps(metadata['evidence'], ensure_ascii=False),
                    '_source_panel_id': f'{page}/{item["table"]}/body_row_{row}',
                    '_authoritative_fields': json.dumps(_CANONICAL_FIELDS),
                    '_field_source_columns': json.dumps(field_source_columns, ensure_ascii=False),
                    '_suppress_page_metadata': json.dumps(['SITE']),
                })
                output.append(record)
                if (page, item['table'], row) not in df_identities:
                    audit.append({'page': page, 'table': item['table'], 'row': row,
                                  'issue': 'grid_observation_missing_from_formatted_records'})
    return output, routes, audit

