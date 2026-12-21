import json

import re

from pathlib import Path

from .common import load_json, norm_label

from .confidence_policy import decide as confidence_decide

from .null_policy import is_null

from .w78_policies import site_code

HOLDFAST_DIAMETER_HEADERS = {'HFDIAM', 'HF_DIAM', 'DIAM_HF', 'DIAMHF', 'HLD_DIAM'}


_HOLDFAST_TOKEN = re.compile(r'(?:^|_)(?:' + '|'.join(sorted(HOLDFAST_DIAMETER_HEADERS)) + r')(?:_|$)')


_FRONDS_COUNT = re.compile(r'[0-9]+')


_DIAMETER = re.compile(r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)')


_PLANT_ABSENCE = re.compile(r'NO\s+PLANTS?', re.I)


_ROLE_NAMES = {
    'TRANSECT': {'TR', 'TRANSECT'},
    'SECTION': {'SECTION'},
    'SIDE': {'SIDE'},
    'FRONDS': {'FRONDS'},
    'HLD_DIAM': HOLDFAST_DIAMETER_HEADERS,
    'NOTES': {'NOTE', 'NOTES'},
}


_RESERVED_SITE_TOKENS = {
    'DATE', 'SITE', 'TR', 'TRANSECT', 'SECTION', 'SIDE', 'FRONDS', 'F1M',
    'NOTES', 'NOTE', 'KELP', 'COUNT', 'OBSERVER', 'OBS', 'SAMPLE', 'SAMPLED',
}


def _as_rows(df):
    if hasattr(df, 'iterrows'):
        return [row.to_dict() for _, row in df.iterrows()]
    return [dict(row) for row in (df or [])]


def _grid_names(grid):
    cells = {(int(cell['row']), int(cell['col'])): cell for cell in grid.get('cells', [])}
    names = {}
    seen = {}
    header_row = int(grid.get('header_row', 0))
    for col in range(int(grid.get('n_cols', 0))):
        value = str(cells.get((header_row, col), {}).get('text') or '').strip()
        name = norm_label(value) or f'COL_{col}'
        seen[name] = seen.get(name, 0) + 1
        names[col] = name if seen[name] == 1 else f'{name}_{seen[name]}'
    return names, cells


def _table_entries(tables):
    if not isinstance(tables, dict):
        return []
    result = []
    for key, value in tables.items():
        if isinstance(key, tuple) and len(key) == 2:
            page, table = map(str, key)
            info = value if isinstance(value, dict) else {'grid': value}
        elif isinstance(value, dict) and 'grid' in value:
            page, table = str(value.get('page', '')), str(value.get('table', ''))
            if not page or not table:
                continue
            info = value
        elif isinstance(value, dict):
            page = str(key)
            for table, table_info in value.items():
                if isinstance(table_info, dict) and 'grid' in table_info:
                    result.append((page, str(table), table_info))
            continue
        else:
            continue
        result.append((page, table, info))
    return result


def _cell_role(text):
    upper = str(text or '').upper()
    normalized = norm_label(upper)
    roles = set()
    if re.search(r'(?<![A-Z0-9])(?:F\s*_?\s*1M|FRONDS?)(?![A-Z0-9])', upper):
        roles.add('FRONDS')
    if normalized in _ROLE_NAMES['HLD_DIAM'] or ('FRONDS' in roles and _HOLDFAST_TOKEN.search(normalized)):
        roles.add('HLD_DIAM')
    if re.search(r'(?<![A-Z0-9])(?:TRANSECT|TR)(?![A-Z0-9])', upper):
        roles.add('TRANSECT')
    if re.search(r'(?<![A-Z0-9])SECTION(?![A-Z0-9])', upper):
        roles.add('SECTION')
    if re.search(r'(?<![A-Z0-9])SIDE(?![A-Z0-9])', upper):
        roles.add('SIDE')
    if re.search(r'(?<![A-Z0-9])NOTES?(?![A-Z0-9])', upper):
        roles.add('NOTES')
    is_index = normalized in {'', 'INDEX', 'ROW', 'ROW_NUMBER', 'NUMBER', 'NO'} or normalized == '#'
    if '#' in upper:
        is_index = True
    if is_index and roles:
        return None, True, sorted(roles), True
    if len(roles) == 1:
        role = next(iter(roles))
        return role, is_index, sorted(roles), False
    if len(roles) > 1:
        return None, is_index, sorted(roles), True
    if normalized in {'F_1M', 'F1M'}:
        return 'FRONDS', is_index, ['FRONDS'], False
    if normalized in {'TR', 'TRANSECT'}:
        return 'TRANSECT', is_index, ['TRANSECT'], False
    if normalized in {'SECTION', 'SIDE', 'NOTE', 'NOTES'}:
        role = 'NOTES' if normalized in {'NOTE', 'NOTES'} else normalized
        return role, is_index, [role], False
    return None, is_index, [], False


def _header_columns(grid):
    header_row = int(grid.get('header_row', 0))
    n_cols = int(grid.get('n_cols', 0))
    by_location = {(int(cell['row']), int(cell['col'])): cell for cell in grid.get('cells', [])}
    result = {}
    for col in range(n_cols):
        pieces = []
        for row in sorted({r for r, c in by_location if c == col and r <= header_row}):
            text = str(by_location[(row, col)].get('text') or '').strip()
            if text and text not in pieces:
                pieces.append(text)
        result[col] = ' '.join(pieces)
    return result, by_location


def _column_blocks(header_texts, n_cols):
    roles = {col: _cell_role(header_texts.get(col, '')) for col in range(n_cols)}
    blocks = []
    current = []
    for col in range(n_cols):
        text = str(header_texts.get(col, '')).strip()
        role, is_index, _, _ = roles[col]
        if not text:
            if current:
                blocks.append(current)
                current = []
            continue
        if is_index and current and any(roles[item][0] for item in current):
            blocks.append(current)
            current = []
        current.append(col)
    if current:
        blocks.append(current)
    return blocks, roles


def _crop_offset(info):
    crop = info.get('crop')
    if not crop:
        table_dir = info.get('table_dir')
        if table_dir:
            path = Path(table_dir) / 'crop.json'
            if path.exists():
                try:
                    crop = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    crop = None
    if not crop:
        return (0.0, 0.0)
    offset = crop.get('offset')
    if offset and len(offset) >= 2:
        return float(offset[0]), float(offset[1])
    bbox = crop.get('bbox') or []
    if len(bbox) == 4:
        return float(bbox[0]), float(bbox[1])
    return (0.0, 0.0)


def _page_bbox(cell, info):
    bbox = cell.get('bbox') or []
    if len(bbox) != 4:
        return None
    ox, oy = _crop_offset(info)
    x1, y1, x2, y2 = map(float, bbox)
    return [x1 + ox, y1 + oy, x2 + ox, y2 + oy]


def _overlap_fraction(first, second):
    if not first or not second:
        return 0.0
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    overlap = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    areas = [max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) for box in (first, second)]
    smaller = min(areas)
    return overlap / smaller if smaller else 0.0


def _explicit_null(cell):
    raw = str(cell.get('text_before_arrow') or cell.get('text') or '').strip()
    return bool(raw and is_null(raw))


def _has_ink(cell):
    if cell.get('frame_only_blank'):
        return False
    if 'ink' not in cell or cell.get('ink') is None:
        return True
    try:
        return float(cell.get('ink') or 0) > 0
    except (TypeError, ValueError):
        return False


def _read_cell(cell, row, col, cells, policy):
    text = str(cell.get('text') or '').strip()
    if not text:
        return '', 'blank', {'raw_text': str(cell.get('text_before_arrow') or ''), 'column': col}
    if is_null(text):
        return '', 'explicit_null_mark', {'raw_text': text, 'column': col}
    selected, state, threshold = confidence_decide(cell, policy)
    if not selected:
        return '', state, {'raw_text': text, 'confidence': cell.get('conf', 0),
                           'threshold': threshold, 'column': col}
    if cell.get('filled_by') == 'arrow':
        anchor_row = cell.get('filled_from_row')
        try:
            anchor_row = int(anchor_row)
        except (TypeError, ValueError):
            return '', 'unanchored_arrow', {'raw_text': text, 'column': col}
        anchor = cells.get((anchor_row, col), {})
        anchor_text = str(anchor.get('text') or '').strip()
        anchor_selected, anchor_state, anchor_threshold = confidence_decide(anchor, policy)
        if (anchor.get('filled_by') == 'arrow' or not anchor_selected or
                not _has_ink(anchor) or anchor_text.casefold() != text.casefold()):
            return '', 'invalid_arrow_anchor', {'raw_text': text, 'column': col,
                'anchor_row': anchor_row, 'anchor_state': anchor_state,
                'anchor_threshold': anchor_threshold}
        for between_row in range(anchor_row + 1, int(row) + 1):
            between = cells.get((between_row, col), {})
            if _explicit_null(between):
                return '', 'explicit_null_arrow_barrier', {'raw_text': text, 'column': col,
                    'anchor_row': anchor_row, 'barrier_row': between_row}
        return selected, 'valid_anchored_arrow', {'raw_text': text, 'column': col,
            'anchor_row': anchor_row, 'confidence': cell.get('conf', 0), 'threshold': threshold}
    if not _has_ink(cell):
        return '', 'no_visible_body_ink', {'raw_text': text, 'column': col,
                           'confidence': cell.get('conf', 0), 'threshold': threshold}
    return selected, state, {'raw_text': text, 'column': col,
        'confidence': cell.get('conf', 0), 'threshold': threshold}


def _page_text_support(cell, value, policy):
    page_text = re.sub(r'\s+', ' ', str(cell.get('text_page') or '').strip())
    candidate = re.sub(r'\s+', ' ', str(value or '').strip())
    if not page_text or page_text != candidate:
        return False
    confidence = float(cell.get('conf_page') or 0)
    page_cell = {'text': page_text, 'text_page': page_text, 'text_cell': '',
                 'conf': confidence, 'conf_page': confidence, 'conf_cell': 0,
                 'source': 'page_ocr'}
    selected, _, _ = confidence_decide(page_cell, policy)
    return selected == page_text


def _unheaded_transect_shaft(cell, value, column, rejected_runs, policy):
    if value != '1' or cell.get('filled_by') or _page_text_support(cell, value, policy):
        return []
    bbox = cell.get('bbox') or []
    if len(bbox) != 4:
        return []
    top, bottom = map(float, bbox[1::2])
    height = bottom-top
    if height <= 0:
        return []
    return [run for run in rejected_runs if run.get('col') == column and
            run['y2']-run['y1'] >= 1.8*height and
            min(bottom, run['y2']) - max(top, run['y1']) >= .25*height]


def _context_supports_presence(field, cell, value, state, policy):
    raw_value = str(cell.get('text') or '').strip()
    if field not in {'SIDE', 'TRANSECT'} or not value or raw_value != '1':
        return True
    if state == 'valid_anchored_arrow' or _page_text_support(cell, raw_value, policy):
        return True
    try:
        confidence = float(cell.get('conf') or 0)
        review_threshold = float(policy.get('conf_review', 1.0))
    except (TypeError, ValueError):
        return False
    return confidence >= review_threshold


def _normalize_context(field, raw):
    value = re.sub(r'\s+', ' ', str(raw or '').strip()).upper()
    compact = value.replace(' ', '')
    if field == 'SECTION':
        if compact in {'20', '0-20'}:
            return '0-20', True
        if compact in {'40', '20-40'}:
            return '21-40', True
        return str(raw or '').strip(), False
    if field == 'SIDE':
        if compact in {'I', '1'}:
            return 'INSHORE', True
        if compact in {'O', '0'}:
            return 'OFFSHORE', True
        return str(raw or '').strip(), False
    if field == 'TRANSECT':
        return (str(raw or '').strip(), bool(re.fullmatch(r'\d+(?:\.\d+)?', compact)))
    return str(raw or '').strip(), False


def _source_site_tokens(tables_by_page):
    tokens = {}
    for page, entries in tables_by_page.items():
        found = set()
        for _, info, header_texts, _, _ in entries:
            grid = info['grid']
            header_row = int(grid.get('header_row', 0))
            for cell in grid.get('cells', []):
                if int(cell.get('row', 0)) > header_row:
                    continue
                text = str(cell.get('text') or '').strip()
                explicit = re.search(r'\bSITE\s*:?\s*([A-Za-z]{2,8})\b', text, re.I)
                if explicit:
                    found.add(explicit.group(1).upper())
                elif int(cell.get('row', 0)) < header_row and re.fullmatch(r'[A-Za-z]{3,8}', text):
                    candidate = text.upper()
                    if candidate not in _RESERVED_SITE_TOKENS:
                        found.add(candidate)
        tokens[page] = found
    return tokens


def _metadata_for_page(value):
    if not isinstance(value, dict):
        return {}
    metadata = value.get('metadata')
    return metadata if isinstance(metadata, dict) else value


def _annual_header_site(raw_page, body_panels, site_tokens):
    authority = raw_page.get('site_authority', {}) if isinstance(raw_page, dict) else {}
    if authority.get('survey') != 'BENTHIC_KELP' or not authority.get('source_context_sha256'):
        return {}
    codes = set(authority.get('codes') or [])
    site = str(_metadata_for_page(raw_page).get('SITE') or '').strip()
    if not codes or not re.fullmatch(r'[A-Za-z]{3,8}', site):
        return {}
    corrected = site_code(site, codes)
    if corrected not in codes:
        return {}
    candidate_evidence = [item for item in raw_page.get('evidence', []) if item.get('field') == 'SITE']
    if len(candidate_evidence) != 1:
        return {}
    site_evidence = candidate_evidence[0]
    if site_evidence.get('ambiguous') or site_evidence.get('accepted') != site or not body_panels:
        return {}
    body_bounds = []
    for panel in body_panels:
        header_row = int(panel['grid'].get('header_row', 0))
        header_bbox = _page_bbox(panel['cells'].get((header_row,panel['fronds_col']),{}), panel['info'])
        if not header_bbox:
            return {}
        ox, oy = _crop_offset(panel['info'])
        rows, cols = panel['grid'].get('row_bounds', []), panel['grid'].get('col_bounds', [])
        if rows and cols:
            body_bounds.append([ox+cols[0][0], oy+rows[0][0], ox+cols[-1][1], oy+rows[-1][1], header_bbox[3]-header_bbox[1]])
        else:
            return {}
    body_left = min(item[0] for item in body_bounds)
    body_top = min(item[1] for item in body_bounds)
    body_right = max(item[2] for item in body_bounds)
    body_bottom = max(item[3] for item in body_bounds)
    header_gap = max(45, 2 * max(item[4] for item in body_bounds))
    scoped = []
    same_box_methods = {'label_and_value_same_CV_box', 'combined_label_value_same_CV_box',
                        'table_top_header_labeled_value_same_CV_box'}
    separate_box_methods = {'nearest_same_line_label_value', 'table_top_header_nearest_same_line_label_value'}
    for item in site_evidence.get('candidates', []):
        value_box = item.get('bbox') or []
        method = item.get('method')
        label_box = value_box if method in same_box_methods else item.get('label_bbox', [])
        if (item.get('value') != site or len(value_box) != 4 or len(label_box) != 4
                or method not in same_box_methods | separate_box_methods
                or not all(body_top-header_gap <= box[3] <= body_top and body_left <= (box[0]+box[2])/2 <= body_right
                           for box in (label_box,value_box))):
            continue
        scoped.append({**item,'label_bbox':label_box})
    if not scoped:
        return {}
    competing = set(site_tokens)
    for panel in body_panels:
        tr_col = panel['context_cols'].get('TRANSECT')
        for (row, col), cell in panel['cells'].items():
            if row <= panel['grid'].get('header_row', 0):
                continue
            literal = str(cell.get('text_page') or '').strip().upper()
            if (re.fullmatch(r'[A-Z]{3,8}', literal) and cell.get('conf_page', 0) >= .5
                    and (col == tr_col or site_code(literal,codes) in codes)):
                competing.add(literal)
    for box in raw_page.get('source_boxes', []):
        bounds, literal = box.get('bbox') or [], str(box.get('text') or '').strip()
        if len(bounds) != 4 or box.get('conf',0) < .5:
            continue
        center_x, center_y = (bounds[0]+bounds[2])/2, (bounds[1]+bounds[3])/2
        if not body_top <= center_y <= body_bottom:
            continue
        labeled = re.fullmatch(r'SITE\s*:?\s*([A-Z]{3,8})', literal, re.I)
        margin = center_x < body_left or center_x > body_right
        if labeled:
            competing.add(labeled[1].upper())
        elif (re.fullmatch(r'[A-Z]{3,8}', literal) and literal not in _RESERVED_SITE_TOKENS
              and (margin or site_code(literal,codes) in codes)):
            competing.add(literal)
    conflicts = sorted(literal for literal in competing if site_code(literal,codes) != corrected)
    proof = {'method':'annual_kelp_labeled_page_header', 'raw_literal':site,
             'raw_header_candidates':scoped, 'site_authority':authority,
             'body_grid_top':body_top, 'competing_site_literals':conflicts,
             'status':'conflicting' if conflicts else 'resolved',
             'recognition_rule':'closed_site_V_U_authority' if corrected != site else 'exact_site_code',
             'value':corrected if not conflicts else ''}
    return proof


def _header_lookup(header):
    if isinstance(header, dict):
        values = header.get('headers', [])
    else:
        values = header or []
    return {norm_label(value): str(value) for value in values}


def _target_name(field, header_names):
    return header_names.get(norm_label(field), field)


def _apply_plant_notation(candidate, header_names, audit):
    record = candidate['record']
    notes_target = _target_name('NOTES', header_names)
    literal = str(record.get(notes_target) or '').strip()
    if not re.search(r'(?<![A-Z0-9])[XM]\s*[0-9]+', literal, re.I):
        return record
    note_evidence = json.loads(record['_source_cell_evidence']).get('NOTES', {})
    match = re.fullmatch(r'([XM])\s*([0-9]+)', literal, re.I)
    issue = ''
    if not match:
        issue = 'mixed_or_unresolved_kelp_plant_notation'
    elif note_evidence.get('state') == 'valid_anchored_arrow':
        issue = 'kelp_plant_notation_requires_direct_writing'
    else:
        symbol, digits = match[1].upper(), match[2].lstrip('0')
        if not digits or len(digits) > 2:
            issue = 'kelp_plant_notation_count_outside_1_to_99'
        elif 'MULT_PLANT' not in header_names:
            issue = 'kelp_multiple_plants_schema_field_unavailable'
    location = {key: candidate[key] for key in ('page', 'table', 'row')}
    evidence = {'field': 'NOTES', 'literal': literal, 'source_cell': note_evidence}
    if issue:
        audit.append({**location, **evidence, 'issue': issue})
        record['_kelp_notation_issues'] = json.dumps([{**evidence, 'issue': issue}], ensure_ascii=False)
        return record
    count = int(digits)
    record[notes_target] = ''
    treatment = 'multiple_plants_same_holdfast' if symbol == 'M' else 'identical_plants'
    notation = {**evidence, 'kind': treatment, 'count': count}
    record['_kelp_plant_notation'] = json.dumps(notation, ensure_ascii=False)
    audit.append({**location, **notation, 'issue': 'applied_kelp_plant_notation'})
    record[_target_name('MULT_PLANT', header_names)] = str(count)
    field_sources = json.loads(record['_field_source_columns'])
    field_sources['MULT_PLANT'] = {
        **field_sources['NOTES'], 'method': 'literal_kelp_plant_notation',
        'source_text': literal, 'notation_kind': treatment,
    }
    record['_field_source_columns'] = json.dumps(field_sources, ensure_ascii=False)
    return record


def _panel_definitions(page, table, info):
    grid = info['grid']
    header_texts, cells = _header_columns(grid)
    blocks, roles = _column_blocks(header_texts, int(grid.get('n_cols', 0)))
    audit = []
    panels = []
    for col, text in header_texts.items():
        role, _, found, merged = roles[col]
        if merged:
            audit.append({'page': page, 'table': table, 'issue': 'unresolved_merged_header',
                          'column': col, 'header_text': text, 'roles': found})
    for block_index, block in enumerate(blocks):
        field_cols = {}
        for col in block:
            role = roles[col][0]
            if role:
                field_cols.setdefault(role, []).append(col)
        fronds_columns = field_cols.get('FRONDS', [])
        merged_measurements = [col for col in block if {'FRONDS', 'HLD_DIAM'} <= set(roles[col][2])]
        diameter_columns = field_cols.get('HLD_DIAM', [])
        diameter_col = diameter_columns[0] if len(diameter_columns) == len(fronds_columns) == 1 and not merged_measurements else None
        if diameter_columns and fronds_columns and diameter_col is None:
            audit.append({'page': page, 'table': table, 'issue': 'ambiguous_kelp_diameter_columns',
                          'block': block_index, 'diameter_columns': diameter_columns, 'fronds_columns': fronds_columns})
        for fronds_col in sorted(fronds_columns + merged_measurements):
            header_row = int(grid.get('header_row', 0))
            site_candidates = []
            for source_cell in grid.get('cells', []):
                if int(source_cell.get('row', 0)) >= header_row or int(source_cell.get('col', -1)) not in block:
                    continue
                source_text = str(source_cell.get('text') or '').strip()
                explicit = re.search(r'\bSITE\s*:?\s*([A-Za-z]{2,8})\b', source_text, re.I)
                if explicit:
                    site_candidates.append({'value': explicit.group(1).upper(), 'column': int(source_cell['col']),
                                            'raw_text': source_text, 'bbox': source_cell.get('bbox', [])})
                elif re.fullmatch(r'[A-Za-z]{3,8}', source_text):
                    value = source_text.upper()
                    if value not in _RESERVED_SITE_TOKENS:
                        site_candidates.append({'value': value, 'column': int(source_cell['col']),
                                                'raw_text': source_text, 'bbox': source_cell.get('bbox', [])})
            site_values = {item['value'] for item in site_candidates}
            panel = {'page': page, 'table': table, 'info': info, 'grid': grid,
                     'cells': cells, 'header_texts': header_texts,
                     'block_index': block_index, 'block': block,
                     'fronds_col': fronds_col, 'merged_measurements': fronds_col in merged_measurements,
                     'diameter_col': None if fronds_col in merged_measurements else diameter_col,
                     'context_cols': {}, 'route_count': 1,
                     'site_value': next(iter(site_values)) if len(site_values) == 1 else '',
                     'site_candidates': site_candidates,
                     'site_ambiguous': len(site_values) > 1}
            if panel['site_ambiguous']:
                audit.append({'page': page, 'table': table, 'issue': 'ambiguous_panel_site_header',
                              'block': block_index, 'site_candidates': site_candidates})
            for field in ('TRANSECT', 'SECTION', 'SIDE', 'NOTES'):
                candidates = field_cols.get(field, [])
                if not candidates:
                    continue
                distances = [(abs(candidate - fronds_col), candidate) for candidate in candidates]
                nearest_distance = min(distance for distance, _ in distances)
                nearest = [candidate for distance, candidate in distances if distance == nearest_distance]
                if len(nearest) == 1:
                    panel['context_cols'][field] = nearest[0]
                    panel['route_count'] += 1
                else:
                    audit.append({'page': page, 'table': table, 'issue': 'ambiguous_nearest_panel_route',
                                  'field': field, 'fronds_column': fronds_col, 'candidates': nearest})
            panel['unresolved_context_cols'] = [
                col for col in block if roles[col][3]
            ]
            panels.append(panel)
    return panels, audit, header_texts, cells


def interpret_kelp_records(df, tables, pages, header, original_export_policy):
    header_names = _header_lookup(header)
    policy = original_export_policy or {'conf_pass_rate': 0.5}
    table_entries = _table_entries(tables)
    tables_by_page = {}
    audit = []
    routes = {}
    panels = []
    for page, table, raw_info in table_entries:
        info = dict(raw_info)
        grid = info.get('grid')
        if not isinstance(grid, dict) or not grid.get('cells'):
            audit.append({'page': page, 'table': table, 'issue': 'missing_grid_evidence'})
            continue
        names, cells = _grid_names(grid)
        supplied_names = info.get('names')
        if isinstance(supplied_names, dict):
            names = {int(col): str(name) for col, name in supplied_names.items()}
        info['names'] = names
        info['cells'] = {(int(cell['row']), int(cell['col'])): cell for cell in grid.get('cells', [])}
        table_dir = info.get('table_dir')
        arrows_path = Path(table_dir) / 'arrows.json' if table_dir else None
        arrows = load_json(arrows_path) if arrows_path and arrows_path.is_file() else {}
        info['unheaded_runs'] = [run for run in arrows.get('rejected_runs', [])
                                 if str(run.get('reason') or '').startswith('no_visual_arrowhead;') and
                                 all(key in run for key in ('y1', 'y2'))] if arrows.get('require_visual_arrowhead') else []
        panel_list, table_audit, header_texts, _ = _panel_definitions(page, table, info)
        audit.extend(table_audit)
        for panel in panel_list:
            fcol = panel['fronds_col']
            if not panel['merged_measurements']:
                routes[f'{page}/{table}/{names.get(fcol, f"COL_{fcol}")}'] = _target_name('FRONDS', header_names)
            dcol = panel['diameter_col']
            if dcol is not None:
                routes[f'{page}/{table}/{names.get(dcol, f"COL_{dcol}")}'] = _target_name('HLD_DIAM', header_names)
            for field, col in panel['context_cols'].items():
                routes[f'{page}/{table}/{names.get(col, f"COL_{col}")}'] = _target_name(field, header_names)
            panel['names'] = names
            panel['table_index'] = len(panels)
            panels.append(panel)
        tables_by_page.setdefault(page, []).append((table, info, header_texts, names, panel_list))
    site_tokens = _source_site_tokens(tables_by_page)
    panels_by_page = {}
    for panel in panels:
        panels_by_page.setdefault(panel['page'], []).append(panel)
    site_scopes = {}
    for page, detail in (pages or {}).items():
        scope = _annual_header_site(detail, panels_by_page.get(str(page), []), site_tokens.get(str(page), set()))
        if scope:
            site_scopes[str(page)] = scope
            audit.append({'page':str(page), 'issue':'annual_kelp_header_site_scope', **scope})
    pages = {page:{key:value for key,value in detail.items() if key not in {'site_authority','source_boxes'}}
             if isinstance(detail, dict) else detail for page,detail in (pages or {}).items()}
    marker_pages = set()
    numeric_transects = {}
    for panel in panels:
        tr_col = panel['context_cols'].get('TRANSECT')
        if tr_col is None:
            continue
        grid = panel['grid']
        start = int(grid.get('header_row', 0)) + 1
        for row in range(start, int(grid.get('n_rows', 0))):
            cell = panel['cells'].get((row, tr_col), {})
            selected, state, evidence = _read_cell(cell, row, tr_col, panel['cells'], policy)
            if selected and not re.fullmatch(r'\d+(?:\.\d+)?', selected.strip()):
                marker_pages.add(panel['page'])
                audit.append({'page': panel['page'], 'table': panel['table'], 'row': row,
                              'issue': 'unresolved_alphabetic_tr_marker', 'column': tr_col,
                              'raw_text': selected, 'policy_state': state, 'evidence': evidence,
                              'site_metadata_suppressed': True})
            normalized, recognized = _normalize_context('TRANSECT', selected)
            if (recognized and _context_supports_presence('TRANSECT', cell, normalized, state, policy)):
                numeric_transects.setdefault(panel['page'], set()).add(normalized)
    page_site = {}
    for page, raw_page in (pages or {}).items():
        metadata = _metadata_for_page(raw_page)
        scoped = site_scopes.get(str(page), {})
        if scoped:
            page_site[str(page)] = scoped['value']
            continue
        site = str(metadata.get('SITE') or '').strip()
        evidence = raw_page.get('evidence', []) if isinstance(raw_page, dict) else []
        candidates = set(site_tokens.get(str(page), set()))
        if site:
            parts = {part.strip().upper() for part in re.split(r'[/,;|]', site) if part.strip()}
            candidates.update(parts)
        if isinstance(evidence, list):
            for item in evidence:
                if not isinstance(item, dict) or item.get('field') != 'SITE':
                    continue
                for candidate in item.get('candidates', []):
                    if candidate.get('value'):
                        candidates.add(str(candidate['value']).strip().upper())
        supported_transects = numeric_transects.get(str(page), set())
        multiple_transects = len(supported_transects) > 1
        site_scope_missing = len(supported_transects) != 1
        ambiguous = len(candidates) > 1 or str(page) in marker_pages or site_scope_missing
        if site and not ambiguous and re.fullmatch(r'[A-Za-z]{2,8}', site):
            page_site[str(page)] = site.upper()
        else:
            page_site[str(page)] = ''
        if ambiguous:
            audit.append({'page': str(page), 'issue': 'ambiguous_page_site_suppressed',
                          'site_candidates': sorted(candidates),
                          'alphabetic_tr_marker': str(page) in marker_pages,
                          'multiple_supported_numeric_transects': multiple_transects,
                          'site_scope_missing': site_scope_missing,
                          'supported_numeric_transects': sorted(supported_transects),
                          'page_metadata': raw_page})
    for page in tables_by_page:
        if page not in page_site:
            metadata = _metadata_for_page((pages or {}).get(page, {}))
            site = str(metadata.get('SITE') or '').strip()
            candidates = set(site_tokens.get(page, set()))
            if site:
                candidates.update(part.strip().upper() for part in re.split(r'[/,;|]', site) if part.strip())
            supported_transects = numeric_transects.get(page, set())
            multiple_transects = len(supported_transects) > 1
            site_scope_missing = len(supported_transects) != 1
            ambiguous = len(candidates) > 1 or page in marker_pages or site_scope_missing
            page_site[page] = site.upper() if site and not ambiguous and re.fullmatch(r'[A-Za-z]{2,8}', site) else ''
            if ambiguous:
                audit.append({'page': page, 'issue': 'ambiguous_page_site_suppressed',
                              'site_candidates': sorted(candidates),
                              'alphabetic_tr_marker': page in marker_pages,
                              'multiple_supported_numeric_transects': multiple_transects,
                              'site_scope_missing': site_scope_missing,
                              'supported_numeric_transects': sorted(supported_transects),
                              'page_metadata': metadata})
    df_rows = _as_rows(df)
    dataframe_identities = set()
    for row in df_rows:
        try:
            dataframe_identities.add((str(row.get('_page', '')), str(row.get('_table', '')),
                                      int(row.get('_row'))))
        except (TypeError, ValueError):
            continue
    candidates = []
    for panel in panels:
        page, table = panel['page'], panel['table']
        grid, cells = panel['grid'], panel['cells']
        fcol = panel['fronds_col']
        dcol = panel['diameter_col']
        output_fields = ['TRANSECT', 'SECTION', 'SIDE', 'FRONDS', 'NOTES']
        merged = panel['merged_measurements']
        if 'HLD_DIAM' in header_names or dcol is not None or merged:
            output_fields.append('HLD_DIAM')
        start = int(grid.get('header_row', 0)) + 1
        n_rows = int(grid.get('n_rows', 0))
        for row in range(start, n_rows):
            raw_evidence = {}
            values = {}
            supported = {}
            rejected_measurement = False
            location = {'page': page, 'table': table, 'row': row}
            source_columns = [panel['names'].get(fcol, f'COL_{fcol}')]
            fronds_cell = cells.get((row, fcol), {})
            fronds_value, fronds_state, fronds_evidence = _read_cell(fronds_cell, row, fcol, cells, policy)
            measurement_inputs = [('FRONDS', fcol, fronds_cell, fronds_value, fronds_state, fronds_evidence)]
            if dcol is not None:
                source_columns.append(panel['names'].get(dcol, f'COL_{dcol}'))
                diameter_cell = cells.get((row, dcol), {})
                diameter, state, evidence = _read_cell(diameter_cell, row, dcol, cells, policy)
                measurement_inputs.append(('HLD_DIAM', dcol, diameter_cell, diameter, state, evidence))
            for field, col, cell, selected, state, evidence in measurement_inputs:
                values[field] = ''
                proof = {**evidence, 'state': state, 'source_column': col,
                         'bbox': _page_bbox(cell, panel['info'])}
                raw_evidence[field] = proof
                if not selected:
                    continue
                literal_source = {**location, 'field': field, 'column': col, 'raw_text': selected}
                if not cell.get('filled_by') and _PLANT_ABSENCE.fullmatch(selected):
                    supported['explicit_plant_absence'] = True
                    issue = 'explicit_kelp_plant_absence'
                elif merged and not cell.get('filled_by') and _DIAMETER.fullmatch(selected):
                    supported['unassigned_measurement'] = True
                    issue = 'unresolved_merged_kelp_measurement'
                elif not merged and (_FRONDS_COUNT if field == 'FRONDS' else _DIAMETER).fullmatch(selected):
                    values[field] = selected
                    if field == 'FRONDS':
                        supported[field] = True
                    continue
                else:
                    rejected_measurement = True
                    issue = 'unresolved_merged_kelp_measurement' if merged else 'invalid_kelp_measurement_literal'
                proof.update(state=issue, original_policy_state=state,
                             page_ocr_text=cell.get('text_page', ''), cell_ocr_text=cell.get('text_cell', ''))
                if merged:
                    proof['unresolved_fields'] = ['FRONDS', 'HLD_DIAM']
                audit.append({**literal_source, 'issue': issue, 'evidence': proof})
            for field in ('TRANSECT', 'SECTION', 'SIDE', 'NOTES'):
                col = panel['context_cols'].get(field)
                if col is None:
                    values[field] = ''
                    continue
                source_columns.append(panel['names'].get(col, f'COL_{col}'))
                cell = cells.get((row, col), {})
                selected, state, evidence = _read_cell(cell, row, col, cells, policy)
                if field == 'TRANSECT':
                    shaft_runs = _unheaded_transect_shaft(cell, selected, col, panel['info']['unheaded_runs'], policy)
                    if shaft_runs:
                        evidence = {**evidence, 'unheaded_shaft_runs': shaft_runs,
                                    'page_ocr_text': cell.get('text_page', ''), 'original_policy_state': state}
                        selected, state = '', 'unresolved_cell_only_one_on_unheaded_shaft'
                        audit.append({'page': page, 'table': table, 'row': row, 'column': col,
                                      'issue': state, 'evidence': evidence})
                normalized, recognized = _normalize_context(field, selected)
                if field == 'TRANSECT' and not recognized:
                    normalized = ''
                values[field] = normalized
                raw_evidence[field] = {**evidence, 'state': state, 'raw_text': selected or evidence.get('raw_text', ''),
                                       'normalized_value': normalized, 'recognized': recognized,
                                       'source_column': col, 'bbox': _page_bbox(cell, panel['info'])}
                if field in {'SECTION', 'SIDE'} and selected and not recognized:
                    audit.append({'page': page, 'table': table, 'row': row,
                                  'issue': f'unresolved_{field.lower()}_literal', 'column': col,
                                  'raw_text': selected, 'policy_state': state,
                                  'source_cell_bbox': raw_evidence[field]['bbox']})
                context_presence = _context_supports_presence(field, cell, normalized, state, policy)
                raw_evidence[field]['presence_support'] = context_presence
                if (field in {'SIDE', 'TRANSECT'} and normalized and recognized and
                        not context_presence):
                    audit.append({'page': page, 'table': table, 'row': row,
                                  'issue': 'weak_cell_only_context_not_used_for_presence',
                                  'field': field, 'column': col, 'raw_text': selected,
                                  'confidence': cell.get('conf', 0),
                                  'review_threshold': policy.get('conf_review', 1.0),
                                  'page_ocr_text': cell.get('text_page', ''),
                                  'field_value_kept_if_row_supported': True})
                if field == 'TRANSECT' and recognized and context_presence:
                    supported['TRANSECT'] = True
                if field in {'SECTION', 'SIDE'} and recognized and context_presence:
                    supported[field] = True
                if field == 'NOTES' and not cell.get('filled_by') and _PLANT_ABSENCE.fullmatch(selected):
                    supported['explicit_plant_absence'] = True
                    audit.append({**location, 'field': field, 'column': col, 'raw_text': selected,
                                  'issue': 'explicit_kelp_plant_absence', 'evidence': raw_evidence[field]})
            for col in panel['unresolved_context_cols']:
                if merged and col == fcol:
                    continue
                cell = cells.get((row, col), {})
                text = str(cell.get('text') or '').strip()
                if text:
                    audit.append({'page': page, 'table': table, 'row': row,
                                  'issue': 'unresolved_merged_context_value', 'column': col,
                                  'header_text': panel['header_texts'].get(col, ''), 'raw_text': text,
                                  'source_cell_bbox': _page_bbox(cell, panel['info'])})
            if rejected_measurement and values.get('HLD_DIAM'):
                supported['HLD_DIAM'] = True
            has_measurement_or_absence = any(supported.get(field) for field in (
                'FRONDS', 'HLD_DIAM', 'explicit_plant_absence', 'unassigned_measurement'))
            uncorroborated_rejection = rejected_measurement and not has_measurement_or_absence
            if uncorroborated_rejection or not any(supported.values()):
                audit.append({'page': page, 'table': table, 'row': row,
                              'issue': 'non_observation_kelp_row',
                              'reason': ('rejected_measurement_without_independent_measurement_or_absence'
                                         if uncorroborated_rejection else 'no_fronds_numeric_tr_or_recognized_section_side'),
                              'field_states': {field: evidence.get('state', '')
                                               for field, evidence in raw_evidence.items()},
                              'raw_values': {field: evidence.get('raw_text', '')
                                             for field, evidence in raw_evidence.items()}})
                continue
            record = {name: '' for name in header_names.values()}
            field_source_columns = {
                'SITE': {'source_column': 'page_metadata:SITE', 'grid_column': None,
                         'source': 'page_metadata_or_ambiguous_blank'}
            }
            if panel['site_value']:
                panel_site_source = next(item for item in panel['site_candidates']
                                         if item['value'] == panel['site_value'])
                site_col = panel_site_source['column']
                field_source_columns['SITE'] = {
                    'source_column': panel['names'].get(site_col, f'COL_{site_col}'),
                    'grid_column': site_col,
                    'source': 'per_panel_header_site',
                    'raw_text': panel_site_source['raw_text'],
                }
            scoped_site = site_scopes.get(page, {})
            if not panel['site_value'] and scoped_site.get('value'):
                field_source_columns['SITE'] = {
                    'source_column':'page_metadata:SITE', 'grid_column':None, 'source':'page_metadata',
                    'raw_text':scoped_site['raw_literal'], 'method':scoped_site['method'],
                    'recognition_rule':scoped_site['recognition_rule'],
                    'source_context_sha256':scoped_site['site_authority']['source_context_sha256'],
                }
            measurement_columns = {'FRONDS': None if merged else fcol, 'HLD_DIAM': dcol}
            for field in output_fields:
                target = _target_name(field, header_names)
                if target in record or not header_names:
                    record[target] = values.get(field, '')
                col = measurement_columns.get(field, panel['context_cols'].get(field))
                source_kind = 'grid_cell'
                if col is None:
                    descriptor = next((candidate for candidate in panel['unresolved_context_cols']
                                       if field in _cell_role(panel['header_texts'].get(candidate, ''))[2]), None)
                    if descriptor is not None:
                        col = descriptor
                        source_kind = 'unresolved_header_descriptor'
                    else:
                        source_kind = 'no_header_route'
                field_source_columns[field] = {
                    'source_column': panel['names'].get(col, f'COL_{col}') if col is not None else '',
                    'grid_column': col,
                    'source': source_kind,
                }
            raw_page_metadata = (pages or {}).get(page, {})
            metadata = _metadata_for_page(raw_page_metadata)
            for field in ('DATE', 'OBS_CODE', 'YEAR', 'MONTH', 'SITE'):
                target = _target_name(field, header_names)
                if target in record and not record[target]:
                    metadata_value = str(metadata.get(field) or '').strip()
                    if field == 'SITE':
                        metadata_value = panel['site_value'] or page_site.get(page, '')
                    if metadata_value:
                        record[target] = metadata_value
            record.update({'_page': page, '_table': table, '_row': row,
                           '_source_columns': json.dumps(source_columns, ensure_ascii=False),
                           '_source_cell_evidence': json.dumps(raw_evidence, ensure_ascii=False),
                           '_page_metadata_evidence': json.dumps(raw_page_metadata, ensure_ascii=False),
                           '_source_panel_id': f'{page}/{table}/block_{panel["block_index"]}/fronds_{fcol}',
                           '_authoritative_fields': json.dumps(['SITE', *output_fields, *(['MULT_PLANT'] if 'MULT_PLANT' in header_names else [])]),
                           '_field_source_columns': json.dumps(field_source_columns, ensure_ascii=False),
                           '_suppress_page_metadata': json.dumps(['SITE', 'TRANSECT'])})
            if not panel['site_value'] and scoped_site.get('value'):
                record['_site_value_evidence'] = json.dumps(scoped_site, ensure_ascii=False)
            site_target = _target_name('SITE', header_names)
            if panel['site_value']:
                record[site_target] = panel['site_value']
            elif not record.get(site_target) and page_site.get(page):
                record[site_target] = page_site[page]
            candidate = {'record': record, 'page': page, 'table': table, 'row': row,
                         'bbox': raw_evidence['FRONDS'].get('bbox'),
                         'rank': (not merged, panel['route_count']), 'panel': panel}
            duplicate_index = next((index for index, previous in enumerate(candidates)
                                     if previous['page'] == page and
                                     _overlap_fraction(previous['bbox'], candidate['bbox']) >= 0.8), None)
            if duplicate_index is None:
                candidates.append(candidate)
            else:
                previous = candidates[duplicate_index]
                keep_new = candidate['rank'] > previous['rank']
                audit.append({'page': page, 'table': table, 'row': row,
                              'issue': 'overlapping_physical_fronds_cell_deduplicated',
                              'duplicate_table': previous['table'], 'duplicate_row': previous['row'],
                              'kept_table': table if keep_new else previous['table'],
                              'kept_row': row if keep_new else previous['row'],
                              'reason': 'more_unambiguous_header_routes' if candidate['rank'] != previous['rank']
                              else 'stable_input_order', 'overlap_fraction': _overlap_fraction(previous['bbox'], candidate['bbox'])})
                if keep_new:
                    candidates[duplicate_index] = candidate
            if (page, table, row) not in dataframe_identities:
                audit.append({'page': page, 'table': table, 'row': row,
                              'issue': 'grid_observation_missing_from_formatted_records'})
    output = []
    for candidate in candidates:
        if 'MULT_PLANT' in header_names or 'HLD_DIAM' in header_names:
            output.append(_apply_plant_notation(candidate, header_names, audit))
        else:
            output.append(candidate['record'])
    return output, routes, audit

