import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from ocr_pipeline.common import load_config, load_json, norm_label, page_dirs, save_json, table_dirs
from ocr_pipeline.history import KNOWN_SURVEY_FAMILIES
from ocr_pipeline.row_formatting import (
    _apply_source_schema_values, _derived_date_values, _expand, _format_interpreted_values,
    _frond_density_observation_decision, _frond_loss_duplicates, _frond_loss_observation_decision,
    _reject_invalid_cryptic_values, _target_column, make_contract,
)
from ocr_pipeline.stages import s10_records
from ocr_pipeline.survey_policies import master_codes
from ocr_pipeline.survey_records import (
    _fish_panel_header_context, frond_loss_columns, grid_names, interpret,
)
from ocr_runtime.empty60 import direct as direct_numeric

from .latest_w8 import VERSION as W8_VERSION, apply_w8
from .latest_overlap import select_overlaps


VERSION = 'review-records-v5'
METADATA = {'DATE', 'SITE', 'TRANSECT', 'OBS_CODE', 'VIS', 'DATE_COLLECTED', 'DATE_SORTED'}
BODY_FIELDS = {
    'DETRITUS': ('QUAD', 'SP_CODE', 'WET_WT'),
    'FROND_DENSITY': ('DIST', 'C_P_T', 'F_1M', 'F_SFC', 'SFC_LONG', 'MEAN_F', 'DEPTH'),
    'FROND_LOSS': ('PLANT', 'F_1M', 'NEW'),
    'QUAD': ('COUNT', 'SIZE'),
    'FISH': ('COUNT', 'SIZE'),
    'BENTHIC_QUADS': ('COUNT', 'SIZE'),
    'BENTHIC_FISH': ('COUNT', 'SIZE'),
}
CATALOG_FAMILIES = {'BENTHIC_FISH': 'FISH', 'BENTHIC_QUADS': 'QUAD', 'BENTHIC_KELP': 'KELP',
                    'BENTHIC_SWATH': 'SWATH', 'BENTHIC_UPC': 'UPC', 'BENTHIC_CRYPTIC_FISH': 'CRYPTIC FISH',
                    'CRYPTIC_FISH': 'CRYPTIC FISH', 'URCHIN': 'URCHINS'}
STANDALONE_DASHES = frozenset('-‐‑‒–—―−﹘﹣－')
OUTPUT_FILES = ('records_2_grid_v2.csv', 'records_3_arrows.csv', 'records_4_corrected.csv',
                'records_5_expanded.csv', 'records_6_aux.csv', 'records_7_final.csv',
                'record_interpretation.json', 'record_expansion.json', 'column_map.json',
                'established_rule_audit.json', 'record_table_overlaps.json')


def as_json(value, default):
    if isinstance(value, type(default)):
        return value
    if not isinstance(value, str) or not value:
        return default
    try:
        parsed = json.loads(value)
    except ValueError:
        return default
    return parsed if isinstance(parsed, type(default)) else default


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def records_identity(run, family, headers, w10_version):
    from .latest_pipeline import implementation_sha256

    inputs = ('latest_w8/receipt.json', 'w10_latest/header_receipt.json', 'w10_latest/input_binding.json',
              'w10_latest/header_calls.jsonl', 'w10_latest/qwen_readings.json',
              'w10_latest/target_decisions.json', 'w10_latest/site_vocabulary.json')
    return {'version': VERSION, 'W8': W8_VERSION, 'W10': w10_version, 'family': family, 'headers': headers,
            'implementation_sha256': implementation_sha256(),
            'inputs': {name: file_digest(run / name) for name in inputs}}


def value_text(value):
    if value is None or (not isinstance(value, (dict, list)) and pd.isna(value)):
        return ''
    return str(value).strip()


def row_key(record):
    return str(record['_page']), str(record['_table']), int(record['_row'])


def write_frame(frame, path):
    frame.fillna('').to_csv(path, index=False, encoding='utf-8-sig')


def table_views(view):
    tables = {}
    for page in page_dirs(view):
        for table in table_dirs(page):
            grid_path = table / 'grid_arrows.json'
            if not grid_path.is_file():
                continue
            grid = load_json(grid_path)
            names, cells = grid_names(grid)
            crop = load_json(table / 'crop.json')
            tables[page.name, table.name] = {
                'grid': grid, 'names': names, 'cells': cells,
                'offset': crop.get('offset', crop.get('bbox', [0, 0])[:2]),
                'page_dir': page, 'table_dir': table,
            }
    return tables


def page_box(cell, offset):
    box = cell.get('bbox')
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = map(float, box)
        dx, dy = map(float, offset)
    except (TypeError, ValueError):
        return None
    return [x1 + dx, y1 + dy, x2 + dx, y2 + dy] if x2 > x1 and y2 > y1 else None


def source_cell(info, row, col, kind='cell'):
    cell = info['cells'].get((row, col), {})
    result = {'source_column': info['names'].get(col, f'COL_{col}'), 'grid_column': col}
    if kind == 'panel_header':
        result.update(source='panel_header', source_header_row=row, source_header_grid_column=col,
                      source_text=value_text(cell.get('text')))
    else:
        result['source'] = 'grid_cell'
    return result


def source_coordinates(route, row):
    if not isinstance(route, dict):
        return None
    col = route.get('grid_column')
    if route.get('source') == 'panel_header':
        col = route.get('source_header_grid_column', col)
        row = route.get('source_header_row', route.get('source_row', row))
    else:
        row = route.get('source_row', row)
    if isinstance(row, int) and isinstance(col, int):
        return row, col
    return None


def owned_w8_review(info, family, headers, field, row, route):
    if not isinstance(route, dict) or route.get('source') != 'grid_cell':
        return None
    coords = source_coordinates(route, row)
    if not coords or coords[0] != row or _target_column(info['names'].get(coords[1], ''), headers, family) != field:
        return None
    cell = info['cells'].get(coords, {})
    review = cell.get('w8_review') or {}
    raw = review.get('raw')
    if (not isinstance(raw, str) or not raw.strip() or raw.strip() in STANDALONE_DASHES or
            value_text(cell.get('text')) != raw):
        return None
    return review


def density_review_only(info, row, decision):
    entries = decision.get('evidence', {}).get('supported_entries', [])
    return bool(entries) and all(
        (cell := info['cells'].get((row, entry['source_grid_column']), {})).get('w8_review') and
        value_text(entry.get('accepted_value')) == cell['w8_review'].get('raw')
        for entry in entries)


def review_only_urchin_count(record, info, row):
    if value_text(record.get('COUNT')):
        return False
    route = as_json(record.get('_field_source_columns'), {}).get('SOURCE_ENTRY', {})
    coords = source_coordinates(route, row)
    if not isinstance(route, dict) or route.get('source') != 'panel_entry' or not coords or coords[0] != row:
        return False
    review = info['cells'].get(coords, {}).get('w8_review') or {}
    return bool(review.get('raw') and value_text(record.get('SOURCE_ENTRY')) == review['raw'])


def apply_loss_fields(record, info):
    fields = frond_loss_columns(info['names'])
    raw_routes = as_json(record.get('_field_source_columns'), {})
    owned = set(as_json(record.get('_authoritative_fields'), []))
    for field, col in fields.items():
        if col is None:
            continue
        name = info['names'][col]
        record[field] = value_text(record.get(name))
        raw_routes[field] = source_cell(info, int(record['_row']), col)
        owned.add(field)
    record['_field_source_columns'] = encoded(raw_routes)
    record['_authoritative_fields'] = encoded(sorted(owned))


def panel_routes(record, info, family):
    routes = as_json(record.get('_field_source_columns'), {})
    owned = set(as_json(record.get('_authoritative_fields'), []))
    names = {name: col for col, name in info['names'].items()}
    row, header = int(record['_row']), int(info['grid'].get('header_row', 0))
    if family in {'QUAD', 'BENTHIC_QUADS'} and record.get('_panel_column') in names:
        col = names[record['_panel_column']]
        for field, pattern in (('QUAD', r'\bQ\s*\d+'), ('SIDE', r'\b(?:OFF|ON|IN)\b')):
            matches = [c for c in (col, col + 1) if re.search(
                pattern, value_text(info['cells'].get((header - 1, c), {}).get('text')), re.I)]
            if len(matches) == 1:
                routes[field] = source_cell(info, header - 1, matches[0], 'panel_header')
        owned.update(('SP_CODE', 'COUNT', 'SIZE'))
    if family in {'FISH', 'BENTHIC_FISH'}:
        columns = as_json(record.get('_source_columns'), [])
        if len(columns) == 2 and columns[0] in names and columns[1] in names:
            species, panel = map(names.get, columns)
            routes['SP_CODE'] = source_cell(info, row, species)
            for field in ('COUNT', 'SIZE'):
                routes[field] = source_cell(info, row, panel)
            heading = value_text(info['cells'].get((header, panel), {}).get('text'))
            context = _fish_panel_header_context(heading, '', True, annual=family == 'BENTHIC_FISH')
            if context['TRANSECT']:
                routes['TRANSECT'] = source_cell(info, header, panel, 'panel_header')
            if context['SITE']:
                routes['SITE'] = source_cell(info, header, panel, 'panel_header')
            owned.update(('SP_CODE', 'COUNT', 'SIZE', 'SITE', 'TRANSECT'))
    record['_field_source_columns'] = encoded(routes)
    record['_authoritative_fields'] = encoded(sorted(owned))


def interpreted_records(view, family, headers, corrected, dropped_tables=frozenset()):
    tables = table_views(view)
    _, codes, _ = master_codes()
    audit, kept = [], []
    for record in corrected.to_dict('records'):
        key = row_key(record)
        if key[:2] in dropped_tables:
            continue
        info = tables.get(key[:2])
        if not info:
            audit.append({'page': key[0], 'table': key[1], 'row': key[2], 'issue': 'missing_corrected_grid'})
            continue
        if family == 'FROND_LOSS':
            decision = _frond_loss_observation_decision(record, info['page_dir'], info['table_dir'])
            if not decision['include']:
                audit.append({'page': key[0], 'table': key[1], 'row': key[2], 'issue': decision['reason'],
                              'evidence': decision['evidence']})
                continue
        if family == 'FROND_DENSITY':
            decision = _frond_density_observation_decision(
                record, info['table_dir'], {'conf_pass_rate': 0, 'conf_review': 0})
            if decision['include'] and density_review_only(info, key[2], decision):
                audit.append({'page': key[0], 'table': key[1], 'row': key[2],
                              'issue': 'review_only_density_row', 'evidence': decision['evidence']})
                continue
            if not decision['include']:
                audit.append({'page': key[0], 'table': key[1], 'row': key[2], 'issue': decision['reason'],
                              'evidence': decision['evidence']})
                continue
        if family == 'DETRITUS':
            fields = {_target_column(name, headers, family) for name in info['names'].values()}
            values = [value_text(record.get(name)) for name in info['names'].values()]
            if (not fields.intersection({'SP_CODE', 'WET_WT'}) or
                    not any(value_text(record.get(field)) for field in ('QUAD', 'SP_CODE', 'WET_WT')) or
                    re.search(r'\bDETRITUS\s*T\s*#', ' '.join(values), re.I)):
                audit.append({'page': key[0], 'table': key[1], 'row': key[2],
                              'issue': 'non_observation_detritus_row'})
                continue
        kept.append(record)
    raw = pd.DataFrame(kept, columns=corrected.columns)
    if family == 'FROND_LOSS' and kept:
        source_keys = {row_key(record) for record in kept}
        duplicates = _frond_loss_duplicates(view, source_keys)
        for key, decision in duplicates.items():
            audit.append({'page': key[0], 'table': key[1], 'row': key[2], **decision})
        raw = raw[[row_key(record) not in duplicates for record in raw.to_dict('records')]]
    if raw.empty:
        return raw, tables, audit
    catalog_family = CATALOG_FAMILIES.get(family, family)
    interpreted, _, details = interpret(raw, view, family, [h for h in headers if h not in ('YEAR', 'MONTH')],
                                       {}, codes.get(catalog_family, set()),
                                       original_export_policy={'conf_pass_rate': 0, 'conf_review': 0})
    audit.extend(details)
    if any(item.get('issue', '').startswith('no_interpretable_observations') for item in details):
        if family in {'QUAD', 'FISH', 'BENTHIC_QUADS', 'BENTHIC_FISH', 'BCE_COMMUNITY',
                      'KELP', 'BENTHIC_KELP', 'BRUSH_INVERTEBRATES', 'FROND_DENSITY',
                      'SWATH', 'BENTHIC_SWATH', 'URCHIN', 'UPC', 'BENTHIC_UPC'}:
            return interpreted.iloc[:0], tables, audit
    records = []
    source_keys = {row_key(record) for record in raw.to_dict('records')} if family == 'FROND_DENSITY' else None
    for record in interpreted.to_dict('records'):
        source_key = row_key(record)
        if source_keys is not None and source_key not in source_keys:
            continue
        key = source_key[:2]
        if key in dropped_tables:
            continue
        info = tables.get(key)
        if not info:
            continue
        if family == 'URCHIN' and review_only_urchin_count(record, info, source_key[2]):
            audit.append({'page': source_key[0], 'table': source_key[1], 'row': source_key[2],
                          'issue': 'review_only_urchin_count', 'value': record.get('SOURCE_ENTRY')})
            continue
        if family == 'FROND_LOSS':
            apply_loss_fields(record, info)
        panel_routes(record, info, family)
        records.append(record)
    return pd.DataFrame(records), tables, audit


def canonical_record(record, raw_record, info, family, headers):
    values, provenance, _, owned_targets, _ = _format_interpreted_values(
        record, headers, family, row_key(record))
    explicit = as_json(record.get('_field_source_columns'), {})
    routes = {}
    for field, route in explicit.items():
        target = _target_column(field, headers, family)
        if target and isinstance(route, dict):
            routes[target] = dict(route)
    names = {name: col for col, name in info['names'].items()}
    for field in headers:
        if field in routes:
            continue
        source_name = provenance.get(field, {}).get('source_column')
        if source_name in names:
            routes[field] = source_cell(info, int(record['_row']), names[source_name])
            continue
        matches = [name for name in names if _target_column(name, headers, family) == field]
        if len(matches) == 1 and field not in {'COUNT', 'SIZE'}:
            name = matches[0]
            if value_text(raw_record.get(name)) == values[field] or not values[field]:
                routes[field] = source_cell(info, int(record['_row']), names[name])
    row = int(record['_row'])
    for field in headers:
        route = routes.get(field)
        review = owned_w8_review(info, family, headers, field, row, route)
        if not review or values[field] or value_text(raw_record.get(route.get('source_column'))) != review['raw']:
            continue
        coords = source_coordinates(route, row)
        if any(other != field and values.get(other) and source_coordinates(other_route, row) == coords
               for other, other_route in routes.items()):
            continue
        values[field] = review['raw']
    owned = {_target_column(field, headers, family) for field in as_json(record.get('_authoritative_fields'), [])}
    owned.discard(None)
    for field in headers:
        if norm_label(field) not in METADATA:
            continue
        route = routes.get(field, {})
        coords = source_coordinates(route, int(record['_row']))
        is_table_value = bool(coords and coords in info['cells'] and value_text(values[field]))
        if is_table_value:
            owned.add(field)
        else:
            values[field] = ''
            routes.pop(field, None)
            owned.discard(field)
    for field in ('YEAR', 'MONTH'):
        if field in values:
            values[field] = ''
            routes.pop(field, None)
    result = dict(record)
    result.update(values)
    result.update(_field_source_columns=encoded(routes), _authoritative_fields=encoded(sorted(owned)))
    result.pop('_source_header_context', None)
    return result


def repair_w8_numeric_glyphs(record, info, family, headers, audit):
    page, table, row = row_key(record)
    routes = as_json(record.get('_field_source_columns'), {})
    for field in headers:
        route = routes.get(field)
        review = owned_w8_review(info, family, headers, field, row, route)
        if not review or value_text(record.get(field)) != review['raw']:
            continue
        coords = source_coordinates(route, row)
        cell = info['cells'][coords]
        stage = cell.get('w8_stage') or {}
        if (stage.get('state') != 'direct' or not stage.get('present') or
                stage.get('source_row') is not None or stage.get('source_col') is not None or cell.get('filled_by')):
            continue
        if 'direct_ocr' not in info:
            path = info['table_dir'] / 'ocr.json'
            info['direct_ocr'] = load_json(path) if path.is_file() else {}
        probe = {'page': page, 'table': table, 'row': row, 'col': coords[1], 'field': info['names'][coords[1]],
                 'raw': review['raw'], 'bbox': cell.get('bbox'), 'read_evidence': cell.get('reading_evidence'),
                 'stages': {'improved': {'value': '', 'source_row': None}}}
        proposals = direct_numeric.propose([probe], {(page, table): {'ocr': info['direct_ocr']}}, {})
        proposal = next((p for p in proposals if p['reason'] == 'numeric_column_common_glyphs' and
                         p['risk'] == 'conservative'), None)
        if proposal:
            record[field] = proposal['value']
            audit.append({'W': 'W9', 'page': page, 'table': table, 'row': row, 'column': field,
                          'physical_col': coords[1], 'before': review['raw'], 'after': proposal['value'],
                          'rule': proposal['reason'], 'w8_review': review})


def expand_records(records, family, headers, tables=None):
    if family != 'DETRITUS' or 'QUAD' not in headers:
        return records, []
    contract = {'headers': headers, 'repeat_expansion': {'QUAD': {
        'separator_pattern': r'[,;/&]+', 'one_observation_per_value': True, 'range_step': 8,
    }}}
    expanded, audit = [], []
    for record in records:
        value = value_text(record.get('QUAD'))
        info = tables.get(row_key(record)[:2]) if tables else None
        route = as_json(record.get('_field_source_columns'), {}).get('QUAD')
        review = owned_w8_review(info, family, headers, 'QUAD', int(record['_row']), route) if info else None
        if review and value == review['raw']:
            expanded.append(record)
            audit.append({'page': record['_page'], 'table': record['_table'], 'row': record['_row'],
                          'field': 'QUAD', 'value': value, 'issue': 'w8_review_repeat_not_expanded'})
            continue
        interval = re.fullmatch(r'\s*(\d+)\s*[-–—~]\s*(\d+)\s*', value)
        pieces = [part.strip() for part in re.split(r'[,;/&]+', value) if part.strip()]
        if ((interval and (int(interval[2]) - int(interval[1])) // 8 + 1 > 256) or
                (not interval and len(pieces) > 1 and not all(part.isdigit() for part in pieces))):
            expanded.append(record)
            audit.append({'page': record['_page'], 'table': record['_table'], 'row': record['_row'],
                          'field': 'QUAD', 'value': value, 'issue': 'unresolved_repeat_expression'})
            continue
        children, details = _expand(record, contract)
        expanded.extend(children)
        audit.extend({'page': record['_page'], 'table': record['_table'], 'row': record['_row'], **item}
                     for item in details)
    return expanded, audit


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None


def add_anchors(record, info, family, headers, ordinal, group_count):
    page = int(str(record['_page']).split('_')[-1])
    table, row = str(record['_table']), int(record['_row'])
    routes = as_json(record.get('_field_source_columns'), {})
    anchors = {}
    for field in headers:
        route = routes.get(field, {})
        if not isinstance(route, dict):
            continue
        if route.get('source') == 'page_metadata':
            box = route.get('bbox')
            if isinstance(box, list) and len(box) == 4:
                anchors[field] = {'page': page, 'table': None, 'row': None, 'col': None,
                                  'bbox': box, 'kind': 'page_metadata'}
                if route.get('derived_from'):
                    anchors[field]['derived_from'] = route['derived_from']
            continue
        coords = source_coordinates(route, row)
        if not coords:
            continue
        cell = info['cells'].get(coords, {})
        box = page_box(cell, info['offset'])
        if box:
            anchors[field] = {'page': page, 'table': table, 'row': coords[0], 'col': coords[1],
                              'bbox': box, 'kind': 'panel_header' if coords[0] != row else 'cell'}
            if route.get('derived_from'):
                anchors[field]['derived_from'] = route['derived_from']
    body = [anchors[field]['bbox'] for field in body_fields(family, headers)
            if field in anchors and anchors[field]['kind'] == 'cell']
    if not body:
        body = [a['bbox'] for a in anchors.values() if a['kind'] == 'cell']
    bounds = union(body)
    expansion = None
    expanded = value_text(record.get('_expanded_from'))
    if expanded and '=' in expanded:
        field, literal = expanded.split('=', 1)
        expansion = {'field': field, 'literal': literal, 'value': value_text(record.get(field)),
                     'index': int(record.get('_expansion_ordinal') or 1)}
    elif group_count > 1:
        expansion = {'field': 'COUNT/SIZE', 'literal': value_text(record.get('SOURCE_ENTRY')),
                     'value': f"{value_text(record.get('COUNT'))}({value_text(record.get('SIZE'))})",
                     'index': ordinal + 1}
    record['_source_anchor'] = encoded(anchors)
    record['_source_record_anchor'] = encoded({'page': page, 'bbox': bounds, 'expansion': expansion}) if bounds else ''
    return record


def body_fields(family, headers):
    if family in BODY_FIELDS:
        return BODY_FIELDS[family]
    excluded = METADATA | {'YEAR', 'MONTH', 'COLLECTION_YEAR', 'COLLECTION_MONTH', 'ENTERED_BY', 'CHECKED_BY', 'NOTES'}
    return tuple(field for field in headers if norm_label(field) not in excluded)


def source_group(record, family, headers):
    routes = as_json(record.get('_field_source_columns'), {})
    coordinates = tuple(source_coordinates(routes.get(field), int(record['_row']))
                        for field in body_fields(family, headers))
    return (*row_key(record), coordinates)


def retain_w8_review_values(record, info, family, headers, source, prior, defaults, schema_audit):
    routes = as_json(record.get('_field_source_columns'), {})
    source_routes = as_json(source.get('_field_source_columns'), {})
    row = int(record['_row'])
    for field in headers:
        if field in defaults or value_text(record.get(field)):
            continue
        route = source_routes.get(field, {})
        review = owned_w8_review(info, family, headers, field, row, route)
        if not review or value_text(source.get(field)) != review['raw'] or prior[field] not in ('', review['raw']):
            continue
        current_route = routes.get(field)
        if current_route and (not isinstance(current_route, dict) or current_route.get('source') != 'grid_cell' or
                              source_coordinates(current_route, row) != source_coordinates(route, row)):
            continue
        raw = review['raw']
        record[field] = raw
        routes[field] = dict(route)
        if schema_audit is not None:
            schema_audit.append({'W': 'W11', 'page': record['_page'], 'table': record['_table'],
                                 'row': row, 'column': field, 'before': '', 'after': raw,
                                 'rule': 'retain_w8_review', 'w8_review': review})
    record['_field_source_columns'] = encoded(routes)


def finish_records(records, tables, family, headers, schema_audit=None, review_sources=None):
    counts = Counter(source_group(record, family, headers) for record in records)
    ordinals = defaultdict(int)
    result = []
    defaults = load_config()['postprocess']['defaults']
    contract = make_contract({'survey_type': family}, headers=headers)
    for position, record in enumerate(records):
        review_source = review_sources[position] if review_sources is not None else dict(record)
        record = dict(record)
        if row_key(review_source) != row_key(record):
            raise ValueError('W11 review source identity changed')
        routes = as_json(record.get('_field_source_columns'), {})
        for field, value in _derived_date_values(record, contract).items():
            if value_text(record.get(field)):
                continue
            record[field] = str(value)
            source = 'DATE_COLLECTED' if field in ('COLLECTION_YEAR', 'COLLECTION_MONTH') else 'DATE'
            if source in routes:
                routes[field] = {**routes[source], 'derived_from': source}
        record['_field_source_columns'] = encoded(routes)
        prior = {field: value_text(record.get(field)) for field in headers}
        provenance = {}
        issues = _apply_source_schema_values(record, provenance, contract, family)
        issues.extend(_reject_invalid_cryptic_values(record, provenance, contract, family))
        if schema_audit is not None:
            for field in headers:
                if prior[field] != value_text(record.get(field)):
                    schema_audit.append({'W': 'W11', 'page': record['_page'], 'table': record['_table'],
                                         'row': record['_row'], 'column': field, 'before': prior[field],
                                         'after': value_text(record.get(field)), 'rule': provenance.get(field, {})})
            for issue in issues:
                schema_audit.append({'W': 'W11', 'page': record['_page'], 'table': record['_table'],
                                     'row': record['_row'], 'rule': issue})
        for field in headers:
            value = value_text(record.get(field))
            record[field] = defaults.get(field, '') if field in defaults else (
                '' if value in STANDALONE_DASHES else value)
        key = row_key(record)
        retain_w8_review_values(record, tables[key[:2]], family, headers, review_source, prior, defaults, schema_audit)
        group = source_group(record, family, headers)
        result.append(add_anchors(record, tables[key[:2]], family, headers, ordinals[group], counts[group]))
        ordinals[group] += 1
    frame = pd.DataFrame(result)
    if frame.empty:
        return pd.DataFrame(columns=[*headers, '_page', '_table', '_row', '_source_anchor', '_source_record_anchor'])
    return frame[[*headers, *[column for column in frame if column not in headers]]]


def build_records(run: Path, family: str, headers: list[str]) -> dict:
    from .latest_w10 import VERSION as W10_VERSION, apply_w10

    run = Path(run)
    family = norm_label(family).removeprefix('SBS_')
    if family not in KNOWN_SURVEY_FAMILIES:
        raise ValueError(f'Unsupported survey family {family}')
    if not headers or len(headers) != len(set(headers)):
        raise ValueError('A nonempty, unique survey header is required')
    w7, corrected = apply_w8(run, family, headers)
    identity = records_identity(run, family, headers, W10_VERSION)
    receipt_path = run / 'latest_records_receipt.json'
    if receipt_path.is_file():
        receipt = load_json(receipt_path)
        w10_outputs = receipt.get('w10_outputs', {})
        if (receipt.get('identity') != identity or any(not (run / name).is_file() or file_digest(run / name) != sha
                for name, sha in receipt.get('outputs', {}).items()) or set(receipt.get('outputs', {})) != set(OUTPUT_FILES)):
            raise ValueError('Record inputs or outputs changed. Start a new review job.')
        if (set(w10_outputs) != {'w10_latest/complete.json', 'w10_latest/field_decisions.jsonl',
                                'w10_latest/merge_decisions.json'} or
                any(not (run / name).is_file() or file_digest(run / name) != sha for name, sha in w10_outputs.items())):
            raise ValueError('W10 record evidence changed. Start a new review job.')
        return receipt
    cfg = load_config()
    grid = s10_records.build(run, cfg, '2_grid_v2')
    write_frame(grid, run / 'records_2_grid_v2.csv')
    write_frame(w7, run / 'records_3_arrows.csv')
    write_frame(corrected, run / 'records_4_corrected.csv')
    view = run / 'latest_w8'
    dropped_tables, overlap_audit = select_overlaps(view)
    interpreted, tables, audit = interpreted_records(view, family, headers, corrected, dropped_tables)
    raw_by_key = {row_key(record): record for record in corrected.to_dict('records')}
    canonical, numeric_audit = [], []
    for record in interpreted.to_dict('records'):
        key = row_key(record)
        info = tables[key[:2]]
        item = canonical_record(record, raw_by_key.get(key, {}), info, family, headers)
        repair_w8_numeric_glyphs(item, info, family, headers, numeric_audit)
        canonical.append(item)
    expanded, expansion_audit = expand_records(canonical, family, headers, tables)
    w9 = pd.DataFrame(expanded) if expanded else pd.DataFrame(columns=[*headers, '_page', '_table', '_row'])
    write_frame(w9, run / 'records_5_expanded.csv')
    w10 = apply_w10(run, family, w9)
    if len(w10) != len(w9) or not w10.index.equals(w9.index):
        raise ValueError('W10 changed the observation rows or their order')
    for key in ('_page', '_table', '_row'):
        if not w10[key].equals(w9[key]):
            raise ValueError(f'W10 changed the source identity {key}')
    write_frame(w10, run / 'records_6_aux.csv')
    schema_audit = []
    final = finish_records(w10.to_dict('records'), tables, family, headers, schema_audit, w9.to_dict('records'))
    write_frame(final, run / 'records_7_final.csv')
    save_json(audit, run / 'record_interpretation.json')
    save_json(expansion_audit, run / 'record_expansion.json')
    save_json(overlap_audit, run / 'record_table_overlaps.json')
    save_json({'mapping': {}, 'source_column_mappings': {}, 'header': headers}, run / 'column_map.json')
    trace = load_json(view / 'trace.json')
    changes = []
    for stage in trace:
        for item in stage.get('changes', []):
            if not isinstance(item, dict):
                continue
            changes.append({'W': 'W8', 'page': item.get('page', stage.get('page')),
                            'table': item.get('table'), 'row': item.get('row'),
                            'column': item.get('field', item.get('column')), 'before': item.get('before', ''),
                            'after': item.get('after', item.get('value', '')),
                            'rule': item.get('rule', item.get('reason', stage.get('stage', '')))} )
    save_json([*changes, *numeric_audit, *schema_audit], run / 'established_rule_audit.json')
    w10_outputs = ('w10_latest/complete.json', 'w10_latest/field_decisions.jsonl', 'w10_latest/merge_decisions.json')
    receipt = {'status': 'complete', 'version': VERSION, 'W8': W8_VERSION, 'W10': W10_VERSION,
               'family': family, 'schema_header': headers, 'rows_w7': len(w7), 'rows_w8': len(corrected),
               'rows_w9': len(w9), 'rows_w10': len(w10), 'rows_final': len(final),
               'interpretation_events': len(audit), 'expansion_events': len(expansion_audit),
               'overlap_tables_dropped': len(dropped_tables),
               'source_links': sum(len(as_json(value, {})) for value in final['_source_anchor']),
               'identity': identity, 'outputs': {name: file_digest(run / name) for name in OUTPUT_FILES},
               'w10_outputs': {name: file_digest(run / name) for name in w10_outputs}}
    save_json(receipt, receipt_path)
    return receipt
