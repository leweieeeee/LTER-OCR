import csv

import hashlib

import json

import re

from collections import defaultdict

from pathlib import Path

import cv2

import pandas as pd

from .common import load_json, norm_label

from .confidence_policy import decide as decide_source_cell

from .survey_kelp import HOLDFAST_DIAMETER_HEADERS, _overlap_fraction

from .survey_records import ANNUAL_QUAD_SIDE_MAP, CRYPTIC_SURVEYS, cryptic_field_alias, frond_loss_columns, grid_names, semantic_name

FORBIDDEN_CONTRACT_KEYS = {'records', 'rows', 'answers', 'ground_truth', 'reference_values', 'literal_labels'}


FIELD_ALIASES = {
    'DATE': {'DATE', 'SURVEY_DATE'},
    'DATE_COLLECTED': {'DATE_COLLECTED', 'COLLECTED_DATE'},
    'DATE_SORTED': {'DATE_SORTED', 'SORTED_DATE'},
    'SITE': {'SITE', 'SITE_CODE'},
    'VIS': {'VIS', 'VISIBILITY', 'VISIBILITY_M'},
    'TRANSECT': {'TRANSECT', 'TRANSECT_NUMBER', 'TR'},
    'SECTION': {'SECTION'},
    'SIDE': {'SIDE', 'DIRECTION'},
    'QUAD': {'QUAD', 'QUADRAT'},
    'PLOT': {'PLOT'},
    'SP_CODE': {'SP_CODE', 'SPECIES_CODE', 'SPECIES', 'CODE'},
    'COUNT': {'COUNT', 'N'},
    'SIZE': {'SIZE', 'LENGTH'},
    'WET_WT': {'WET_WT', 'WET_WEIGHT'},
    'PLANT': {'PLANT', 'PLANT_TAG', 'TAG'},
    'OLD_TAG': {'OLD_TAG', 'OLD'},
    'NEW_TAG': {'NEW_TAG', 'NEW'},
    'F_1M': {'F_1M', 'FRONDS_1M', 'FROND_1M'},
    'F_SFC': {'F_SFC', 'FRONDS_SFC', 'FROND_SFC'},
    'SFC_LENGTH': {'SFC_LENGTH', 'SFC_LONG'},
    'MEAN_FROND': {'MEAN_FROND', 'MEAN_F'},
    'DISTANCE': {'DISTANCE', 'DIST', 'DISTANCE_M'},
    'SUBSTRTE': {'SUBSTRTE', 'SUBSTRATE'},
    'SAND_DEPTH': {'SAND_DEPTH'},
    'POSITION': {'POSITION'},
    'OBS_CODE': {'OBS_CODE', 'OBSERVER_CODE', 'INVESTIGATOR'},
    'NOTES': {'NOTES', 'NOTE'},
}


def _check_contract(value):
    if not isinstance(value, dict):
        raise TypeError('Survey contract must be an object')
    def keys(node):
        if isinstance(node, dict):
            return set(node).union(*(keys(v) for v in node.values()))
        if isinstance(node, list):
            return set().union(*(keys(v) for v in node)) if node else set()
        return set()
    if FORBIDDEN_CONTRACT_KEYS.intersection(keys(value)):
        raise ValueError('Survey contract must contain schema only, not answer rows')
    headers = value.get('headers')
    if not isinstance(headers, list) or not headers or not all(isinstance(h, str) for h in headers):
        raise ValueError('Survey contract must contain ordered string headers')
    if len({norm_label(h) for h in headers}) != len(headers):
        raise ValueError('Survey contract has duplicate normalized headers')
    return value


def read_header(path):
    path = Path(path)
    with path.open('rb') as handle:
        prefix = handle.read(4)
    encoding = 'utf-16' if prefix.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    try:
        with path.open('r', encoding=encoding, newline='') as handle:
            return next(csv.reader(handle))
    except UnicodeDecodeError:
        with path.open('r', encoding='cp1252', newline='') as handle:
            return next(csv.reader(handle))


def make_contract(source, csv_path=None, headers=None):
    if headers is None:
        if csv_path is None:
            raise ValueError('A matched CSV header or explicit survey schema is required')
        headers = read_header(csv_path)
    survey = source['survey_type'].upper().removeprefix('SBS_')
    repeat_fields = {}
    normalized_headers = {norm_label(h) for h in headers}
    required_by_survey = {
        'DETRITUS': ['DATE', 'SITE', 'TRANSECT', 'QUAD', 'SP_CODE'],
        'BENTHIC_DETRITUS': ['DATE', 'SITE', 'TRANSECT', 'QUAD', 'SP_CODE'],
        'BRUSH_INVERTEBRATES': ['DATE_COLLECTED', 'SITE', 'BRUSH_NUMBER', 'TREATMENT', 'SAMPLING_ROUND',
                                'COMPOSITE_NUMBER', 'SAMPLING_PROPORTION', 'COMMON_NAME', 'COUNT'],
        'BCE_COMMUNITY': ['DATE', 'SITE', 'PLOT', 'TRANSECT', 'SP_CODE'],
        'FISH': ['DATE', 'SITE', 'TRANSECT', 'SP_CODE'],
        'BENTHIC_FISH': ['DATE', 'SITE', 'TRANSECT', 'SP_CODE'],
        'CRYPTIC_FISH': ['DATE', 'SITE', 'TRANSECT', 'SECTION', 'SIDE', 'SP_CODE'],
        'BENTHIC_CRYPTIC_FISH': ['DATE', 'SITE', 'TRANSECT', 'SECTION', 'SIDE', 'SP_CODE'],
        'KELP': ['DATE', 'SITE', 'TRANSECT', 'SECTION', 'SIDE', 'FRONDS'],
        'BENTHIC_KELP': ['DATE', 'SITE', 'TRANSECT', 'SECTION', 'SIDE', 'FRONDS'],
        'FROND_LOSS': ['DATE', 'SITE', 'PLANT', 'F_1M'],
        'FROND_DENSITY': ['DATE', 'SITE', 'TRANSECT', 'DIST', 'C_P_T'],
        'QUAD': ['DATE', 'SITE', 'TRANSECT', 'SIDE', 'QUAD', 'SP_CODE'],
        'BENTHIC_QUADS': ['DATE', 'SITE', 'TRANSECT', 'SIDE', 'QUAD', 'SP_CODE'],
        'SWATH': ['DATE', 'SITE', 'TRANSECT', 'SIDE', 'SP_CODE'],
        'BENTHIC_SWATH': ['DATE', 'SITE', 'TRANSECT', 'SIDE', 'SP_CODE'],
        'UPC': ['DATE', 'SITE', 'TRANSECT', 'DISTANCE', 'SIDE', 'SP_CODE'],
        'BENTHIC_UPC': ['DATE', 'SITE', 'TRANSECT', 'DISTANCE', 'SIDE', 'SP_CODE'],
        'URCHIN': ['DATE', 'SITE', 'TRANSECT', 'SP_CODE'],
    }
    optional_by_survey = {
        'DETRITUS': ['YEAR', 'MONTH', 'WET_WT', 'NOTES'],
        'BENTHIC_DETRITUS': ['YEAR', 'MONTH', 'WET_WT', 'NOTES'],
        'BRUSH_INVERTEBRATES': ['COLLECTION_YEAR', 'COLLECTION_MONTH', 'DATE_SORTED', 'SORTED_BY', 'NOTES'],
        'BCE_COMMUNITY': ['YEAR', 'MONTH', 'VIS', 'PLOT', 'TRANSECT', 'SIZE', 'COUNT', 'NOTES'],
        'FISH': ['YEAR', 'MONTH', 'VIS', 'COUNT', 'SIZE', 'NOTES'],
        'BENTHIC_FISH': ['YEAR', 'MONTH', 'VIS', 'COUNT', 'SIZE', 'NOTES'],
        'CRYPTIC_FISH': ['YEAR', 'MONTH', 'COUNT', 'SIZE', 'NOTES'],
        'BENTHIC_CRYPTIC_FISH': ['YEAR', 'MONTH', 'COUNT', 'SIZE', 'NOTES'],
        'KELP': ['YEAR', 'MONTH', 'NOTES'],
        'BENTHIC_KELP': ['YEAR', 'MONTH', 'HLD_DIAM', 'MULT_PLANT', 'NOTES'],
        'FROND_LOSS': ['YEAR', 'MONTH', 'NEW', 'NOTES'],
        'FROND_DENSITY': ['YEAR', 'MONTH', 'F_1M', 'F_SFC', 'SFC_LONG', 'MEAN_FROND', 'DEPTH', 'AREA', 'NOTES'],
        'QUAD': ['YEAR', 'MONTH', 'COUNT', 'SIZE', 'NOTES'],
        'BENTHIC_QUADS': ['YEAR', 'MONTH', 'COUNT', 'SIZE', 'NOTES'],
        'SWATH': ['YEAR', 'MONTH', 'COUNT', 'SIZE', 'NOTES'],
        'BENTHIC_SWATH': ['YEAR', 'MONTH', 'COUNT', 'SIZE', 'NOTES'],
        'UPC': ['YEAR', 'MONTH', 'POSITION', 'SUBSTRTE', 'SAND_DEPTH', 'NOTES'],
        'BENTHIC_UPC': ['YEAR', 'MONTH', 'POSITION', 'SUBSTRTE', 'SAND_DEPTH', 'NOTES'],
        'URCHIN': ['YEAR', 'MONTH', 'COUNT', 'SIZE', 'NOTES'],
    }
    required_fields = [f for f in required_by_survey.get(survey, []) if norm_label(f) in normalized_headers]
    optional_fields = [f for f in optional_by_survey.get(survey, []) if norm_label(f) in normalized_headers]
    not_applicable_fields = []
    if survey in {'DETRITUS', 'BENTHIC_DETRITUS'} and 'QUAD' in normalized_headers:
        repeat_fields['QUAD'] = {'separator_pattern': r'[,;/&]+', 'one_observation_per_value': True,
                                 'ranges': 'retain_literal_and_report_unresolved'}
    if survey == 'BCE_COMMUNITY':
        section_mapping = 'one observation per parsed species and directional COUNT(SIZE) entry; printed N/E/S/W panel direction maps to TRANSECT and PLOT comes from its table column'
    elif survey == 'BRUSH_INVERTEBRATES':
        section_mapping = 'one observation per supported species count or tally row, with metadata scoped to its own page'
    elif survey in {'QUAD', 'BENTHIC_QUADS'}:
        section_mapping = 'one observation per supported species and labeled QUAD panel; COUNT/SIZE pairs are read from adjacent panel columns'
    elif survey in {'FISH', 'BENTHIC_FISH'}:
        section_mapping = 'one observation per parsed COUNT(SIZE) entry paired with the species row and its printed section header'
    elif survey in {'UPC', 'BENTHIC_UPC'}:
        section_mapping = 'one observation per explicitly parsed species token, using the printed panel or side, distance index, and substrate fields'
    elif survey == 'BENTHIC_KELP':
        section_mapping = 'one observation per supported frond panel row, with exact X and M notes recorded as MULT_PLANT'
    elif survey == 'KELP':
        section_mapping = 'one observation per supported physical frond panel row, with context scoped to the current panel'
    elif survey in {'SWATH', 'BENTHIC_SWATH'}:
        section_mapping = 'one observation per species and supported COUNT/SIZE panel, using the direction and section printed above that panel'
    elif survey == 'URCHIN':
        section_mapping = 'one observation per supported transect panel size/count entry within a printed species block'
    elif survey == 'FROND_LOSS':
        section_mapping = 'one observation per physical plant row; TRANSECT may come only from a unique printed TRANSECT section label'
    elif survey in CRYPTIC_SURVEYS:
        section_mapping = 'one observation per supported physical row; exact SECTION endpoint spellings and SIDE I/O use the declared schema while retaining literal source readings'
    elif repeat_fields:
        section_mapping = 'one observation per explicitly listed QUAD value; numeric ranges stay literal unless a separate protocol rule is supported'
    else:
        section_mapping = 'one observation per supported physical table row, preserving page/table/row order'
    derived_fields = []
    if 'DATE' in normalized_headers:
        derived_fields.extend(field for field in ('YEAR', 'MONTH') if norm_label(field) in normalized_headers)
    elif 'DATE_COLLECTED' in normalized_headers:
        derived_fields.extend(field for field in ('COLLECTION_YEAR', 'COLLECTION_MONTH') if norm_label(field) in normalized_headers)
    source_value_mappings = {}
    if survey in CRYPTIC_SURVEYS:
        section_literals = {'0-20': '0-20', '0.20': '0-20', '20-0': '0-20', '20-40': '21-40', '20.40': '21-40',
                            '21-40': '21-40', '40-20': '21-40'}
        if survey == 'BENTHIC_CRYPTIC_FISH':
            section_literals.update({'20': '0-20', '40': '21-40'})
        source_value_mappings = {
            'SECTION': {'printed_literals': section_literals, 'known_source_literals': list(section_literals),
                        'reason': 'explicit printed endpoint spellings map to the established non-overlapping schema bins'},
            'SIDE': {'printed_literals': {'I': 'IN', 'O': 'OFF', '1': 'IN', '0': 'OFF'},
                     'known_source_literals': ['I', 'O', '1', '0', 'IN', 'OFF'],
                     'reason': 'printed side marks expand to the CSV direction labels'},
            'SP_CODE': {'printed_literals': {'No Fish': 'NF'},
                        'reason': 'case and whitespace variants of the explicit No Fish label map to the survey NF schema code'},
        }
    elif survey == 'BENTHIC_QUADS':
        source_value_mappings = {
            'SIDE': {'printed_literals': ANNUAL_QUAD_SIDE_MAP.copy(), 'known_source_literals': list(ANNUAL_QUAD_SIDE_MAP),
                     'reason': 'annual Quad panel directions map to the ON and OFF schema labels'},
        }
    return _check_contract({
        'version': 'row-contract-v1',
        'survey_type': source['survey_type'],
        'headers': headers,
        'header_aliases': {k: sorted(v) for k, v in FIELD_ALIASES.items()},
        'section_mappings': {'scope': 'page, table, printed section and physical row; no reference-record values',
                             'observation_rule': section_mapping},
        'source_value_mappings': source_value_mappings,
        'repeat_expansion': repeat_fields,
        'required_fields': required_fields,
        'optional_fields': optional_fields,
        'not_applicable_fields': not_applicable_fields,
        'derived_fields': derived_fields,
        'metadata_scope': {'page_fields': ['DATE', 'SITE', 'OBS_CODE', 'VIS'],
                           'section_fields': ['TRANSECT', 'SIDE', 'QUAD', 'PLOT'],
                           'ambiguous_values': 'leave blank and report candidate evidence'},
        'auxiliary_fields': [h for h in headers if norm_label(h) in {'DATE', 'DATE_COLLECTED', 'DATE_SORTED', 'SITE', 'OBS_CODE', 'NOTES', 'ENTERED_BY', 'CHECKED_BY'}],
        'schema_source': 'original CSV header only' if csv_path else 'explicit survey schema',
        'schema_header_sha256': hashlib.sha256(json.dumps(headers, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest(),
    })


def _text(value):
    if value is None:
        return ''
    try:
        if pd.isna(value):
            return ''
    except (TypeError, ValueError):
        pass
    return str(value)


def _json_object(value):
    text = _text(value).strip()
    return json.loads(text) if text else {}


def _target_column(name, headers, survey=None):
    survey = str(survey or '').upper().removeprefix('SBS_')
    if survey in CRYPTIC_SURVEYS:
        cryptic_alias = cryptic_field_alias(name, survey)
        if cryptic_alias:
            target = semantic_name(cryptic_alias, headers)
            if target:
                return target
    if survey == 'BENTHIC_KELP' and re.sub(r'_\d+$', '', norm_label(name)) in HOLDFAST_DIAMETER_HEADERS:
        target = semantic_name('HLD_DIAM', headers)
        if target:
            return target
    direct = semantic_name(name, headers)
    if direct:
        return direct
    token = norm_label(name)
    normalized = {norm_label(h): h for h in headers}
    if survey == 'FROND_LOSS' and token == 'PLANT' and 'PLANT_TAG' in normalized:
        return normalized['PLANT_TAG']
    if token == 'DATE' and 'DATE' not in normalized and 'DATE_COLLECTED' in normalized:
        return normalized['DATE_COLLECTED']
    if token in normalized:
        return normalized[token]
    for field, aliases in FIELD_ALIASES.items():
        normalized_aliases = {norm_label(v) for v in aliases} | {norm_label(field)}
        if token in normalized_aliases and norm_label(field) in normalized:
            return normalized[norm_label(field)]
    return None


def _format_interpreted_values(record, headers, survey, source_key):
    row = dict.fromkeys(headers, '')
    field_provenance = {}
    extras = {}
    owned_fields = _json_object(record.get('_authoritative_fields', ''))
    field_sources = _json_object(record.get('_field_source_columns', ''))
    owned_targets = {}
    location = {'page': source_key[0], 'table': source_key[1], 'physical_row': source_key[2]}
    for field in owned_fields:
        target = _target_column(field, headers, survey)
        if target:
            owned_targets[target] = field
            row[target] = _text(record.get(field, record.get(target, '')))
            field_provenance[target] = {'method': 'survey_interpretation', **location,
                                        **field_sources.get(field, {})}
    for column, value in record.items():
        if column.startswith('_') or not _text(value):
            continue
        target = _target_column(column, headers, survey)
        if target in owned_targets:
            if column not in {target, owned_targets[target]}:
                extras[column] = _text(value)
        elif target:
            if not row[target]:
                row[target] = _text(value)
                field_provenance[target] = {'method': 'table_header_or_survey_interpretation',
                                            'source_column': column, **location}
        else:
            extras[column] = _text(value)
    return row, field_provenance, extras, owned_targets, field_sources


def _source_schema_value(field, value, mappings):
    mapping = mappings.get(field)
    if not mapping:
        return str(value), None
    literal = str(value or '').strip()
    if not literal:
        return literal, None
    printed = mapping.get('printed_literals', {})
    if field == 'SP_CODE':
        normalized_literal = re.sub(r'\s+', '', literal).casefold()
        matched = next((target for source, target in printed.items()
                        if re.sub(r'\s+', '', str(source).strip()).casefold() == normalized_literal), None)
    elif field == 'SIDE':
        normalized_literal = literal.upper()
        matched = next((target for source, target in printed.items()
                        if str(source).strip().upper() == normalized_literal), None)
    else:
        matched = printed.get(literal)
        if matched is None and literal == mapping.get('printed_literal'):
            matched = mapping.get('schema_value')
    if matched is not None:
        return str(matched), {'status': 'mapped', 'source_literal_value': literal,
                              'schema_value': str(matched), 'reason': mapping.get('reason', '')}
    known = mapping.get('known_source_literals', [])
    known_match = (literal.upper() in {str(item).upper() for item in known}
                   if field == 'SIDE' else literal in known)
    if known_match or field == 'SP_CODE':
        return literal, None
    return literal, {'status': 'unresolved_unknown_source_literal', 'source_literal_value': literal,
                     'reason': 'source literal is outside the declared survey-schema mapping set'}


def _apply_source_schema_values(row, field_provenance, contract, survey):
    if survey not in CRYPTIC_SURVEYS | {'BENTHIC_QUADS'}:
        return []
    issues = []
    mappings = contract.get('source_value_mappings', {})
    for field, mapping in mappings.items():
        target = _target_column(field, contract['headers'], contract['survey_type'])
        if not target or not str(row.get(target, '')).strip():
            continue
        prior_provenance = field_provenance.get(target, {})
        source_literal = str(prior_provenance.get('source_literal_value', row[target]))
        mapped_value, mapping_audit = _source_schema_value(field, source_literal, mappings)
        if not mapping_audit:
            continue
        if mapping_audit['status'] == 'mapped':
            row[target] = mapped_value
            field_provenance[target] = {'method': 'semantic_source_literal_to_schema_value',
                                        'conversion_kind': 'survey_schema_formatting',
                                        'source_literal_value': source_literal,
                                        'formatted_schema_value': mapped_value,
                                        'mapping_reason': mapping.get('reason', ''),
                                        'recognition_correction': False,
                                        'source_provenance': prior_provenance}
        else:
            issue = {'field': target, 'source_field': field,
                     'source_literal_value': source_literal,
                     'issue': mapping_audit['status'],
                     'reason': mapping_audit['reason']}
            issues.append(issue)
            field_provenance[target] = {**prior_provenance,
                'semantic_mapping_status': 'unresolved_unknown_source_literal',
                'semantic_mapping_issue': issue}
    return issues


CRYPTIC_CANONICAL_VALUES = {
    'TRANSECT': (r'[0-9]*[1-9][0-9]*', 'positive integer written with decimal digits'),
    'SIZE': (r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)', 'nonnegative decimal'),
    'COUNT': (r'[0-9]+', 'nonnegative integer written with decimal digits'),
    'SECTION': (r'(?:0-20|21-40)', '0-20 or 21-40'),
    'SIDE': (r'(?:IN|OFF)', 'IN or OFF'),
}


def _reject_invalid_cryptic_values(row, field_provenance, contract, survey):
    if survey not in CRYPTIC_SURVEYS:
        return []
    issues = []
    for field, (pattern, expected) in CRYPTIC_CANONICAL_VALUES.items():
        target = _target_column(field, contract['headers'], survey)
        value = str(row.get(target, '') or '').strip() if target else ''
        if not value or re.fullmatch(pattern, value):
            continue
        prior_provenance = field_provenance.get(target, {})
        source_literal = prior_provenance.get('source_literal_value', row[target])
        issue = {'field': target, 'source_field': field, 'source_literal_value': source_literal,
                 'rejected_canonical_value': value, 'issue': 'invalid_cryptic_canonical_value',
                 'reason': f'{field} requires {expected}'}
        field_provenance[target] = {**prior_provenance, 'source_literal_value': source_literal,
                                    'canonical_validation_status': 'rejected',
                                    'canonical_validation_issue': issue}
        row[target] = ''
        issues.append(issue)
    return issues


def _expand(row, contract):
    headers = contract['headers']
    rules = contract.get('repeat_expansion', {})
    candidates = []
    for field, rule in rules.items():
        target = _target_column(field, headers)
        value = str(row.get(target, '')).strip() if target else ''
        if not value:
            continue
        range_match = re.fullmatch(r'\s*(\d+)\s*[-–—~]\s*(\d+)\s*', value)
        if range_match:
            if not rule.get('range_step'):
                candidates.append((target, value, []))
                continue
            start, end = map(int, range_match.groups())
            step = int(rule['range_step'])
            pieces = [str(n) for n in range(start, end + 1, step)] if end >= start and (end - start) % step == 0 else []
            if not pieces:
                candidates.append((target, value, []))
                continue
        else:
            pieces = [v.strip() for v in re.split(rule['separator_pattern'], value) if v.strip()]
        if len(pieces) > 1 and rule.get('one_observation_per_value'):
            candidates.append((target, value, pieces))
    if len(candidates) != 1:
        return [row], [{'issue': 'multiple_repeat_fields_need_review', 'fields': [c[0] for c in candidates]}] if candidates else []
    target, original, pieces = candidates[0]
    if not pieces:
        return [row], [{'issue': 'unresolved_repeat_range', 'field': target, 'value': original}]
    out = []
    for ordinal, piece in enumerate(pieces, 1):
        child = dict(row)
        child[target] = piece
        child['_expanded_from'] = f'{target}={original}'
        child['_expansion_ordinal'] = ordinal
        out.append(child)
    return out, []


def _date_parts(raw):
    from .recognition_policies import strict_date
    value = strict_date(str(raw or ''))
    return {'YEAR': str(value.year), 'MONTH': str(value.month)} if value else {}


def _derived_date_values(row, contract):
    headers = contract['headers']
    date_field = _target_column('DATE', headers)
    if not date_field or not row.get(date_field):
        return {}
    parts = _date_parts(row[date_field])
    fields = (('COLLECTION_YEAR', 'COLLECTION_MONTH') if norm_label(date_field) == 'DATE_COLLECTED'
              else ('YEAR', 'MONTH'))
    return {_target_column(field, headers): parts[base] for field, base in zip(fields, ('YEAR', 'MONTH'))
            if _target_column(field, headers) and _target_column(field, headers) in contract.get('derived_fields', [])
            and base in parts}


def _frond_loss_observation_decision(record, page_dir, table_dir, original_export_policy=None):
    raw = _json_object(record.get('_raw', ''))
    values = {str(key): _text(value).strip() for key, value in record.items() if not str(key).startswith('_')}
    grid = load_json(table_dir / 'grid_arrows.json')
    names, cells = grid_names(grid) if 'n_cols' in grid and 'header_row' in grid and 'cells' in grid else ({}, {})
    loss_columns = frond_loss_columns(names)
    plant_name = names.get(loss_columns['PLANT']) if names else ('PLANT_TAG' if 'PLANT_TAG' in values else 'PLANT')
    plant = values.get(plant_name, '')
    body_names = [names.get(loss_columns[field]) for field in ('F_1M', 'NEW')] if names else ['F_1M', 'NEW']
    has_observation_entry = bool(plant or any(values.get(name, '') for name in body_names))
    flattened = ' '.join(values.values()).casefold()
    if 'highest tag' in flattened or (plant.casefold() == 'highest' and 'tag' in flattened):
        return {'include': False, 'reason': 'form_footer_not_observation',
                'evidence': {'source_values': values, 'rule': 'highest-tag footer text'}}

    def is_gone_mark(text):
        normalized = re.sub(r'[^A-Z0-9]', '', str(text or '').upper())
        if normalized in {'GONE', 'GONEX', '60NE'}:
            return True
        return (len(normalized) == 5 and normalized.startswith('60')
                and normalized[2] in {'A', 'N'} and normalized[3] in {'6', 'E'}
                and normalized[4] == 'X')

    raw_number_cell = str(raw.get('COL_0', '') or '').strip()
    gone_like = is_gone_mark(raw_number_cell)
    crossed_out_gone_evidence = None
    crop = load_json(table_dir / 'crop.json')
    row_number = int(record.get('_row', 0) or 0)
    offset = crop.get('offset', [0, 0])
    bounds = grid.get('row_bounds', [])
    col_bounds = grid.get('col_bounds', [])
    page_ocr = load_json(page_dir / 'page_ocr.json')
    row_bounds = bounds[row_number] if 0 <= row_number < len(bounds) else None
    if row_bounds and col_bounds:
        top = float(offset[1]) + float(row_bounds[0])
        bottom = float(offset[1]) + float(row_bounds[1])
        index_column = grid.get('index_column')
        index_right = (float(offset[0]) + float(index_column['x2'])
                       if isinstance(index_column, dict) and index_column.get('x2') is not None
                       else float(offset[0]) + float(col_bounds[0][1]))
        row_boxes = []
        aligned_boxes = []
        for box in page_ocr.get('boxes', []):
            bbox = box.get('bbox') or []
            if len(bbox) != 4 or float(box.get('conf') or 0) < 0.5:
                continue
            center = (float(bbox[1]) + float(bbox[3])) / 2
            if not top <= center <= bottom:
                continue
            aligned_boxes.append(box)
            box_center_x = (float(bbox[0]) + float(bbox[2])) / 2
            if box_center_x > index_right + 12:
                continue
            row_boxes.append(box)
            if is_gone_mark(box.get('text')) or (str(box.get('text') or '').strip().upper() == 'X'
                                                   and any(str(candidate.get('text') or '').strip().upper() == 'GONE'
                                                           and top <= (float(candidate['bbox'][1]) + float(candidate['bbox'][3])) / 2 <= bottom
                                                           for candidate in page_ocr.get('boxes', [])
                                                           if len(candidate.get('bbox') or []) == 4)):
                gone_like = True
                break
        if re.sub(r'[^A-Z0-9]', '', raw_number_cell.upper()) == 'X':
            gone_like = gone_like or any(str(box.get('text') or '').strip().upper() == 'GONE'
                                          and float(box.get('conf') or 0) >= 0.8
                                          and top <= (float(box['bbox'][1]) + float(box['bbox'][3])) / 2 <= bottom
                                          for box in page_ocr.get('boxes', [])
                                          if len(box.get('bbox') or []) == 4)
        footer_text = ' '.join(str(box.get('text') or '') for box in sorted(
            aligned_boxes, key=lambda item: (float(item['bbox'][1]), float(item['bbox'][0]))))
        footer = (re.search(r'\bhighest\s+tag\s*#\s*made\b', footer_text, re.I) or
                  re.search(r'\bhighest\s+t\s*tag\s*#\s*ma\s*de\b', footer_text, re.I) or
                  re.search(r'\b\d{1,3}\s*ghest\s+tag\s*#\s*made\b', footer_text, re.I))
        if footer:
            return {'include': False, 'reason': 'form_footer_not_observation',
                    'evidence': {'source_page_ocr_text': footer_text,
                                 'source_page_ocr_boxes': aligned_boxes,
                                 'physical_row': row_number,
                                 'rule': 'source-page Highest tag # made footer aligned to this grid row'}}
        plant_column = loss_columns['PLANT']
        field_columns = {field: loss_columns[field] for field in ('F_1M', 'NEW')}
        if plant_column is not None and loss_columns.get('NEW') is not None:
            table_left = float(offset[0]) + float(col_bounds[0][0])
            margin_left = max(0.0, table_left - 180.0)
            margin_boxes = []
            for box in aligned_boxes:
                bbox = box.get('bbox') or []
                if len(bbox) != 4 or float(box.get('conf') or 0) < 0.65:
                    continue
                center_x = (float(bbox[0]) + float(bbox[2])) / 2
                if margin_left <= center_x < table_left - 8.0:
                    margin_boxes.append(box)
            gone_note_variants = {'GONE', 'GINE', 'GOVE', 'GANE'}
            margin_gone_note = None
            for box in margin_boxes:
                token = re.sub(r'[^A-Z]', '', str(box.get('text') or '').upper())
                if token in gone_note_variants:
                    margin_gone_note = {'match': token, 'boxes': [box]}
                    break
            if margin_gone_note is None:
                ordered_margin_boxes = sorted(margin_boxes, key=lambda item: float(item['bbox'][0]))
                for index, first in enumerate(ordered_margin_boxes):
                    first_box = first['bbox']
                    first_token = re.sub(r'[^A-Z]', '', str(first.get('text') or '').upper())
                    for second in ordered_margin_boxes[index + 1:]:
                        second_box = second['bbox']
                        gap = float(second_box[0]) - float(first_box[2])
                        center_gap = abs((float(first_box[1]) + float(first_box[3]) -
                                          float(second_box[1]) - float(second_box[3])) / 2)
                        if gap > 16 or center_gap > 24:
                            break
                        second_token = re.sub(r'[^A-Z]', '', str(second.get('text') or '').upper())
                        joined = first_token + second_token
                        if joined in gone_note_variants:
                            margin_gone_note = {'match': joined, 'boxes': [first, second]}
                            break
                    if margin_gone_note is not None:
                        break
            if margin_gone_note is not None:
                page_image = cv2.imread(str(page_dir / 'page.png'), cv2.IMREAD_GRAYSCALE)
                if page_image is not None:
                    new_column = loss_columns['NEW']
                    x1 = max(0, int(round(float(offset[0]) + float(col_bounds[plant_column][0]) + 3)))
                    x2 = min(page_image.shape[1], int(round(float(offset[0]) +
                                                              float(col_bounds[new_column][1]) - 3)))
                    y1 = max(0, int(round(top + 3)))
                    y2 = min(page_image.shape[0], int(round(bottom - 3)))
                    if x2 > x1 and y2 > y1:
                        row_image = page_image[y1:y2, x1:x2]
                        binary = cv2.threshold(row_image, 100, 255, cv2.THRESH_BINARY_INV)[1]
                        min_run = max(40, int(round((x2 - x1) * 0.10)))
                        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_run, 1))
                        horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
                        component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
                            horizontal, connectivity=8)
                        stroke = None
                        for component in range(1, component_count):
                            sx, sy, sw, sh, _ = component_stats[component]
                            if sw < min_run:
                                continue
                            stroke_left, stroke_right = x1 + int(sx), x1 + int(sx + sw)
                            crossed_columns = [column for column in range(plant_column, new_column + 1)
                                               if stroke_left < float(offset[0]) + float(col_bounds[column][1])
                                               and stroke_right > float(offset[0]) + float(col_bounds[column][0])]
                            if len(crossed_columns) < 2:
                                continue
                            if stroke is None or sw > stroke['run_px']:
                                stroke = {'bbox': [stroke_left, y1 + int(sy),
                                                   stroke_right, y1 + int(sy + sh)],
                                          'run_px': int(sw),
                                          'crossed_grid_columns': crossed_columns}
                        if stroke is not None:
                            gone_like = True
                            crossed_out_gone_evidence = {
                                'margin_note': margin_gone_note,
                                'horizontal_stroke': stroke,
                                'minimum_run_px': min_run,
                                'pixel_threshold': 100,
                                'rule': 'row-aligned near-exact GONE note in left margin plus a horizontal stroke crossing Plant through New cells'}
        notes_heading_boxes = []
        if plant_column is not None:
            plant_bounds = col_bounds[plant_column]
            plant_left = float(offset[0]) + float(plant_bounds[0])
            plant_right = float(offset[0]) + float(plant_bounds[1])
            for box in aligned_boxes:
                bbox = box.get('bbox') or []
                text = str(box.get('text') or '').strip()
                if len(bbox) != 4 or float(box.get('conf') or 0) < 0.5:
                    continue
                center_x = (float(bbox[0]) + float(bbox[2])) / 2
                if (plant_left <= center_x <= plant_right
                        and re.fullmatch(r'notes\s*[:.]?', text, re.I)):
                    notes_heading_boxes.append(box)
        if notes_heading_boxes and plant.casefold() == 'notes':
            support_evidence = {}
            supported_frond_count = False
            supported_new_count = False
            for field, column in field_columns.items():
                if column is None:
                    support_evidence[field] = {'status': 'source_column_unavailable'}
                    continue
                cell = cells.get((row_number, column), {})
                if original_export_policy is None:
                    selected_value = str(cell.get('text') or '').strip()
                    policy_state, threshold = 'not_applied', None
                else:
                    selected_value, policy_state, threshold = decide_source_cell(cell, original_export_policy)
                    selected_value = str(selected_value or '').strip()
                direct_entry = bool(selected_value) and not cell.get('filled_by') and not cell.get('frame_only_blank')
                numeric_value = bool(re.fullmatch(r'\d+(?:\.\d+)?', selected_value)) if direct_entry else False
                single_glyph = bool(re.fullmatch(r'[A-Za-z]', selected_value)) if direct_entry else False
                if field == 'F_1M':
                    supported_frond_count = numeric_value
                else:
                    supported_new_count = numeric_value or single_glyph
                support_evidence[field] = {'column': column,
                                           'source_text': str(cell.get('text') or ''),
                                           'source_text_page': str(cell.get('text_page') or ''),
                                           'source_text_cell': str(cell.get('text_cell') or ''),
                                           'source_confidence': float(cell.get('conf') or 0),
                                           'source_fill_method': str(cell.get('filled_by') or ''),
                                           'policy_state': policy_state,
                                           'policy_threshold': threshold,
                                           'selected_value': selected_value,
                                           'numeric_frond_count': numeric_value if field == 'F_1M' else None,
                                           'single_glyph_or_numeric_NEW_count': numeric_value or single_glyph if field == 'NEW' else None}
            if not supported_frond_count and not supported_new_count:
                return {'include': False, 'reason': 'notes_footer_not_observation',
                        'evidence': {'physical_row': row_number,
                                     'source_values': values,
                                     'source_page_ocr_text': footer_text,
                                     'notes_heading_boxes': notes_heading_boxes,
                                     'field_support': support_evidence,
                                     'rule': 'row-aligned Notes label in the Plant Tag column without a source-supported numeric F_1M count or numeric/single-glyph NEW count'}}
    if gone_like:
        evidence = {'source_number_cell_ocr': raw_number_cell,
                    'physical_row': str(record.get('_row', '')),
                    'rule': 'source-page crossed-out/GONE row mark'}
        if crossed_out_gone_evidence is not None:
            evidence.update(crossed_out_gone_evidence)
        return {'include': False, 'reason': 'crossed_out_gone_row_not_observation', 'evidence': evidence}
    if not has_observation_entry:
        return {'include': False, 'reason': 'blank_or_context_only_physical_row',
                'evidence': {'source_values': values,
                             'rule': 'no plant tag, new tag, or frond-count entry in the physical row'}}
    return {'include': True, 'reason': 'observation_row_retained',
            'evidence': {'rule': 'source physical plant row has at least one observation entry'}}


def _frond_loss_duplicates(work_run, source_keys):
    tables = defaultdict(lambda: defaultdict(list))
    for page, table, row in source_keys:
        tables[page][table].append(row)
    duplicates = {}
    for page, page_tables in tables.items():
        if len(page_tables) < 2:
            continue
        candidates = []
        for table, rows in page_tables.items():
            table_dir = work_run / page / table
            grid = load_json(table_dir / 'grid_arrows.json')
            crop = load_json(table_dir / 'crop.json')
            names, cells = grid_names(grid)
            fields = frond_loss_columns(names)
            plant_column = fields['PLANT']
            if plant_column is None or all(fields[field] is None for field in ('F_1M', 'NEW')):
                continue
            offset_x, offset_y = map(float, crop['offset'])
            x1, y1, x2, y2 = map(float, crop['bbox'])
            rank = (names[plant_column] == 'PLANT_TAG', sum(col is not None for col in fields.values()),
                    -((x2-x1)*(y2-y1)))
            for row in rows:
                boxes = {}
                for field in ('PLANT', 'F_1M', 'NEW'):
                    cell = cells.get((int(row), fields[field]), {})
                    bbox = cell.get('bbox') or []
                    if len(bbox) == 4:
                        boxes[field] = [value + offset for value, offset in
                                        zip(map(float, bbox), (offset_x, offset_y, offset_x, offset_y))]
                if 'PLANT' in boxes and len(boxes) > 1:
                    candidates.append((rank, (page, table, row), boxes))
        kept = []
        candidates.sort(key=lambda item: (item[0], -int(item[1][1].split('_')[-1]), -int(item[1][2])), reverse=True)
        for _, key, boxes in candidates:
            for keeper, keeper_boxes in kept:
                if keeper[1] == key[1]:
                    continue
                overlap = {field: _overlap_fraction(box, keeper_boxes.get(field)) for field, box in boxes.items()}
                if overlap['PLANT'] >= .8 and max(overlap.get('F_1M', 0), overlap.get('NEW', 0)) >= .8:
                    duplicates[key] = {'reason': 'overlapping_frond_loss_table_row',
                                       'evidence': {'kept_page': keeper[0], 'kept_table': keeper[1], 'kept_row': keeper[2],
                                                    'overlap_fractions': overlap, 'source_page_boxes': boxes,
                                                    'kept_page_boxes': keeper_boxes}}
                    break
            else:
                kept.append((key, boxes))
    return duplicates


def _grid_index_columns(grid):
    printed = {int(cell['col']) for cell in grid.get('cells', [])
               if cell.get('row') == grid.get('header_row', 0) and str(cell.get('text', '')).strip() == '#'}
    info = grid.get('index_column')
    if isinstance(info, int):
        return printed | {info}
    if not isinstance(info, dict):
        return printed
    if isinstance(info.get('col'), int):
        return printed | {info['col']}
    bounds = grid.get('col_bounds', [])
    if not bounds or 'x1' not in info or 'x2' not in info:
        return printed
    left, right = float(info['x1']), float(info['x2'])
    overlaps = []
    for column, bound in enumerate(bounds):
        if isinstance(bound, dict):
            cell_left = bound.get('x1', bound.get('left'))
            cell_right = bound.get('x2', bound.get('right'))
        else:
            cell_left, cell_right = bound[:2]
        if cell_left is None or cell_right is None:
            continue
        overlap = max(0.0, min(float(cell_right), right) - max(float(cell_left), left))
        overlaps.append((overlap, column))
    overlap, column = max(overlaps, default=(0.0, None))
    return printed | {column} if column is not None and overlap > 0 else printed


def _frond_density_observation_decision(record, table_dir, original_export_policy):
    grid = load_json(table_dir / 'grid_arrows.json')
    row_index = int(record.get('_row', 0) or 0)
    names, cells = grid_names(grid)
    excluded_columns = _grid_index_columns(grid)
    field_decisions = []
    supported_entries = []
    for column, header in names.items():
        if column in excluded_columns:
            continue
        cell = cells.get((row_index, column), {})
        value, status, threshold = decide_source_cell(cell, original_export_policy)
        evidence = {'source_grid_header': header, 'source_grid_column': column,
                    'source_text': str(cell.get('text') or ''),
                    'source_text_page': str(cell.get('text_page') or ''),
                    'source_confidence': float(cell.get('conf') or 0),
                    'source_fill_method': str(cell.get('filled_by') or ''),
                    'accepted_value': value, 'confidence_status': status,
                    'applied_threshold': threshold}
        field_decisions.append(evidence)
        if str(value or '').strip():
            supported_entries.append({key: evidence[key] for key in
                                      ('source_grid_header', 'source_grid_column', 'accepted_value',
                                       'confidence_status', 'source_fill_method')})
    return {'include': bool(supported_entries),
            'reason': ('supported_body_observation_entry' if supported_entries else
                       'no_source_supported_body_observation_entry'),
            'evidence': {'physical_row': row_index,
                         'excluded_printed_index_columns': sorted(excluded_columns),
                         'supported_entry_count': len(supported_entries),
                         'supported_entries': supported_entries,
                         'field_decisions': field_decisions,
                         'acceptance_policy_source': 'original_cfg_export_confidence_policy'}}

