import json

from .null_policy import is_null

OBSERVATION_FIELDS = ('SP_CODE', 'COUNT', 'SIZE')


def _has_value(value):
    if value is None:
        return False
    text = str(value).strip()
    if text.casefold() in {'nan', 'none', '<na>'}:
        return False
    return bool(text) and not is_null(text)


def _source_key(record, index):
    location = tuple(str(record.get(field, '')) for field in ('_page', '_table', '_row'))
    return location if all(location) else ('record', str(index))


def _source_columns(record):
    value = record.get('_source_columns', '')
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value) if value else []
    except (TypeError, json.JSONDecodeError):
        return []
    return parsed if isinstance(parsed, list) else []


def _excluded_panel(record):
    return {
        'transect': str(record.get('TRANSECT', '') or ''),
        'source_columns': _source_columns(record),
        'source_entry': str(record.get('SOURCE_ENTRY', '') or ''),
        'canonical_observation_values': {
            field: str(record.get(field, '') or '') for field in OBSERVATION_FIELDS
        },
    }


def filter_context_only_bce_records(records):
    kept = []
    removed = {}
    for index, record in enumerate(records):
        key = _source_key(record, index)
        if any(_has_value(record.get(field)) for field in OBSERVATION_FIELDS):
            kept.append(record)
        else:
            removed.setdefault(key, []).append(record)

    kept_sources = {_source_key(record, index) for index, record in enumerate(kept)}
    exclusions = []
    for key, entries in removed.items():
        page, table, row = key[:3] if len(key) == 3 else ('', '', '')
        exclusions.append({
            'page': page,
            'table': table,
            'row': row,
            'issue': ('non_observation_bce_context_only_panel' if key in kept_sources
                      else 'non_observation_bce_context_only_row'),
            'reason': 'no_non_null_sp_code_count_or_size',
            'excluded_output_record_count': len(entries),
            'excluded_panels': [_excluded_panel(record) for record in entries],
        })
    return kept, exclusions

