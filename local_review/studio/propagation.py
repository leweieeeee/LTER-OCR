from collections import defaultdict
import json


def mapping(value):
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value or '{}')
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def row_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def native_edges(tables, raw_cells, cells, w8_rows):
    edges = {}
    for (page, table_name), table in tables.items():
        names = {col: name for name, col in table['names'].items()}
        positions = table['positions']
        for (row, col), identifier in positions.items():
            raw = raw_cells.get(identifier, {})
            if row <= table['header']:
                continue
            final = raw.get('_physical_final')
            if isinstance(final, dict):
                if final.get('state') != 'arrow' or not final.get('present') or not final.get('link_valid'):
                    continue
                source_row = row_number(final.get('source_row'))
                source_col = row_number(final.get('source_col'))
                stage = 'W8 final'
            else:
                field = names.get(col)
                matches = w8_rows.get((page, table_name, str(row)), [])
                record = matches[0] if len(matches) == 1 else {}
                if record and field in record:
                    value = str(record.get(field) or '')
                    cell = cells[identifier]
                    cell['currentText'] = value
                    confidence = [s['confidence'] for s in cell['stages']
                                  if s.get('value') == value and s.get('confidence') is not None]
                    links = mapping(record.get('_filled_from'))
                    cell['currentConfidence'] = max(confidence) if confidence and field not in links else None
                    if field not in links or not value:
                        continue
                    source_row = row_number(links[field])
                    source_col = col
                    stage = 'W8'
                elif not w8_rows and raw.get('filled_by') == 'arrow' and raw.get('text'):
                    source_row = row_number(raw.get('filled_from_row'))
                    source_col = col
                    stage = 'W6'
                    cells[identifier]['currentText'] = str(raw['text'])
                    cells[identifier]['currentConfidence'] = None
                else:
                    continue
            edges[identifier] = {
                'kind': 'arrow',
                'sourceId': positions.get((source_row, source_col)),
                'stage': stage,
            }
    return edges


def trace_edge(target, edges, cells):
    chain, seen = [], set()
    current = target
    result = {'kind': 'arrow', 'targetId': target, 'rootId': None, 'rootKey': None,
              'stage': edges[target].get('stage')}
    while current in edges:
        if current in seen:
            return {**result, 'chain': [*chain, current], 'status': 'cycle'}
        seen.add(current)
        chain.append(current)
        current = edges[current]['sourceId']
        if current is None or current not in cells:
            return {**result, 'chain': chain, 'status': 'missing_source'}
    if current not in cells:
        return {**result, 'chain': chain, 'status': 'missing_source'}
    target_text = str(cells[target].get('currentText', cells[target].get('text', '')) or '').strip()
    root_text = str(cells[current].get('currentText', cells[current].get('text', '')) or '').strip()
    return {**result, 'rootId': current, 'chain': [*chain, current], 'status': 'resolved',
            'sourceValueDiffers': target_text.casefold() != root_text.casefold()}


def root_key(root_id, target_key, outputs):
    keys = outputs.get(root_id, [])
    if not keys:
        return None
    if target_key:
        column = target_key.split(':')[-1]
        same_column = [key for key in keys if key.split(':')[-1] == column]
        if len(same_column) == 1:
            return same_column[0]
        return None
    return keys[0] if len(keys) == 1 else None


def attach_propagation(edges, cells, links, overridden_keys=()):
    outputs = defaultdict(list)
    for key, ids in links.items():
        if ids and key not in overridden_keys:
            outputs[ids[0]].append(key)
    traces = {target: trace_edge(target, edges, cells) for target in edges}
    for target, trace in traces.items():
        if target not in cells:
            continue
        first_key = outputs.get(target, [None])[0]
        cells[target]['propagation'] = {
            **trace, 'rootKey': root_key(trace['rootId'], first_key, outputs),
        }
    result = {}
    for key, ids in links.items():
        if not ids or ids[0] not in traces or key in overridden_keys:
            continue
        trace = traces[ids[0]]
        result[key] = {**trace, 'rootKey': root_key(trace['rootId'], key, outputs)}
    return result
