import hashlib
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from .case_geometry import DEFAULT_CASES_DIR, match_cases, normalized_box, read_registry, same_box

from .corrections import document_binding as review_binding, filesystem_path, local_lock, process_lock, replace_json


class CaseConflict(Exception):
    def __init__(self, revision):
        super().__init__('Difficult cases changed in another reviewer session')
        self.revision = revision


@lru_cache(maxsize=32)
def file_sha256(path, size, modified):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def document_binding(item):
    path = item['pdf'].resolve()
    stat = path.stat()
    digest = file_sha256(str(path), stat.st_size, stat.st_mtime_ns)
    return {'pdf_sha256': digest, 'document_id': item['id'],
            'document_name': item['name'], 'pipeline_version': item['pipeline_version']}


def page_frame(item, doc, page):
    if type(page) is not int or not 0 <= page < len(doc['pages']):
        raise ValueError('Unknown source page')
    info = doc['pages'][page]
    path = item['run'] / f'page_{page}' / 'orientation.json'
    if path.is_file():
        import json

        orientation = json.loads(path.read_text(encoding='utf-8-sig'))
    else:
        orientation = None
    return {'page_size': [info['width'], info['height']], 'page_image_sha256': info.get('imageDigest'),
            'orientation': orientation}


def identical_box(a, b):
    return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b) == 4
            and all(type(x) in (int, float) and type(y) in (int, float) and abs(x - y) <= .00001
                    for x, y in zip(a, b)))


def source_details(doc, origin, cell=None, word=None, text=None, confidence=None, extra=None):
    source = {'origin': origin, 'cell_id': cell, 'word_index': word, 'text': text,
              'confidence': confidence, 'targets': [], 'outputs': []}
    references = []
    if cell is not None:
        entry = doc['cells'][cell]
        source.update({key: entry.get(key) for key in ('table', 'row', 'col')})
        source['targets'] = list(dict.fromkeys(entry.get('targets') or []))
        for key in source['targets']:
            parts = key.split(':')
            if len(parts) != 2 or not all(part.isdecimal() for part in parts):
                continue
            row, col = map(int, parts)
            if row < len(doc['rows']) and col < len(doc['headers']) and col < len(doc['rows'][row]):
                source['outputs'].append({'key': key, 'field': doc['headers'][col], 'value': doc['rows'][row][col]})
                reference = doc.get('groundTruth', {}).get(key)
                if reference:
                    references.append({'key': key, **reference})
        reference = doc.get('sourceTruth', {}).get(cell)
        if reference:
            references.append({'cell_id': cell, **reference})
    if extra:
        source.update(extra)
    return source, references


def cell_target(doc, identifier):
    entry = doc.get('cells', {}).get(identifier) if isinstance(identifier, str) else None
    if not entry or entry.get('sharedHeader'):
        raise ValueError('Unknown or shared source cell')
    page, box = entry.get('page'), entry.get('box')
    if type(page) is not int or not 0 <= page < len(doc['pages']):
        raise ValueError('Source cell has no page')
    source, references = source_details(doc, 'cell', identifier, text=entry.get('text'),
                                        confidence=entry.get('confidence'))
    return {'kind': 'cell', 'page': page, 'box': box, 'source': source, 'references': references}


def word_target(doc, page, index):
    if (type(page) is not int or not 0 <= page < len(doc['pages']) or type(index) is not int
            or not 0 <= index < len(doc['pages'][page].get('words', []))):
        raise ValueError('Unknown page OCR word')
    entry = doc['pages'][page]['words'][index]
    cell = entry.get('cell')
    if not isinstance(cell, str) or cell not in doc.get('cells', {}):
        cell = None
    source, references = source_details(doc, 'word', cell, index, entry.get('text'), entry.get('confidence'))
    return {'kind': 'word', 'page': page, 'box': entry.get('box'), 'source': source, 'references': references}


def region_candidates(doc, page):
    for missing in doc.get('groundTruthMissing', []):
        if missing.get('page') == page and missing.get('box'):
            source, _ = source_details(doc, 'missing_record', extra={'origin_label': missing.get('origin'),
                                                                      'reference_row': missing.get('sourceRow')})
            yield {'kind': 'region', 'page': page, 'box': missing['box'], 'source': source,
                   'references': [{'basis': 'missing_record', 'values': missing.get('values', {}),
                                   'origin': missing.get('origin')}]}
    for decision in doc.get('pageModels', {}).get(str(page), {}).get('decisions', []):
        for box, text, origin in [(decision.get('labelBox'), decision.get('label'), 'header_label'),
                                  *[(box, None, 'header_value') for box in decision.get('valueBoxes', [])]]:
            if not box:
                continue
            source, _ = source_details(doc, origin, text=text, extra={'field': decision.get('field')})
            yield {'kind': 'region', 'page': page, 'box': box, 'source': source, 'references': []}
    for key, entries in doc.get('outputCandidates', {}).items():
        for entry in entries:
            if entry.get('page') != page or not entry.get('box'):
                continue
            source, _ = source_details(doc, 'output_candidate', text=entry.get('value'), extra={'target': key})
            yield {'kind': 'region', 'page': page, 'box': entry['box'], 'source': source, 'references': []}
    for identifier, cell in doc.get('cells', {}).items():
        if cell.get('page') == page and not cell.get('sharedHeader') and cell.get('box'):
            target = cell_target(doc, identifier)
            yield {**target, 'kind': 'region'}
    for index, word in enumerate(doc['pages'][page].get('words', [])):
        if word.get('box'):
            target = word_target(doc, page, index)
            yield {**target, 'kind': 'region'}


def region_targets(doc, page):
    grouped = {}
    for candidate in region_candidates(doc, page):
        box = tuple(round(float(value), 5) for value in candidate['box'])
        grouped.setdefault(box, []).append(candidate)
    priority = {'missing_record': 0, 'header_label': 1, 'header_value': 1, 'output_candidate': 2,
                'cell': 3, 'word': 4}
    for candidates in grouped.values():
        candidates.sort(key=lambda entry: priority[entry['source']['origin']])
        first = candidates[0]
        source = dict(first['source'])
        references = list(first['references'])
        if len(candidates) > 1:
            details, targets = [], list(source.get('targets', []))
            cell_positions = {(entry['source'].get('row'), entry['source'].get('col')) for entry in candidates
                              if entry['source'].get('origin') == 'cell'}
            if len(cell_positions) == 1 and 'row' not in source:
                source['row'], source['col'] = next(iter(cell_positions))
            if source.get('text') is None:
                texts = {entry['source']['text'] for entry in candidates
                         if isinstance(entry['source'].get('text'), str) and entry['source']['text']}
                if len(texts) == 1:
                    source['text'] = next(iter(texts))
            for candidate in candidates:
                item = candidate['source']
                detail = {key: item[key] for key in ('origin', 'field', 'target', 'cell_id', 'word_index')
                          if item.get(key) is not None}
                if detail not in details:
                    details.append(detail)
                targets.extend(item.get('targets', []))
                if item.get('target'):
                    targets.append(item['target'])
                references.extend(ref for ref in candidate['references'] if ref not in references)
            source['evidence'] = details
            source['targets'] = list(dict.fromkeys(targets))
            for key in source['targets']:
                parts = key.split(':')
                if len(parts) != 2 or not all(part.isdecimal() for part in parts):
                    continue
                row, col = map(int, parts)
                if row < len(doc['rows']) and col < len(doc['headers']) and col < len(doc['rows'][row]):
                    output = {'key': key, 'field': doc['headers'][col], 'value': doc['rows'][row][col]}
                    if output not in source['outputs']:
                        source['outputs'].append(output)
                    reference = doc.get('groundTruth', {}).get(key)
                    if reference and {'key': key, **reference} not in references:
                        references.append({'key': key, **reference})
        yield {**first, 'source': source, 'references': references}


def selected_target(doc, target):
    if not isinstance(target, dict):
        raise ValueError('A source target is required')
    kind = target.get('kind')
    if kind == 'cell':
        result = cell_target(doc, target.get('id'))
    elif kind == 'word':
        result = word_target(doc, target.get('page'), target.get('index'))
    elif kind == 'region':
        page, box = target.get('page'), target.get('box')
        if type(page) is not int or not 0 <= page < len(doc['pages']):
            raise ValueError('Unknown source page')
        info = doc['pages'][page]
        if normalized_box(box, [info['width'], info['height']]) is None:
            raise ValueError('Invalid source box')
        matches = [candidate for candidate in region_targets(doc, page) if identical_box(candidate['box'], box)]
        if not matches:
            raise ValueError('This region has no saved source evidence')
        named = [candidate for candidate in matches if candidate['source']['origin'] not in ('cell', 'word')]
        if named:
            if len(named) > 1 and any(candidate['source'] != named[0]['source'] for candidate in named[1:]):
                raise ValueError('This region has more than one source description')
            matches = named
        elif len(matches) > 1:
            cells = [candidate for candidate in matches if candidate['source']['origin'] == 'cell']
            if len(cells) == 1:
                matches = cells
            elif len(cells) > 1 or len(matches) > 1:
                raise ValueError('This region has more than one source description')
        result = matches[0]
    else:
        raise ValueError('Unknown source target kind')
    page = result['page']
    info = doc['pages'][page]
    if normalized_box(result['box'], [info['width'], info['height']]) is None:
        raise ValueError('Source box is outside the page')
    return result


def candidates_for(doc, case):
    page, kind = case['page'], case['kind']
    if not 0 <= page < len(doc['pages']):
        return []
    if kind == 'cell':
        return [cell_target(doc, identifier) for identifier, cell in doc.get('cells', {}).items()
                if cell.get('page') == page and not cell.get('sharedHeader') and cell.get('box')]
    if kind == 'word':
        return [word_target(doc, page, index) for index, _ in enumerate(doc['pages'][page].get('words', []))]
    if kind == 'region':
        return list(region_targets(doc, page))
    return []


def mapped_target(doc, case, frame):
    matches = []
    for candidate in candidates_for(doc, case):
        if match_cases([case], case['pdf_sha256'], case['page'], candidate['box'], frame['page_size'], case['kind'],
                       page_image_sha256=frame['page_image_sha256'], orientation=frame['orientation']):
            matches.append(candidate)
    if case['kind'] == 'region' and len(matches) > 1:
        origin = case.get('source', {}).get('origin')
        preferred = [candidate for candidate in matches if candidate['source']['origin'] == origin]
        if preferred:
            matches = preferred
    return matches[0] if len(matches) == 1 else None


def public_case(case, target=None, mapping='resolved'):
    source = (target or case).get('source', {})
    fields = {output.get('field') for output in source.get('outputs', []) if output.get('field')}
    if source.get('field'):
        fields.add(source['field'])
    return {'id': case['id'], 'page': case['page'], 'box': (target or case)['box'], 'kind': case['kind'],
            'cell': source.get('cell_id') if mapping == 'resolved' else None,
            'word': source.get('word_index') if mapping == 'resolved' else None,
            'targets': source.get('targets', []) if mapping == 'resolved' else [],
            'row': source.get('row') if mapping != 'unresolved' else None,
            'col': source.get('col') if mapping != 'unresolved' else None,
            'field': next(iter(fields)) if len(fields) == 1 else None, 'sourceText': source.get('text'),
            'note': case['note'], 'status': case['status'], 'mapping': mapping,
            'documentId': case['document_id'], 'documentName': case['document_name'],
            'createdAt': case['created_at'], 'updatedAt': case['updated_at']}


class DifficultCaseStore:
    def __init__(self, root=DEFAULT_CASES_DIR, tester_id='local_reviewer'):
        self.root = filesystem_path(Path(root).resolve())
        self.tester_id = tester_id

    def global_state(self):
        state = read_registry(self.root)
        return {'revision': state['revision'], 'cases': [public_case(case, mapping='stored')
                for case in state['cases'] if case['status'] == 'active']}

    def document_state(self, item, doc, state=None):
        state = state or read_registry(self.root)
        binding = document_binding(item)
        scope = review_binding(item, doc)
        result = []
        for case in state['cases']:
            if (case['status'] != 'active' or case['pdf_sha256'] != binding['pdf_sha256']
                    or case.get('review_binding') != scope):
                continue
            page = case['page']
            frame = page_frame(item, doc, page) if 0 <= page < len(doc['pages']) else None
            target = mapped_target(doc, case, frame) if frame else None
            result.append(public_case(case, target, 'resolved' if target else 'unresolved'))
        return {'revision': state['revision'], 'cases': result}

    def save(self, item, doc, value):
        if not isinstance(value, dict) or type(value.get('revision')) is not int or value['revision'] < 0:
            raise ValueError('A valid difficult-case revision is required')
        action = value.get('action')
        if action not in ('mark', 'unmark', 'note'):
            raise ValueError('Unknown difficult-case action')
        note = value.get('note')
        if note is not None:
            if not isinstance(note, str) or len(note) > 500 or '\x00' in note:
                raise ValueError('Notes must be text of at most 500 characters')
            try:
                note.encode('utf-8')
            except UnicodeEncodeError as error:
                raise ValueError('Notes must be valid Unicode') from error
        if action == 'note' and note is None:
            raise ValueError('A note is required')
        binding = document_binding(item)
        scope = review_binding(item, doc)
        target = selected_target(doc, value.get('target')) if action == 'mark' else None
        frame = page_frame(item, doc, target['page']) if target else None
        self.root.mkdir(parents=True, exist_ok=True)
        with local_lock(self.root.resolve()), process_lock(self.root / '.lock'):
            state = read_registry(self.root)
            if value['revision'] != state['revision']:
                raise CaseConflict(state['revision'])
            now = datetime.now(timezone.utc).isoformat()
            changed = None
            if action == 'mark':
                scoped = [case for case in state['cases'] if case.get('review_binding') == scope]
                candidates = match_cases(scoped, binding['pdf_sha256'], target['page'], target['box'],
                                         frame['page_size'], target['kind'],
                                         page_image_sha256=frame['page_image_sha256'], orientation=frame['orientation'])
                if len(candidates) > 1:
                    raise ValueError('This source overlaps more than one marked case')
                if candidates:
                    case = candidates[0]
                    if note is not None and case['note'] != note:
                        case['note'], changed = note, case
                else:
                    case = {**binding, **frame, **target, 'review_binding': scope, 'id': uuid.uuid4().hex, 'status': 'active',
                            'normalized_box': normalized_box(target['box'], frame['page_size']),
                            'note': note or '', 'created_at': now, 'updated_at': now}
                    state['cases'].append(case)
                    changed = case
            else:
                identifier = value.get('id')
                case = next((case for case in state['cases'] if case['id'] == identifier
                             and case['pdf_sha256'] == binding['pdf_sha256'] and case.get('review_binding') == scope), None)
                if case is None:
                    raise ValueError('Unknown difficult case for this PDF')
                if action == 'unmark' and case['status'] == 'active':
                    case['status'], changed = 'removed', case
                elif action == 'note':
                    if case['status'] != 'active':
                        raise ValueError('This difficult case is no longer marked')
                    if case['note'] != note:
                        case['note'], changed = note, case
            if changed:
                changed['updated_at'] = now
                state['revision'] += 1
                state['history'].append({'revision': state['revision'], 'action': action, 'case_id': changed['id'],
                                         'timestamp': now, 'note': changed['note'], 'status': changed['status'],
                                         'actor': self.tester_id})
                replace_json(self.root / 'cases.json', state)
        return self.document_state(item, doc, state)
