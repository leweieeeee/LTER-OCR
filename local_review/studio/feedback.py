import hashlib
import json
from collections import OrderedDict
from io import BytesIO
from pathlib import Path, PureWindowsPath
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageChops

from .case_geometry import normalized_box
from .correction_candidates import CELL, pixel_sha, read_table, row_bounds, row_geometry, token_sha, view_root
from .corrections import (REVISION_DIR, CorrectionStorageError, correction_records, digest_file, document_binding,
                          json_bytes, relative_file, safe_child, validate_candidates)
from .difficult_cases import read_registry


FEEDBACK_SCHEMA = 1
W8_REASONS = {
    'cryptic_side_outside_I_O_literals': 'Cryptic Fish side should be I, O, 1 or 0.',
    'post_arrow_cryptic_I_O_literal_abstention': 'Cryptic Fish side should be I, O, 1 or 0.',
    'closed_site_authority_no_unique_observed_value': 'The site does not match an allowed site for this row.',
    'post_arrow_row_site_authority_abstention': 'The site does not match an allowed site for this row.',
    'closed_NS_no_unique_valid_evidence': 'Frond Density side should be N or S.',
    'post_arrow_closed_NS_abstention': 'Frond Density side should be N or S.',
    'post_date_field_grammar_abstention': 'The value is not a valid date.',
    'post_arrow_typed_field_grammar_abstention': 'The value does not fit the numeric format for this column.'
}
RECORD_FIELDS = ('schema_version', 'id', 'dataset_role', 'status', 'training_allowed', 'text', 'label_text',
                 'complete_row_transcript', 'document_id', 'pipeline_version', 'family', 'source_id', 'synthetic',
                 'pdf_sha256', 'physical_row_id', 'physical_row_key', 'source_rows', 'physical_bbox', 'page', 'table',
                 'physical_row', 'panel', 'page_image_sha256', 'image', 'image_sha256', 'image_pixel_sha256',
                 'image_width_height', 'split', 'protected', 'source_splits', 'protected_page_matches',
                 'split_manifest_sha256')
TARGET_FIELDS = ('key', 'row', 'column', 'field', 'original', 'worksheet_address', 'value', 'role', 'reasons',
                 'source_cell_id', 'bbox', 'selected_ocr', 'ocr_readings', 'current_source_reading', 'source_links',
                 'crop', 'crop_sha256', 'label_text', 'target_source', 'literal_status', 'source_evidence')


class FeedbackError(CorrectionStorageError):
    pass


def jsonl(values):
    return b''.join(json_bytes(value) for value in values)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def basename(value):
    return PureWindowsPath(str(value).replace('/', '\\')).name


def worksheet_link(key, doc, state):
    try:
        row, col = map(int, key.split(':'))
        original, field = doc['rows'][row][col], doc['headers'][col]
        if row < 0 or col < 0:
            return None
    except (ValueError, TypeError, IndexError, AttributeError):
        return None
    return {'key': key, 'row': row, 'column': col, 'field': field, 'originalValue': original,
            'effectiveValue': state['edits'].get(key, original), 'excluded': row in state['excludedRows'],
            'edited': key in state['edits'], 'sourceIds': doc.get('links', {}).get(key, [])}


class SourceCrops:
    def __init__(self, item, doc):
        self.item, self.doc = item, doc
        self.pages, self.files = OrderedDict(), {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for image in self.pages.values():
            image.close()

    def crop(self, page, box):
        if type(page) is not int or not 0 <= page < len(self.doc['pages']):
            return {'status': 'unavailable', 'reason': 'unknown_page'}
        info = self.doc['pages'][page]
        if normalized_box(box, [info['width'], info['height']]) is None:
            return {'status': 'unavailable', 'reason': 'invalid_box', 'page': page}
        result = {'page': page, 'box': box, 'pageImageSha256': info.get('imageDigest')}
        x1, y1, x2, y2 = box
        if (x2 - x1) * (y2 - y1) > .25 * info['width'] * info['height']:
            return {**result, 'status': 'unavailable', 'reason': 'region_exceeds_crop_limit'}
        if not info.get('imageDigest'):
            return {**result, 'status': 'unavailable', 'reason': 'page_image_unavailable'}
        if page not in self.pages:
            if len(self.pages) >= 2:
                _, previous = self.pages.popitem(last=False)
                previous.close()
            path = view_root(self.item['run']) / f'page_{page}/page.png'
            if digest_file(path) != info['imageDigest']:
                raise ValueError('The source page has changed')
            with Image.open(path) as image:
                if image.size != (info['width'], info['height']):
                    raise ValueError('The source page size has changed')
                self.pages[page] = image.convert('RGB')
        self.pages.move_to_end(page)
        pixels = list(map(round, box))
        if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
            return {**result, 'status': 'unavailable', 'reason': 'empty_pixel_box'}
        with self.pages[page].crop(tuple(pixels)) as image:
            output = BytesIO()
            image.save(output, format='PNG')
            data = output.getvalue()
            size = list(image.size)
        digest = hashlib.sha256(data).hexdigest()
        name = f'review/crops/{digest}.png'
        self.files[name] = data
        return {**result, 'status': 'verified', 'pixelBox': pixels, 'size': size, 'path': name, 'sha256': digest}


def source_cell(doc, identifier, crops):
    cell = doc.get('cells', {}).get(identifier)
    if not isinstance(cell, dict):
        return {'source': {'kind': 'cell', 'id': identifier},
                'crop': {'status': 'unavailable', 'reason': 'unknown_cell'}}
    return {'source': {'kind': 'cell', 'id': identifier}, 'reading': cell.get('currentText', cell.get('text')),
            'crop': crops.crop(cell.get('page'), cell.get('box'))}


def tag_records(doc, state, tags, crops):
    result = []
    for entry in tags:
        target = entry['target']
        kind = target['kind']
        links, sources = [], []
        if kind == 'output':
            link = worksheet_link(target['key'], doc, state)
            if link:
                links.append(link)
                sources.extend(source_cell(doc, identifier, crops) for identifier in link['sourceIds'])
        elif kind == 'cell':
            identifier = target['id']
            cell = doc['cells'][identifier]
            sources.append(source_cell(doc, identifier, crops))
            links.extend(link for key in cell.get('targets', []) if (link := worksheet_link(key, doc, state)))
        elif kind == 'word':
            page, index = target['page'], target['index']
            word = doc['pages'][page]['words'][index]
            sources.append({'source': {'kind': 'word', 'page': page, 'index': index}, 'reading': word.get('text'),
                            'crop': crops.crop(page, word.get('box'))})
            cell = doc.get('cells', {}).get(word.get('cell'), {})
            links.extend(link for key in cell.get('targets', []) if (link := worksheet_link(key, doc, state)))
        elif kind == 'region':
            sources.append({'source': target, 'crop': crops.crop(target['page'], target['box'])})
        result.append({'target': target, 'tags': entry['tags'], 'worksheetLinks': links, 'sourceCrops': sources})
    return result


def field_flags(doc, state, crops=None):
    flags = []
    for identifier, cell in sorted(doc.get('cells', {}).items()):
        review = cell.get('w8Review')
        if (not isinstance(review, dict) or not isinstance(review.get('raw'), str)
                or not isinstance(review.get('rules'), list) or not review['rules']):
            continue
        links = [link for key in cell.get('targets', []) if (link := worksheet_link(key, doc, state))]
        flag = {'sourceCellId': identifier, 'page': cell.get('page'), 'box': cell.get('box'),
                      'rawValue': review['raw'], 'rules': review['rules'],
                      'reasons': [W8_REASONS.get(rule, 'The value did not pass a W8 field check.')
                                  for rule in review['rules']], 'worksheetLinks': links}
        if crops is not None:
            flag['sourceCrop'] = crops.crop(cell.get('page'), cell.get('box'))
        flags.append(flag)
    return flags


def correction_history(directory, binding, revision):
    events, seen = [], set()
    while directory is not None and revision > 0:
        if directory.name in seen or not REVISION_DIR.fullmatch(directory.name):
            raise ValueError('Invalid correction history')
        seen.add(directory.name)
        head = read_json(directory / 'state.json')
        event = read_json(directory / 'event.json')
        if (head.get('revision') != revision or head.get('binding') != binding
                or event.get('revision') != revision or event.get('binding') != binding
                or event.get('previousRevision') != revision - 1):
            raise ValueError('Invalid correction history')
        events.append(event)
        previous = head.get('previousRevisionDirectory')
        revision -= 1
        if revision and (not isinstance(previous, str) or not REVISION_DIR.fullmatch(previous)):
            raise ValueError('Missing correction history')
        directory = safe_child(directory.parent, previous) if revision else None
    if revision:
        raise ValueError('Incomplete correction history')
    return list(reversed(events))


def saved_png(path, expected_sha, page_image, box):
    if path.suffix.lower() != '.png' or not path.is_file() or digest_file(path) != expected_sha:
        raise ValueError('A saved crop has changed')
    with Image.open(path) as source:
        if source.format != 'PNG':
            raise ValueError('A saved crop is not a PNG')
        actual = source.convert('RGB')
    expected = page_image.crop(tuple(map(round, box))).convert('RGB')
    if actual.size != expected.size or ImageChops.difference(actual, expected).getbbox():
        raise ValueError('A saved crop does not match the source page')
    return path.read_bytes(), pixel_sha(actual), list(actual.size)


def export_case(case, crops):
    result = {key: case[key] for key in ('id', 'page', 'box', 'kind', 'note', 'status', 'created_at', 'updated_at',
                                        'document_id', 'pipeline_version', 'pdf_sha256', 'page_size',
                                        'page_image_sha256', 'normalized_box', 'review_binding') if key in case}
    result['document_name'] = basename(case.get('document_name') or 'document.pdf')
    source = case.get('source') or {}
    result['source'] = {key: source[key] for key in ('origin', 'cell_id', 'word_index', 'text', 'confidence',
                        'targets', 'outputs', 'table', 'row', 'col', 'field', 'target', 'evidence',
                        'origin_label', 'reference_row') if key in source}
    result['references'] = [{key: reference[key] for key in ('key', 'cell_id', 'value', 'valueField', 'basis',
                             'sourceRow', 'sourceField', 'origin', 'kind', 'rawValue', 'values') if key in reference}
                            for reference in case.get('references', []) if isinstance(reference, dict)]
    orientation = case.get('orientation')
    if isinstance(orientation, dict):
        result['orientation'] = {key: orientation[key] for key in ('right_angle', 'skew_deg', 'raw_to_page')
                                 if key in orientation}
    result['sourceCrop'] = crops.crop(case.get('page'), case.get('box'))
    return result


def candidate_files(item, doc, state, directory):
    if directory is None:
        return [], {}
    candidates = read_jsonl(directory / 'candidates.jsonl')
    eligible = {key: value for key, value in state['edits'].items()
                if int(key.split(':')[0]) not in state['excludedRows']}
    validate_candidates(candidates, eligible, doc, directory)
    binding = document_binding(item, doc)
    files, pages, result = {}, {}, []
    try:
        for record in candidates:
            if (record.get('document_id') != doc['id'] or record.get('pipeline_version') != item.get('pipeline_version')
                    or record.get('pdf_sha256') != binding['pdfSha256']):
                raise ValueError('Candidate belongs to another document')
            targets = [{key: target[key] for key in TARGET_FIELDS if key in target}
                       for target in record['target_cells']]
            record = {**{key: record[key] for key in RECORD_FIELDS if key in record},
                      'source_id': basename(record.get('source_id') or 'document.pdf'),
                      'synthetic': bool(item.get('synthetic')), 'training_allowed': False}
            image_path = record.get('image')
            if image_path:
                row_key, box = record.get('physical_row_key'), record.get('physical_bbox')
                if (not isinstance(row_key, list) or len(row_key) != 4 or row_key[0] != binding['pdfSha256']
                        or not isinstance(row_key[1], str) or not row_key[1].startswith('page_')
                        or not row_key[1][5:].isdigit() or not isinstance(row_key[2], str)
                        or not row_key[2].startswith('table_') or not row_key[2][6:].isdigit()
                        or not isinstance(row_key[3], str) or not row_key[3].isdigit()):
                    raise ValueError('Invalid physical row identity')
                page, table, row = int(row_key[1][5:]), row_key[2], int(row_key[3])
                if not 0 <= page < len(doc['pages']):
                    raise ValueError('Invalid crop page')
                info = doc['pages'][page]
                if record.get('page_image_sha256') != info.get('imageDigest'):
                    raise ValueError('Candidate page identity differs')
                if page not in pages:
                    source = view_root(item['run']) / f'page_{page}/page.png'
                    if not info.get('imageDigest') or digest_file(source) != info['imageDigest']:
                        raise ValueError('The source page has changed')
                    pages[page] = Image.open(source).convert('RGB')
                page_image = pages[page]
                if not isinstance(box, list) or len(box) != 4 or box[3] - box[1] > max(120, info['height'] * .20):
                    raise ValueError('The crop exceeds one physical row')
                expected_id = token_sha([binding['pdfSha256'], page, box])
                if record.get('physical_row_id') != expected_id:
                    raise ValueError('Physical row identity differs')
                table_info = read_table(view_root(item['run']), page, table)
                for target in targets:
                    identifier = target.get('source_cell_id')
                    parsed = CELL.fullmatch(identifier or '')
                    cell = doc.get('cells', {}).get(identifier, {})
                    if (not parsed or tuple(map(int, parsed.groups()[:3])) != (page, int(table[6:]), row)
                            or target.get('bbox') != cell.get('box') or target['key'] not in cell.get('targets', [])):
                        raise ValueError('Candidate cell identity differs')
                    boxes = row_geometry(identifier, doc['cells'], table_info)
                    geometry = row_bounds(np.asarray(page_image.convert('L')), boxes) if boxes else None
                    if not geometry or geometry[0] != box:
                        raise ValueError('Candidate row geometry differs')
                    crop = target.get('crop')
                    if crop:
                        data, _, _ = saved_png(relative_file(directory, crop), target.get('crop_sha256'), page_image, cell['box'])
                        name = 'candidates/cells/' + hashlib.sha256(data).hexdigest() + '.png'
                        files[name], target['crop'] = data, name
                data, pixels, dimensions = saved_png(relative_file(directory, image_path), record.get('image_sha256'),
                                                     page_image, box)
                if pixels != record.get('image_pixel_sha256') or dimensions != record.get('image_width_height'):
                    raise ValueError('Physical row image metadata differs')
                name = 'candidates/images/' + hashlib.sha256(data).hexdigest() + '.png'
                files[name], record['image'] = data, name
            elif any(target.get('crop') for target in targets):
                raise ValueError('A cell crop has no verified row image')
            record['target_cells'] = targets
            result.append(record)
    finally:
        for page in pages.values():
            page.close()
    return result, files


def make_feedback(item, doc, corrections, review, cases_store, expected):
    state, directory = corrections.committed(item, doc)
    review_state = review.load(item, doc)
    case_registry = read_registry(cases_store.root)
    revisions = {'corrections': state['revision'], 'cases': case_registry['revision'], 'review': review_state['revision']}
    if revisions != expected:
        from .corrections import CorrectionConflict

        raise CorrectionConflict('Saved review changed before download. Save and try again.', revisions)
    binding = document_binding(item, doc)
    try:
        if directory:
            head = read_json(directory / 'state.json')
            current_records = read_jsonl(directory / 'corrections.jsonl')
            if current_records != correction_records(doc, state, binding, head['timestamp'], head['actor']):
                raise ValueError('Saved correction records differ')
        else:
            current_records = []
        history = correction_history(directory, binding, state['revision'])
        candidates, images = candidate_files(item, doc, state, directory)
        cases = [case for case in case_registry['cases'] if case.get('review_binding') == binding]
        active = [case for case in cases if case['status'] == 'active']
        ids = {case['id'] for case in cases}
        case_history = [event for event in case_registry['history'] if event.get('case_id') in ids]
        with SourceCrops(item, doc) as crops:
            flags = field_flags(doc, state, crops)
            tags = tag_records(doc, state, review_state['tags'], crops)
            exported_cases = [export_case(case, crops) for case in active]
        files = {'review/state.json': json_bytes(review_state), 'review/flags.jsonl': jsonl(flags),
                 'review/tags.jsonl': jsonl(tags), 'review/difficult-cases.jsonl': jsonl(exported_cases),
                 'review/difficult-history.jsonl': jsonl(case_history),
                 'review/corrections.jsonl': jsonl(current_records), 'review/correction-history.jsonl': jsonl(history),
                 'candidates/candidates.jsonl': jsonl(candidates), **images, **crops.files}
        manifest = {'schemaVersion': FEEDBACK_SCHEMA, 'testerId': review.tester_id(),
                    'document': {'id': doc['id'], 'name': basename(item['name']), 'binding': binding,
                                 'example': bool(item.get('example')), 'synthetic': bool(item.get('synthetic'))},
                    'revisions': revisions, 'trainingAllowed': False,
                    'counts': {'flags': len(flags), 'tags': len(tags), 'difficultCases': len(active), 'corrections': len(current_records),
                               'candidates': len(candidates)},
                    'files': {name: {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
                              for name, data in sorted(files.items())}}
        files['manifest.json'] = json_bytes(manifest)
        output = BytesIO()
        with ZipFile(output, 'w', compression=ZIP_DEFLATED) as archive:
            for name, data in sorted(files.items()):
                archive.writestr(name, data)
        return output.getvalue()
    except (OSError, ValueError, TypeError, KeyError, IndexError, CorrectionStorageError) as error:
        raise FeedbackError('Saved feedback could not be verified. No download was created.') from error
