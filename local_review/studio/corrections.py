import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from .sheets import ILLEGAL_CHARACTERS, KEY_PATTERN

DEFAULT_CORRECTIONS_DIR = Path(__file__).resolve().parent / 'data/corrections'
DOCUMENT_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z')
REVISION_DIR = re.compile(r'[0-9]{8,}-[0-9a-f]{32}\Z')
SHA256 = re.compile(r'[0-9a-f]{64}\Z')
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp'}
SCHEMA_VERSION = 1
ACTOR = 'local_reviewer'
_locks = {}
_locks_guard = threading.Lock()


class CorrectionConflict(Exception):
    def __init__(self, message, current=None, code='revision_conflict'):
        super().__init__(message)
        self.current = current
        self.code = code


class CorrectionStorageError(Exception):
    pass


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError('Invalid JSON value')


def decode_snapshot(body):
    return json.loads(body.decode('utf-8'), object_pairs_hook=unique_object, parse_constant=invalid_constant)


def digest_file(path):
    path = path.resolve()
    stat = path.stat()
    return cached_digest_file(path, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=128)
def cached_digest_file(path, size, modified):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def document_binding(item, doc):
    if item.get('id') != doc.get('id'):
        raise ValueError('Document identity does not match')
    pages = [{key: page.get(key) for key in ('imageDigest', 'width', 'height')} for page in doc.get('pages', [])]
    cells = {identifier: {key: cell.get(key) for key in ('page', 'box')}
             for identifier, cell in doc.get('cells', {}).items()}
    geometry = [pages, doc.get('rowPages', []), doc.get('rowSources', []), doc.get('links', {}), cells,
                doc.get('propagation', {})]
    evidence = {identifier: {key: cell.get(key) for key in ('text', 'currentText', 'targets', 'sharedHeader',
                                                           'stages', 'w8Review', 'propagation')}
                for identifier, cell in doc.get('cells', {}).items()}
    pdf_sha = digest_file(Path(item['pdf']))
    if item.get('pdf_sha256') and item['pdf_sha256'] != pdf_sha:
        raise ValueError('The source PDF does not match its recorded hash')
    binding = {'documentId': doc['id'], 'pipelineVersion': item.get('pipeline_version'), 'pdfSha256': pdf_sha,
               'worksheetSha256': digest_json([doc['headers'], doc['rows']]),
               'sourceGeometrySha256': digest_json(geometry),
               'sourceEvidenceSha256': digest_json([evidence, doc.get('sourceTruth', {})])}
    if item.get('source_id'):
        source_id = item['source_id']
        if not isinstance(source_id, str) or not DOCUMENT_ID.fullmatch(source_id):
            raise ValueError('Invalid source identity')
        binding['sourceId'] = source_id
    if item.get('reference_sha256'):
        reference = [doc.get(key, default) for key, default in (
            ('groundTruth', {}), ('groundTruthRows', {}), ('groundTruthMissing', []), ('sourceTruth', {}))]
        raw = json.dumps(reference, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
        if hashlib.sha256(raw).hexdigest() != item['reference_sha256']:
            raise ValueError('The linked reference does not match its recorded hash')
        binding['referenceSha256'] = item['reference_sha256']
    return binding


def validate_snapshot(value, doc):
    if not isinstance(value, dict) or set(value) != {'revision', 'edits', 'excludedRows'}:
        raise ValueError('A revision, edits object and excludedRows array are required')
    revision, edits, excluded = value['revision'], value['edits'], value['excludedRows']
    if type(revision) is not int or not 0 <= revision <= 9007199254740991:
        raise ValueError('Revision must be a nonnegative integer')
    if not isinstance(edits, dict) or not isinstance(excluded, list):
        raise ValueError('Edits must be an object and excludedRows must be an array')
    rows, headers = doc['rows'], doc['headers']
    cleaned = {}
    for key, text in edits.items():
        match = KEY_PATTERN.fullmatch(key) if isinstance(key, str) else None
        if not match:
            raise ValueError('Invalid worksheet cell address')
        row, col = map(int, match.groups())
        if row >= len(rows) or col >= len(headers) or col >= len(rows[row]):
            raise ValueError('Worksheet cell is outside this document')
        if not isinstance(text, str) or len(text) > 32767 or ILLEGAL_CHARACTERS.search(text):
            raise ValueError('Cell edits must be valid Excel text')
        try:
            text.encode('utf-8')
        except UnicodeEncodeError as error:
            raise ValueError('Cell edits must be valid Unicode text') from error
        if text != rows[row][col]:
            cleaned[key] = text
    if any(type(row) is not int or not 0 <= row < len(rows) for row in excluded):
        raise ValueError('Excluded rows must be valid zero-based worksheet row numbers')
    if len(set(excluded)) != len(excluded):
        raise ValueError('Excluded rows must be unique')
    return {'revision': revision, 'edits': cleaned, 'excludedRows': sorted(excluded)}


def public_state(state):
    return {key: state[key] for key in ('revision', 'edits', 'excludedRows')}


def empty_state():
    return {'revision': 0, 'edits': {}, 'excludedRows': []}


def cell_context(doc, row, col=None):
    pages, sources = doc.get('rowPages', []), doc.get('rowSources', [])
    page = pages[row] if row < len(pages) else None
    source = sources[row] if row < len(sources) and isinstance(sources[row], dict) else {}
    row_source = {key: source[key] for key in ('box', 'panel') if key in source}
    keys = [f'{row}:{col}'] if col is not None else [f'{row}:{index}' for index in range(len(doc['headers']))]
    identifiers = list(dict.fromkeys(identifier for key in keys for identifier in doc.get('links', {}).get(key, [])))
    cells = []
    for identifier in identifiers:
        cell = doc.get('cells', {}).get(identifier, {})
        cells.append({'id': identifier, 'page': cell.get('page'), 'box': cell.get('box')})
    result = {'page': page, 'rowSource': row_source, 'sourceIds': identifiers, 'sourceCells': cells}
    if col is not None:
        propagation = doc.get('propagation', {}).get(f'{row}:{col}')
        if propagation:
            result['propagation'] = propagation
    return result


def correction_records(doc, state, binding, timestamp, actor=ACTOR):
    records = []
    excluded = set(state['excludedRows'])
    for key in sorted(state['edits'], key=lambda value: tuple(map(int, value.split(':')))):
        row, col = map(int, key.split(':'))
        value = state['edits'][key]
        records.append({'schemaVersion': SCHEMA_VERSION, 'documentId': doc['id'], 'revision': state['revision'],
                        'actor': actor, 'timestamp': timestamp, 'binding': binding, 'kind': 'field', 'key': key,
                        'row': row, 'column': col, 'field': doc['headers'][col], 'originalValue': doc['rows'][row][col],
                        'correctedValue': value, 'operation': 'clear' if value == '' else 'replace',
                        'status': 'row_excluded' if row in excluded else 'effective', **cell_context(doc, row, col)})
    for row in sorted(excluded):
        records.append({'schemaVersion': SCHEMA_VERSION, 'documentId': doc['id'], 'revision': state['revision'],
                        'actor': actor, 'timestamp': timestamp, 'binding': binding, 'kind': 'exclude_row',
                        'row': row, 'originalValues': doc['rows'][row], 'status': 'effective',
                        **cell_context(doc, row)})
    return records


def change_event(previous, current, doc, binding, timestamp, actor=ACTOR):
    changes = []
    old, new = previous['edits'], current['edits']
    for key in sorted(old.keys() | new.keys(), key=lambda value: tuple(map(int, value.split(':')))):
        row, col = map(int, key.split(':'))
        original = doc['rows'][row][col]
        before, after = old.get(key, original), new.get(key, original)
        if before != after:
            changes.append({'kind': 'field', 'key': key, 'field': doc['headers'][col], 'originalValue': original,
                            'before': before, 'after': after, 'action': 'revert' if key not in new
                            else 'clear' if after == '' else 'replace', **cell_context(doc, row, col)})
    old_excluded, new_excluded = set(previous['excludedRows']), set(current['excludedRows'])
    for row in sorted(old_excluded ^ new_excluded):
        changes.append({'kind': 'row', 'row': row, 'action': 'exclude' if row in new_excluded else 'restore',
                        **cell_context(doc, row)})
    return {'schemaVersion': SCHEMA_VERSION, 'documentId': doc['id'], 'revision': current['revision'],
            'previousRevision': previous['revision'], 'actor': actor, 'timestamp': timestamp,
            'binding': binding, 'changes': changes}


def write_bytes(path, data):
    with path.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def write_json(path, value):
    write_bytes(path, json_bytes(value))


def write_jsonl(path, values):
    write_bytes(path, b''.join(json_bytes(value) for value in values))


def sync_directory(path):
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def replace_json(path, value):
    descriptor, name = tempfile.mkstemp(prefix='.state-', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        replace_path(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def replace_path(source, destination):
    for attempt in range(51):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 50:
                raise
            time.sleep(.02)


def local_lock(path):
    with _locks_guard:
        return _locks.setdefault(str(path), threading.Lock())


@contextmanager
def process_lock(path, timeout=120):
    with path.open('a+b') as stream:
        if path.stat().st_size == 0:
            stream.write(b'\0')
            stream.flush()
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == 'nt':
                    import msvcrt

                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, OSError) as error:
                if time.monotonic() >= deadline:
                    raise CorrectionStorageError('Correction storage is busy') from error
                time.sleep(.05)
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def safe_child(parent, name):
    child = parent / name
    if child.resolve() != parent.resolve() / name:
        raise CorrectionStorageError('Invalid correction storage location')
    return child


def filesystem_path(path):
    if os.name != 'nt':
        return path
    value = str(path)
    if value.startswith('\\\\?\\'):
        return path
    if value.startswith('\\\\'):
        return Path('\\\\?\\UNC\\' + value[2:])
    return Path('\\\\?\\' + value)


def relative_file(base, name):
    if not isinstance(name, str) or '\\' in name or ':' in name:
        raise CorrectionStorageError('Invalid image path')
    path = Path(name)
    if path.is_absolute() or not path.parts or any(part in ('.', '..') for part in path.parts):
        raise CorrectionStorageError('Invalid image path')
    result = base.joinpath(*path.parts)
    if result.resolve() != base.resolve().joinpath(*path.parts):
        raise CorrectionStorageError('Invalid image path')
    return result


def validate_candidates(candidates, edits, doc, directory):
    if not isinstance(candidates, list):
        raise CorrectionStorageError('Candidate preparation returned invalid records')
    seen = set()
    for record in candidates:
        if (not isinstance(record, dict) or record.get('training_allowed') is not False
                or record.get('label_text') is not None or record.get('complete_row_transcript') is not None):
            raise CorrectionStorageError('Candidate must remain unavailable for training')
        image = record.get('image')
        if image:
            path = relative_file(directory, image)
            if not path.is_file() or digest_file(path) != record.get('image_sha256'):
                raise CorrectionStorageError('Candidate row image does not match its recorded hash')
        targets = record.get('target_cells')
        if not isinstance(targets, list) or not targets:
            raise CorrectionStorageError('Candidate has no edited cells')
        for target in targets:
            if not isinstance(target, dict):
                raise CorrectionStorageError('Invalid candidate cell')
            key = target.get('key')
            if key not in edits or key in seen:
                raise CorrectionStorageError('Candidate does not match an effective edit')
            row, col = map(int, key.split(':'))
            if (target.get('value') != edits[key] or target.get('original') != doc['rows'][row][col]
                    or target.get('field') != doc['headers'][col]
                    or target.get('role') not in ('literal_candidate', 'output_only')):
                raise CorrectionStorageError('Candidate cell differs from the saved edit')
            crop = target.get('crop')
            if target.get('role') == 'literal_candidate':
                if (not crop or target.get('label_text') != edits[key] or target.get('reasons')
                        or not target.get('source_cell_id')):
                    raise CorrectionStorageError('Literal candidate lacks verified source context')
            elif target.get('label_text') is not None:
                raise CorrectionStorageError('Output-only correction cannot have a literal label')
            if crop:
                path = relative_file(directory, crop)
                if not path.is_file() or digest_file(path) != target.get('crop_sha256'):
                    raise CorrectionStorageError('Candidate crop does not match its recorded hash')
            seen.add(key)
    if seen != set(edits):
        raise CorrectionStorageError('Candidate preparation omitted an effective edit')


def deduplicate_images(staging, revisions, previous_dir, revision_dir):
    index = {}
    if previous_dir:
        previous = safe_child(revisions, previous_dir) / 'image-index.json'
        if previous.is_file():
            try:
                index = json.loads(previous.read_text(encoding='utf-8'))
            except (OSError, ValueError) as error:
                raise CorrectionStorageError('Invalid image index') from error
            if not isinstance(index, dict):
                raise CorrectionStorageError('Invalid image index')
    stats = {'linkedFiles': 0, 'linkedBytes': 0, 'newFiles': 0, 'linkFallbacks': 0}
    local = {}
    for path in sorted(staging.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.resolve().parent != path.parent.resolve() or staging.resolve() not in path.resolve().parents:
            raise CorrectionStorageError('Invalid prepared image')
        digest = digest_file(path)
        source = local.get(digest)
        if source is None and digest in index:
            entry = index[digest]
            if (not isinstance(entry, dict) or not isinstance(entry.get('revisionDirectory'), str)
                    or not REVISION_DIR.fullmatch(entry['revisionDirectory'])):
                raise CorrectionStorageError('Invalid image index')
            candidate = relative_file(safe_child(revisions, entry['revisionDirectory']), entry.get('path'))
            if candidate.is_file() and digest_file(candidate) == digest:
                source = candidate
        if source is not None:
            link = path.with_name('.link-' + uuid.uuid4().hex)
            try:
                os.link(source, link)
                os.replace(link, path)
                stats['linkedFiles'] += 1
                stats['linkedBytes'] += path.stat().st_size
            except OSError:
                stats['linkFallbacks'] += 1
            finally:
                link.unlink(missing_ok=True)
        else:
            index[digest] = {'revisionDirectory': revision_dir, 'path': path.relative_to(staging).as_posix()}
            stats['newFiles'] += 1
        local[digest] = path
    write_json(staging / 'image-index.json', index)
    return stats


class CorrectionStore:
    def __init__(self, root=DEFAULT_CORRECTIONS_DIR, candidate_builder=None, tester_id=ACTOR):
        self.display_root = Path(root).resolve()
        self.root = filesystem_path(self.display_root)
        self.candidate_builder = candidate_builder
        self.tester_id = tester_id

    def directory(self, item, doc):
        identifier = doc.get('id')
        if not isinstance(identifier, str) or not DOCUMENT_ID.fullmatch(identifier) or item.get('id') != identifier:
            raise ValueError('Invalid document identity')
        parent = safe_child(self.root, identifier)
        return safe_child(parent, digest_json(document_binding(item, doc)))

    def read_head(self, directory, item, doc):
        head_path = safe_child(directory, 'state.json')
        if not head_path.is_file():
            return empty_state(), None
        try:
            head = json.loads(head_path.read_text(encoding='utf-8'))
            revision_dir = head['revisionDirectory']
            if (head['schemaVersion'] != SCHEMA_VERSION or not isinstance(revision_dir, str)
                    or not REVISION_DIR.fullmatch(revision_dir)):
                raise ValueError('Invalid saved correction state')
            revision_path = safe_child(safe_child(directory, 'revisions'), revision_dir)
            if not (revision_path / 'state.json').is_file():
                raise ValueError('Missing saved correction revision')
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CorrectionStorageError('Saved correction state could not be read') from error
        binding = document_binding(item, doc)
        if head.get('binding') != binding:
            raise CorrectionConflict('This document has changed since its corrections were saved', code='binding_mismatch')
        try:
            state = validate_snapshot(public_state(head), doc)
            if not revision_dir.startswith(f"{state['revision']:08d}-"):
                raise ValueError('Invalid saved correction revision')
            if json.loads((revision_path / 'state.json').read_text(encoding='utf-8')) != head:
                raise ValueError('Saved correction revision differs')
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CorrectionStorageError('Saved correction state could not be read') from error
        return state, revision_dir

    def response(self, directory, state):
        return public_state(state)

    def committed(self, item, doc):
        directory = self.directory(item, doc)
        with local_lock(directory):
            state, revision_dir = self.read_head(directory, item, doc)
            revision_path = safe_child(safe_child(directory, 'revisions'), revision_dir) if revision_dir else None
            return state, revision_path

    def load(self, item, doc):
        directory = self.directory(item, doc)
        with local_lock(directory):
            state, _ = self.read_head(directory, item, doc)
            return self.response(directory, state)

    def save(self, item, doc, value):
        requested = validate_snapshot(value, doc)
        directory = self.directory(item, doc)
        with local_lock(directory):
            directory.mkdir(parents=True, exist_ok=True)
            with process_lock(safe_child(directory, '.lock')):
                current, previous_dir = self.read_head(directory, item, doc)
                same = requested['edits'] == current['edits'] and requested['excludedRows'] == current['excludedRows']
                if requested['revision'] != current['revision']:
                    if same and requested['revision'] < current['revision']:
                        return self.response(directory, current)
                    raise CorrectionConflict('Corrections changed in another reviewer session', self.response(directory, current))
                if same:
                    return self.response(directory, current)
                binding = document_binding(item, doc)
                revision = current['revision'] + 1
                state = {'revision': revision, 'edits': requested['edits'], 'excludedRows': requested['excludedRows']}
                timestamp = datetime.now(timezone.utc).isoformat()
                revisions = safe_child(directory, 'revisions')
                revisions.mkdir(exist_ok=True)
                revision_dir = f'{revision:08d}-{uuid.uuid4().hex}'
                destination = safe_child(revisions, revision_dir)
                staging = Path(tempfile.mkdtemp(prefix='.pending-', dir=revisions))
                try:
                    builder = self.candidate_builder
                    if builder is None:
                        from .correction_candidates import build_candidates

                        builder = build_candidates
                    excluded = set(state['excludedRows'])
                    eligible = {key: value for key, value in state['edits'].items() if int(key.split(':')[0]) not in excluded}
                    try:
                        candidates = builder(item, doc, eligible, state['excludedRows'], staging)
                    except (ValueError, TypeError, KeyError) as error:
                        raise CorrectionStorageError('Candidate preparation failed') from error
                    validate_candidates(candidates, eligible, doc, staging)
                    image_storage = deduplicate_images(staging, revisions, previous_dir, revision_dir)
                    head = {'schemaVersion': SCHEMA_VERSION, **state, 'binding': binding, 'actor': self.tester_id,
                            'timestamp': timestamp, 'revisionDirectory': revision_dir, 'previousRevisionDirectory': previous_dir,
                            'imageStorage': image_storage,
                            'files': {name: f'revisions/{revision_dir}/{name}' for name in ('corrections.jsonl', 'candidates.jsonl', 'event.json')}}
                    write_json(staging / 'state.json', head)
                    write_json(staging / 'event.json', change_event(current, state, doc, binding, timestamp, self.tester_id))
                    write_jsonl(staging / 'corrections.jsonl', correction_records(doc, state, binding, timestamp, self.tester_id))
                    write_jsonl(staging / 'candidates.jsonl', candidates)
                    for path in staging.rglob('*'):
                        if path.is_file():
                            with path.open('r+b') as stream:
                                os.fsync(stream.fileno())
                    sync_directory(staging)
                    replace_path(staging, destination)
                    sync_directory(revisions)
                    replace_json(directory / 'state.json', head)
                finally:
                    if staging.exists() and staging.resolve().parent == revisions.resolve() and staging.name.startswith('.pending-'):
                        shutil.rmtree(staging)
                return self.response(directory, state)
