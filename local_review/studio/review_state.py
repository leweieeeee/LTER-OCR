import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .case_geometry import normalized_box
from .corrections import (CorrectionConflict, CorrectionStorageError, DOCUMENT_ID, digest_json, document_binding,
                          filesystem_path, json_bytes, local_lock, process_lock, replace_json, safe_child)
from .sheets import KEY_PATTERN


DEFAULT_REVIEW_DIR = Path(__file__).resolve().parent / 'data/reviewer'
REVIEW_SCHEMA = 1
TESTER_ID = re.compile(r'[0-9a-f]{32}\Z')
TAG_CONTROL = re.compile(r'[\x00-\x1f\x7f]')


def now():
    return datetime.now(timezone.utc).isoformat()


def default_review():
    return {'revision': 0, 'progress': {'page': 0, 'selectedTarget': None, 'uncertainCursor': None,
                                       'errorCursor': None}, 'tags': []}


def target_value(value, doc):
    if not isinstance(value, dict):
        raise ValueError('A valid selection is required')
    kind = value.get('kind')
    if kind == 'cell' and set(value) == {'kind', 'id'}:
        identifier = value['id']
        if not isinstance(identifier, str) or identifier not in doc.get('cells', {}):
            raise ValueError('Unknown source cell')
        return {'kind': kind, 'id': identifier}
    if kind == 'word' and set(value) == {'kind', 'page', 'index'}:
        page, index = value['page'], value['index']
        if (type(page) is not int or not 0 <= page < len(doc['pages']) or type(index) is not int
                or not 0 <= index < len(doc['pages'][page].get('words', []))):
            raise ValueError('Unknown source word')
        return {'kind': kind, 'page': page, 'index': index}
    if kind == 'region' and set(value) == {'kind', 'page', 'box'}:
        page, box = value['page'], value['box']
        if type(page) is not int or not 0 <= page < len(doc['pages']):
            raise ValueError('Unknown source page')
        info = doc['pages'][page]
        if normalized_box(box, [info['width'], info['height']]) is None:
            raise ValueError('The selected region is outside the page')
        return {'kind': kind, 'page': page, 'box': list(box)}
    if kind == 'output' and set(value) == {'kind', 'key'}:
        key = value['key']
        match = KEY_PATTERN.fullmatch(key) if isinstance(key, str) else None
        if not match:
            raise ValueError('Invalid worksheet cell')
        row, col = map(int, match.groups())
        if row >= len(doc['rows']) or col >= len(doc['headers']) or col >= len(doc['rows'][row]):
            raise ValueError('Worksheet cell is outside this document')
        return {'kind': kind, 'key': key}
    raise ValueError('Unknown selection type')


def checked_text(value, limit, description):
    if not isinstance(value, str) or len(value) > limit or TAG_CONTROL.search(value):
        raise ValueError(description + ' must be valid text')
    try:
        value.encode('utf-8')
    except UnicodeEncodeError as error:
        raise ValueError(description + ' must be valid Unicode') from error
    return value


def validate_review(value, doc):
    if not isinstance(value, dict) or set(value) != {'revision', 'progress', 'tags'}:
        raise ValueError('A revision, progress and tags are required')
    revision, progress, tags = value['revision'], value['progress'], value['tags']
    if type(revision) is not int or not 0 <= revision <= 9007199254740991:
        raise ValueError('Revision must be a nonnegative integer')
    if not isinstance(progress, dict) or set(progress) != {'page', 'selectedTarget', 'uncertainCursor', 'errorCursor'}:
        raise ValueError('Invalid review progress')
    page = progress['page']
    if type(page) is not int or not 0 <= page < len(doc['pages']):
        raise ValueError('Progress page is outside this document')
    selected = progress['selectedTarget']
    cleaned = {'page': page, 'selectedTarget': target_value(selected, doc) if selected is not None else None}
    for name in ('uncertainCursor', 'errorCursor'):
        cursor = progress[name]
        cleaned[name] = checked_text(cursor, 262144, 'Navigation cursor') if cursor is not None else None
    if not isinstance(tags, list) or len(tags) > 10000:
        raise ValueError('Tags must be a list of selections')
    cleaned_tags, targets = [], set()
    for entry in tags:
        if not isinstance(entry, dict) or set(entry) != {'target', 'tags'} or not isinstance(entry['tags'], list):
            raise ValueError('Each tagged selection needs a target and a tag list')
        target = target_value(entry['target'], doc)
        identity = json_bytes(target)
        if identity in targets:
            raise ValueError('A selection can appear only once in tags')
        targets.add(identity)
        if len(entry['tags']) > 12:
            raise ValueError('A selection can have at most 12 tags')
        values, seen = [], set()
        for tag in entry['tags']:
            tag = checked_text(tag, 40, 'Tag').strip()
            if tag and tag.casefold() not in seen:
                seen.add(tag.casefold())
                values.append(tag)
        if values:
            cleaned_tags.append({'target': target, 'tags': values})
    return {'revision': revision, 'progress': cleaned, 'tags': cleaned_tags}


class ReviewStore:
    def __init__(self, root=DEFAULT_REVIEW_DIR):
        self.root = filesystem_path(Path(root).resolve())

    def tester_id(self):
        self.root.mkdir(parents=True, exist_ok=True)
        path = safe_child(self.root, 'tester.json')
        with local_lock(path), process_lock(safe_child(self.root, '.identity-lock')):
            if path.is_file():
                try:
                    value = json.loads(path.read_text(encoding='utf-8'))['testerId']
                    if not isinstance(value, str) or not TESTER_ID.fullmatch(value):
                        raise ValueError('Invalid tester identifier')
                    return value
                except (OSError, ValueError, KeyError, TypeError) as error:
                    raise CorrectionStorageError('The local tester identity could not be read') from error
            value = uuid.uuid4().hex
            replace_json(path, {'schemaVersion': REVIEW_SCHEMA, 'testerId': value})
            return value

    def directory(self, item, doc):
        identifier = doc.get('id')
        if not isinstance(identifier, str) or not DOCUMENT_ID.fullmatch(identifier) or item.get('id') != identifier:
            raise ValueError('Invalid document identity')
        return safe_child(safe_child(safe_child(self.root, 'documents'), identifier),
                          digest_json(document_binding(item, doc)))

    def read(self, directory, item, doc):
        path = safe_child(directory, 'state.json')
        if not path.is_file():
            return default_review()
        try:
            stored = json.loads(path.read_text(encoding='utf-8'))
            if stored['schemaVersion'] != REVIEW_SCHEMA or stored['binding'] != document_binding(item, doc):
                raise ValueError('Saved review binding differs')
            snapshot = {key: stored[key] for key in ('revision', 'progress', 'tags')}
            return validate_review(snapshot, doc)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CorrectionStorageError('Saved review progress could not be read') from error

    def load(self, item, doc):
        directory = self.directory(item, doc)
        with local_lock(directory):
            return self.read(directory, item, doc)

    def save(self, item, doc, value):
        requested = validate_review(value, doc)
        directory = self.directory(item, doc)
        actor = self.tester_id()
        with local_lock(directory):
            directory.mkdir(parents=True, exist_ok=True)
            with process_lock(safe_child(directory, '.lock')):
                current = self.read(directory, item, doc)
                same = all(requested[key] == current[key] for key in ('progress', 'tags'))
                if requested['revision'] != current['revision']:
                    if same and requested['revision'] < current['revision']:
                        return current
                    raise CorrectionConflict('Review progress changed in another reviewer session', current)
                if same:
                    return current
                snapshot = {**requested, 'revision': current['revision'] + 1}
                head = {'schemaVersion': REVIEW_SCHEMA, 'binding': document_binding(item, doc), 'testerId': actor,
                        'updatedAt': now(), **snapshot}
                revisions = safe_child(directory, 'revisions')
                revisions.mkdir(exist_ok=True)
                revision_path = safe_child(revisions, f"{snapshot['revision']:08d}-{uuid.uuid4().hex}.json")
                replace_json(revision_path, head)
                replace_json(safe_child(directory, 'state.json'), head)
                return snapshot

    def session(self):
        path = safe_child(self.root, 'session.json')
        if not path.is_file():
            return {'lastDocumentId': None}
        try:
            value = json.loads(path.read_text(encoding='utf-8'))['lastDocumentId']
            if value is not None and (not isinstance(value, str) or not DOCUMENT_ID.fullmatch(value)):
                raise ValueError('Invalid last document')
            return {'lastDocumentId': value}
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise CorrectionStorageError('The last-open document could not be read') from error

    def open_document(self, item, doc):
        self.directory(item, doc)
        self.root.mkdir(parents=True, exist_ok=True)
        path = safe_child(self.root, 'session.json')
        with local_lock(path), process_lock(safe_child(self.root, '.session-lock')):
            replace_json(path, {'schemaVersion': REVIEW_SCHEMA, 'lastDocumentId': item['id'],
                                'binding': document_binding(item, doc), 'updatedAt': now()})
        return {'lastDocumentId': item['id']}
