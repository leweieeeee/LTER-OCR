import gzip
import json
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parent / 'examples'


@lru_cache(maxsize=1)
def _index():
    return json.loads((ROOT / 'index.json').read_text(encoding='utf-8'))


def is_example(document_id):
    return isinstance(document_id, str) and document_id in _index()


def get_document(document_id):
    if not is_example(document_id):
        raise ValueError('Unknown example')
    entry = _index()[document_id]
    folder = ROOT / entry['stem']
    return {**entry, 'pdf': folder / 'source.pdf', 'run': folder / entry['version']}


@lru_cache(maxsize=1)
def examples():
    return {identifier: get_document(identifier) for identifier, entry in _index().items()
            if entry['version'] == 'latest'}


@lru_cache(maxsize=4)
def document_payload(document_id):
    item = get_document(document_id)
    with gzip.open(item['run'] / 'document.json.gz', 'rt', encoding='utf-8') as handle:
        document = json.load(handle)
    if document.get('id') != document_id:
        raise ValueError('Example document identity differs')
    return document
