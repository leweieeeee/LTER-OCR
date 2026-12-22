import csv
import hashlib
import json
import re
from pathlib import Path

from .intake import HEADER_MODEL, PIPELINE_VERSION, ROOT, identify_family, local_metadata_available, read_json, survey_headers, write_json
from .sheets import read_csv_header, read_sheet


ARTIFACTS = ('vision_receipt.json', 'latest_w8_prepared/receipt.json', 'latest_w8_readings/receipt.json',
             'latest_w8/receipt.json', 'latest_w8/trace.json', 'w10_latest/header_calls.jsonl',
             'w10_latest/header_receipt.json', 'w10_latest/field_decisions.jsonl',
             'latest_records_receipt.json', 'records_7_final.csv', 'review_schema.csv')


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def implementation_sha256():
    paths = []
    for directory in ('ocr_pipeline', 'ocr_runtime'):
        paths.extend(p for p in (ROOT / directory).rglob('*') if p.is_file()
                     and p.suffix in ('.py', '.yaml', '.json', '.csv') and '__pycache__' not in p.parts)
    studio = ROOT / 'local_review/studio'
    paths.extend(studio.glob('latest_*.py'))
    paths.extend(studio / name for name in ('intake.py', 'sheets.py', 'survey_catalog.py'))
    paths.extend(p for p in (studio / 'profiles').rglob('*') if p.is_file())
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(path.relative_to(ROOT).as_posix().encode('utf-8'))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def artifact_hashes(run):
    return {name: file_sha256(run / name) for name in ARTIFACTS}


def verify_current(run, receipt):
    if receipt.get('implementation_sha256') != implementation_sha256():
        raise ValueError('The saved result uses an earlier implementation. Use a new review data folder to reprocess it.')
    try:
        hashes = artifact_hashes(run)
    except OSError as error:
        raise ValueError('The saved result is incomplete. Use a new review data folder to reprocess it.') from error
    if receipt.get('artifact_sha256') != hashes:
        raise ValueError('The saved result changed. Use a new review data folder to reprocess it.')


def pdf_identity(pdf, run):
    digest = file_sha256(pdf)
    run.mkdir(parents=True, exist_ok=True)
    path = run / 'pdf_identity.json'
    if path.is_file():
        saved = read_json(path)
        if saved.get('pdf_sha256') != digest or saved.get('pipeline_version') != PIPELINE_VERSION:
            raise ValueError('The saved run belongs to another PDF or pipeline version.')
    else:
        write_json(path, {'pdf_sha256': digest, 'pipeline_version': PIPELINE_VERSION})
    return digest


def progress(status, message, stage):
    write_json(status, {'status': 'running', 'message': message, 'stage': stage})


def stage_vision(pdf, run, status):
    from .latest_vision_catalog import prepare_catalog_vision

    prepare_catalog_vision(pdf, run, status)
    progress(status, 'Identifying the survey from the page and table headers', 'identify')
    return identify_family(run)


def write_schema(run, headers):
    path = run / 'review_schema.csv'
    if path.is_file() and read_csv_header(path) != headers:
        raise ValueError('The saved survey schema changed. Use a new review data folder.')
    if not path.is_file():
        with path.open('x', encoding='utf-8', newline='') as handle:
            csv.writer(handle).writerow(headers)
    return path


def header_processing(run, pages):
    from .latest_w10_qwen import header_cache_path

    path = run / 'w10_latest/header_calls.jsonl'
    if not path.is_file():
        raise ValueError('Qwen did not produce a header response receipt. Retry the PDF.')
    with path.open(encoding='utf-8') as handle:
        calls = [json.loads(line) for line in handle if line.strip()]
    expected = {f'page_{page}' for page in range(pages)}
    successful = [call for call in calls if call.get('status') == 'ok' and call.get('model') == HEADER_MODEL
                  and isinstance(call.get('response'), str) and call['response'].strip()]
    if len(calls) != pages or {call.get('page') for call in calls} != expected or len(successful) != pages:
        raise ValueError('Qwen did not return a valid response for every page. Check Ollama and retry the PDF.')
    keys, models = set(), set()
    for call in calls:
        key = call.get('cache_key', '')
        if not isinstance(key, str) or not re.fullmatch('[0-9a-f]{64}', key):
            raise ValueError('Qwen response has no valid cache identity. Retry the PDF.')
        saved = read_json(header_cache_path(path.parent, key))
        if (saved.get('cache_key') != key or saved.get('status') != 'ok' or saved.get('response') != call['response']
                or not saved.get('prompt_eval_count') or not saved.get('eval_count')):
            raise ValueError('Qwen response has no verified local model receipt. Retry the PDF.')
        keys.add(key)
        models.add(call.get('model_digest'))
    if len(models) != 1 or None in models:
        raise ValueError('The Qwen model changed during processing. Retry the PDF with one model installed.')
    return {'status': 'complete', 'w8': 'W8 retained OCR values with review flags',
            'w10': 'Header and assignment rules with site safeguard', 'header_model': HEADER_MODEL,
            'header_status': 'complete', 'header_requests': len(calls), 'header_successes': len(successful),
            'header_failures': len(calls) - len(successful), 'header_cache_hits': sum(bool(c.get('cache_hit')) for c in calls),
            'header_live_requests': sum(not c.get('cache_hit', False) for c in calls),
            'header_verified_model_responses': len(keys), 'header_model_digest': calls[0].get('model_digest'),
            'header_candidates': sum(len(c.get('decisions', [])) for c in calls),
            'header_accepted': sum(bool(d.get('entry')) for c in calls for d in c.get('decisions', [])),
            'header_withheld': sum(not d.get('entry') for c in calls for d in c.get('decisions', [])),
            'header_response_file': 'w10_latest/header_calls.jsonl'}


def stage_counts(run):
    targeted = read_json(run / 'latest_w8_readings/receipt.json')['counts']
    w8 = read_json(run / 'latest_w8/receipt.json')
    with (run / 'w10_latest/field_decisions.jsonl').open(encoding='utf-8') as handle:
        fields = [field for line in handle if line.strip() for field in json.loads(line)['fields'].values()]
    return {'targeted': targeted, 'w8': {k: w8.get(k) for k in ('rows_w7', 'rows_corrected', 'physical_cells',
                                                               'accepted_missing_value_changes')},
            'w10_fields': len(fields), 'w10_assigned': sum(bool(f.get('after')) for f in fields),
            'w10_withheld': sum(not f.get('after') for f in fields),
            'w10_changed': sum(f.get('before') != f.get('after') for f in fields)}


def run_latest(pdf: Path, run: Path, status: Path):
    digest = pdf_identity(pdf, run)
    if (run / 'pipeline_receipt.json').is_file():
        receipt = read_json(run / 'pipeline_receipt.json')
        verify_current(run, receipt)
        return receipt
    if not local_metadata_available(HEADER_MODEL):
        raise ValueError('Qwen is unavailable. Start Ollama and install qwen2.5:7b, then retry the PDF.')
    family = stage_vision(pdf, run, status)
    from .latest_w8 import apply_w8, prepare_w8_geometry
    from .latest_vision_targeted import prepare_targeted
    from .latest_w10 import read_headers
    from .latest_records import build_records

    headers = survey_headers(family, digest)
    schema = write_schema(run, headers)
    progress(status, 'Repairing table rows and columns', 'w8_geometry')
    prepare_w8_geometry(run, family, headers)
    progress(status, 'Rereading uncertain cells and rows', 'targeted')
    prepare_targeted(run, family)
    progress(status, 'Applying the revised W8 rules', 'w8')
    apply_w8(run, family, headers)
    progress(status, 'Asking Qwen to interpret each page header', 'qwen')
    try:
        read_headers(run, family)
    except RuntimeError as error:
        page = re.search(r'page_\d+', str(error))
        location = ' on ' + page.group() if page else ''
        raise ValueError(f'Qwen could not finish the header readings{location}. Check Ollama and retry the PDF.') from error
    pages = read_json(run / 'render.json')['n_pages']
    processing = header_processing(run, pages)
    progress(status, 'Applying W8, W9, W10 and Excel formatting rules', 'records')
    records = build_records(run, family, headers)
    processing['stages'] = stage_counts(run)
    _, rows = read_sheet(run, schema)
    if not rows:
        raise ValueError('No observations were found. Check the detected tables in the PDF.')
    receipt = {'status': 'complete', 'pipeline_version': PIPELINE_VERSION, 'pdf_sha256': digest,
               'implementation_sha256': implementation_sha256(), 'artifact_sha256': artifact_hashes(run),
               'family': family, 'pages': pages, 'rows': len(rows), 'headers': headers,
               'processing': processing, 'records': records}
    write_json(run / 'pipeline_receipt.json', receipt)
    return receipt
