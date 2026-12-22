import csv
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('LTER_REVIEW_DATA_DIR', Path(__file__).resolve().parent / 'data')).resolve()
JOBS = DATA / 'jobs'
PIPELINE_VERSION = 'v1-review-20261220'
HEADER_MODEL = 'qwen2.5:7b'
OLLAMA_PORT = int(os.environ.get('LTER_OLLAMA_PORT', '11434'))
if not 1 <= OLLAMA_PORT <= 65535:
    raise ValueError('LTER_OLLAMA_PORT must be a valid port')
OLLAMA_URL = f'http://127.0.0.1:{OLLAMA_PORT}'
MODEL_NAMES = ('PP-LCNet_x1_0_doc_ori', 'PP-DocLayout_plus-L', 'RT-DETR-L_wired_table_cell_det',
               'PP-OCRv6_medium_det', 'PP-OCRv6_medium_rec', 'PP-OCRv4_server_rec_doc')
UPLOAD_ID = re.compile(r'r18-([0-9a-f]{64})\Z')
MAX_PDF_BYTES = 100 * 1024 * 1024
MAX_PAGES = 50


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def job_path(document_id):
    match = UPLOAD_ID.fullmatch(document_id)
    if not match:
        raise ValueError('Unknown upload')
    return JOBS / match[1]


def display_name(name):
    name = name.replace('\\', '/').split('/')[-1].strip()
    name = ''.join(c for c in name if c.isprintable())
    if not name or len(name) > 180 or not name.lower().endswith('.pdf'):
        raise ValueError('Choose a PDF file with a valid filename')
    return name


def validate_pdf(data):
    import pymupdf

    if not data.startswith(b'%PDF-'):
        raise ValueError('The uploaded file is not a PDF')
    try:
        with pymupdf.open(stream=data, filetype='pdf') as pdf:
            if pdf.needs_pass:
                raise ValueError('Password-protected PDFs are not supported')
            if not 1 <= len(pdf) <= MAX_PAGES:
                raise ValueError(f'PDFs must contain 1 to {MAX_PAGES} pages')
            for page in pdf:
                width, height = page.rect.width, page.rect.height
                if not all(math.isfinite(v) and 0 < v <= 2500 for v in (width, height)):
                    raise ValueError('The PDF has an unsupported page size')
                if width * height > 2_000_000:
                    raise ValueError('The PDF has an unsupported page size')
            return len(pdf)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError('The PDF could not be opened') from error


def examples():
    from . import examples as catalog

    return catalog.examples()


@lru_cache(maxsize=1)
def example_hashes():
    return {hashlib.sha256(item['pdf'].read_bytes()).hexdigest(): identifier for identifier, item in examples().items()}


def current_receipt(run):
    from .latest_pipeline import verify_current

    path = run / 'pipeline_receipt.json'
    if not path.is_file():
        raise ValueError('The current processing result is not ready')
    receipt = read_json(path)
    processing = receipt.get('processing', {})
    if (receipt.get('pipeline_version') != PIPELINE_VERSION or receipt.get('status') != 'complete'
            or processing.get('header_status') != 'complete' or processing.get('header_model') != HEADER_MODEL
            or processing.get('header_successes') != receipt.get('pages') or not processing.get('header_requests')
            or processing.get('header_failures') != 0):
        raise ValueError('The current processing result is incomplete. Retry the PDF to process it.')
    verify_current(run, receipt)
    return receipt


def get_document(document_id):
    from . import examples as catalog

    if catalog.is_example(document_id):
        return catalog.get_document(document_id)
    folder = job_path(document_id)
    ready = folder / 'document.json'
    if not ready.is_file():
        raise ValueError('The upload is not ready')
    info = read_json(ready)
    run = folder / 'run'
    receipt = current_receipt(run)
    return {'id': document_id, 'name': info['name'], 'pages': info['pages'], 'difficult': False,
            'pdf': folder / 'input.pdf', 'schema': folder / 'schema.csv', 'run': run, 'family': info['family'],
            'processing': receipt['processing'], 'baseline_id': None, 'pipeline_version': PIPELINE_VERSION}


def current_uploads():
    if not JOBS.is_dir():
        return []
    result = []
    for folder in sorted(JOBS.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
        if not folder.is_dir() or not re.fullmatch(r'[0-9a-f]{64}', folder.name):
            continue
        try:
            result.append(get_document('r18-' + folder.name))
        except (ValueError, OSError, KeyError):
            continue
    return result


def identify_family(run):
    from .survey_catalog import detect_family

    return detect_family(run, read_json(run / 'pdf_identity.json')['pdf_sha256'])


def survey_headers(family, pdf_sha256):
    from .survey_catalog import schema_headers

    return schema_headers(family, pdf_sha256)


def check_models():
    home = Path.home() / '.paddlex/official_models'
    missing = [name for name in MODEL_NAMES
               if not (home / name / 'inference.pdiparams').is_file()
               or not any((home / name / f).is_file() for f in ('inference.json', 'inference.yml'))]
    if missing:
        raise ValueError('Required local OCR models are missing. Run python -m prepare_models first: ' + ', '.join(missing))


def offline_network():
    original = socket.socket.connect
    original_ex = socket.socket.connect_ex

    def permitted(address):
        return isinstance(address, tuple) and len(address) >= 2 and address[0] in ('127.0.0.1', '::1') and address[1] == OLLAMA_PORT

    def connect(sock, address):
        if not permitted(address):
            raise OSError('Network access is disabled for review processing')
        return original(sock, address)

    def connect_ex(sock, address):
        if not permitted(address):
            raise OSError('Network access is disabled for review processing')
        return original_ex(sock, address)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex


def local_metadata_available(model):
    try:
        with build_opener(ProxyHandler({})).open(OLLAMA_URL + '/api/tags', timeout=3) as response:
            names = {entry.get('name') for entry in json.load(response).get('models', [])}
        return model in names
    except (OSError, URLError, ValueError, TypeError):
        return False


def save_upload_workbook(folder, receipt, schema):
    from .sheets import export_xlsx, read_sheet

    workbook = folder / 'output.xlsx'
    record = folder / 'workbook_receipt.json'
    if workbook.exists() or record.exists():
        if (workbook.is_file() and record.is_file()
                and read_json(record).get('workbook_sha256') == hashlib.sha256(workbook.read_bytes()).hexdigest()
                and read_json(record).get('implementation_sha256') == receipt['implementation_sha256']):
            return
        raise ValueError('The saved workbook changed. Preserve it and start a new pipeline version.')
    headers, rows = read_sheet(folder / 'run', schema)
    data = export_xlsx(headers, rows, {})
    with workbook.open('xb') as handle:
        handle.write(data)
    write_json(record, {'pipeline_version': PIPELINE_VERSION, 'pdf_sha256': receipt['pdf_sha256'],
                        'implementation_sha256': receipt['implementation_sha256'], 'rows': len(rows),
                        'headers': headers, 'workbook_sha256': hashlib.sha256(data).hexdigest()})


def public_error(error):
    if not isinstance(error, (ValueError, RuntimeError)):
        return 'The local OCR pipeline failed. Check the job log and retry the PDF.'
    message = str(error)
    if re.search(r'(?i)(?:[a-z]:[\\/]|\\\\|/(?:Users|home)/)', message):
        return 'A local processing file could not be used. Check the job log and retry the PDF.'
    return message


def process_upload(document_id):
    folder = job_path(document_id)
    status = folder / 'status.json'
    try:
        os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = '1'
        os.environ['NO_PROXY'] = '127.0.0.1,localhost,::1'
        offline_network()
        from .latest_pipeline import run_latest

        if not local_metadata_available(HEADER_MODEL):
            raise ValueError('Qwen is unavailable. Start Ollama and install qwen2.5:7b, then retry the PDF.')
        check_models()
        upload = read_json(folder / 'upload.json')
        receipt = run_latest(folder / 'input.pdf', folder / 'run', status)
        schema = folder / 'schema.csv'
        if schema.is_file():
            with schema.open(encoding='utf-8', newline='') as handle:
                if next(csv.reader(handle)) != receipt['headers']:
                    raise ValueError('The saved survey schema changed. Start a new pipeline version.')
        else:
            with schema.open('x', encoding='utf-8', newline='') as handle:
                csv.writer(handle).writerow(receipt['headers'])
        save_upload_workbook(folder, receipt, schema)
        write_json(folder / 'document.json', {'name': upload['name'], 'pages': receipt['pages'],
                                              'family': receipt['family'], 'pipeline_version': PIPELINE_VERSION})
        write_json(status, {'status': 'ready', 'message': 'Review is ready', 'id': document_id})
    except Exception as error:
        import traceback

        traceback.print_exc()
        write_json(status, {'status': 'failed', 'message': public_error(error)})
        raise


class Intake:
    def __init__(self, fresh_vision=False):
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='review-ocr')
        self.futures = {}

    def submit(self, name, data):
        name = display_name(name)
        if len(data) > MAX_PDF_BYTES:
            raise ValueError('The PDF exceeds the 100 MB upload limit')
        pages = validate_pdf(data)
        digest = hashlib.sha256(data).hexdigest()
        if digest in example_hashes():
            return {'id': example_hashes()[digest]}
        document_id = 'r18-' + digest
        folder = job_path(document_id)
        with self.lock:
            if (folder / 'document.json').is_file():
                get_document(document_id)
                return {'id': document_id}
            future = self.futures.get(document_id)
            if future and not future.done():
                return {'job': document_id}
            folder.mkdir(parents=True, exist_ok=True)
            pdf = folder / 'input.pdf'
            if pdf.exists() and hashlib.sha256(pdf.read_bytes()).hexdigest() != document_id[4:]:
                raise ValueError('The saved PDF changed. Preserve it and start a new review folder.')
            if not pdf.exists():
                with pdf.open('xb') as handle:
                    handle.write(data)
            write_json(folder / 'upload.json', {'name': name, 'pages': pages})
            write_json(folder / 'status.json', {'status': 'running', 'message': 'Waiting for the local OCR worker'})
            self.futures[document_id] = self.executor.submit(self._run, document_id)
        return {'job': document_id}

    def _run(self, document_id):
        folder = job_path(document_id)
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        try:
            with (folder / 'processing.log').open('a', encoding='utf-8') as log:
                result = subprocess.run([sys.executable, '-m', 'local_review.studio.intake', document_id],
                                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            status = read_json(folder / 'status.json')
            if result.returncode and status.get('status') != 'failed':
                write_json(folder / 'status.json', {'status': 'failed', 'message': 'The local OCR worker stopped. See the job log.'})
        except Exception:
            write_json(folder / 'status.json', {'status': 'failed', 'message': 'Could not start the local OCR worker.'})

    def status(self, document_id):
        folder = job_path(document_id)
        path = folder / 'status.json'
        if not path.is_file():
            raise ValueError('Unknown job')
        status = read_json(path)
        with self.lock:
            future = self.futures.get(document_id)
        if status.get('status') == 'running' and (future is None or future.done()):
            return {'status': 'failed', 'message': 'The previous OCR worker stopped. Upload the PDF again to retry.'}
        return status


if __name__ == '__main__':
    if len(sys.argv) != 2 or not UPLOAD_ID.fullmatch(sys.argv[1]):
        raise SystemExit('A valid upload ID is required')
    process_upload(sys.argv[1])
