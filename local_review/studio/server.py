import argparse
import json
import mimetypes
import shutil
import sys
import webbrowser
from contextlib import contextmanager
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit
from urllib.request import ProxyHandler, build_opener

APP = Path(__file__).resolve().parent
ROOT = APP.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_review.studio.accuracy import accuracy_fields
from local_review.studio.comparison import compare_documents
from local_review.studio.correction_candidates import view_root
from local_review.studio.corrections import (CorrectionConflict, CorrectionStorageError, CorrectionStore,
                                             decode_snapshot, empty_state, local_lock, process_lock)
from local_review.studio.difficult_cases import CaseConflict, DifficultCaseStore
from local_review.studio.evidence import build_evidence
from local_review.studio.examples import document_payload as example_payload, is_example
from local_review.studio.feedback import FeedbackError, make_feedback
from local_review.studio.intake import Intake, MAX_PDF_BYTES, current_uploads, examples, get_document
from local_review.studio.review_state import DEFAULT_REVIEW_DIR, ReviewStore
from local_review.studio.sheets import export_xlsx, read_sheet

STATIC = {'/': 'index.html', '/style.css': 'style.css', '/app.js': 'app.js'}
MAX_EDITS_BYTES = 2 * 1024 * 1024
@lru_cache(maxsize=8)
def worksheet(document_id):
    if is_example(document_id):
        doc = document_payload(document_id)
        return doc['headers'], doc['rows']
    item = get_document(document_id)
    return read_sheet(item['run'], item['schema'])


@lru_cache(maxsize=16)
def document_payload(document_id):
    if is_example(document_id):
        return example_payload(document_id)
    item = get_document(document_id)
    headers, rows = worksheet(document_id)
    evidence = build_evidence(item['run'], headers, rows)
    return {'id': document_id, 'name': item['name'], 'pages': item['pages'], 'difficult': item['difficult'],
            'baseline_id': item.get('baseline_id'), 'pipeline_version': item['pipeline_version'],
            'headers': headers, 'rows': rows, 'processing': item['processing'], **evidence,
            'groundTruth': {}, 'groundTruthRows': {}, 'groundTruthMissing': [], 'sourceTruth': {}}


@lru_cache(maxsize=16)
def accuracy_reference(document_id):
    if not is_example(document_id):
        return None
    doc = document_payload(document_id)
    return accuracy_fields(doc, len(doc['pages']))


def accuracy_payload(item, corrections):
    identifier = item['id']
    fields = accuracy_reference(identifier)
    snapshot = empty_state()
    if fields is not None:
        snapshot = corrections.load(item, document_payload(identifier))
    return {
        'id': identifier, 'pageCount': item['pages'],
        **(fields or accuracy_fields({}, item['pages'])),
        'corrections': {key: snapshot[key] for key in ('revision', 'edits', 'excludedRows')}
    }


def single(query, key):
    values = query.get(key, [])
    if len(values) != 1 or not values[0]:
        raise ValueError('A single ' + key + ' is required')
    return values[0]


def revision_query(query, name):
    value = single(query, name)
    if not value.isascii() or not value.isdecimal() or len(value) > 16 or int(value) > 9007199254740991:
        raise ValueError('A valid ' + name + ' revision is required')
    return int(value)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, corrections_dir=None, difficult_cases_dir=None, review_data_dir=None):
        super().__init__(address, Handler)
        self.intake = Intake()
        self.review = ReviewStore(review_data_dir or DEFAULT_REVIEW_DIR)
        tester_id = self.review.tester_id()
        self.corrections = CorrectionStore(corrections_dir or self.review.root / 'corrections', tester_id=tester_id)
        self.difficult_cases = DifficultCaseStore(difficult_cases_dir or self.review.root / 'difficult_cases', tester_id)

    @contextmanager
    def transaction(self):
        path = self.review.root / '.transactions.lock'
        with local_lock(path), process_lock(path):
            yield


class Handler(BaseHTTPRequestHandler):
    server_version = 'LTERReview/1.0'

    def log_message(self, format, *args):
        sys.stderr.write('%s - %s\n' % (self.address_string(), format % args))

    def authorized(self):
        port = self.server.server_port
        allowed = {f'127.0.0.1:{port}', f'localhost:{port}'}
        host = self.headers.get('Host', '').lower()
        if host not in allowed:
            return False
        origin = self.headers.get('Origin')
        if origin and origin.lower() != 'http://' + host:
            return False
        return self.headers.get('Sec-Fetch-Site', '').lower() in ('', 'same-origin', 'none')

    def respond(self, body, content_type, status=200, filename=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Referrer-Policy', 'no-referrer')
        if filename:
            self.send_header('Content-Disposition', "attachment; filename*=UTF-8''" + quote(filename, safe=''))
        try:
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            return

    def send_json(self, value, status=200):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
        self.respond(body, 'application/json; charset=utf-8', status)

    def send_correction_conflict(self, error):
        result = {'error': str(error), 'code': error.code}
        if error.current is not None:
            result['current'] = error.current
        return self.send_json(result, 409)

    def send_file(self, path, content_type, filename=None, disposition='attachment'):
        with path.open('rb') as source:
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(path.stat().st_size))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Referrer-Policy', 'no-referrer')
            if filename:
                self.send_header('Content-Disposition', disposition + "; filename*=UTF-8''" + quote(filename, safe=''))
            try:
                self.end_headers()
                shutil.copyfileobj(source, self.wfile)
            except ConnectionError:
                return

    def request_url(self):
        url = urlsplit(self.path)
        if url.scheme or url.netloc or url.fragment:
            raise ValueError('Invalid request path')
        return url.path, parse_qs(url.query, keep_blank_values=True, max_num_fields=8)

    def read_body(self, limit, content_type):
        if self.headers.get('Transfer-Encoding'):
            raise ValueError('Transfer encoding is not supported')
        if self.headers.get_content_type() != content_type:
            raise ValueError('Expected ' + content_type)
        length = self.headers.get('Content-Length')
        if not length or not length.isdecimal():
            raise ValueError('A valid Content-Length is required')
        length = int(length)
        if length < 1 or length > limit:
            raise ValueError('Request body exceeds the allowed size or is empty')
        data = self.rfile.read(length)
        if len(data) != length:
            raise ValueError('Incomplete request body')
        return data

    def do_GET(self):
        if not self.authorized():
            return self.send_json({'error': 'Only local requests are allowed'}, 403)
        try:
            path, query = self.request_url()
            if path in STATIC:
                file = APP / STATIC[path]
                return self.send_file(file, mimetypes.guess_type(file)[0] or 'application/octet-stream')
            if path == '/api/catalog':
                catalog = []
                for identifier, example in examples().items():
                    try:
                        item = get_document(identifier)
                        ready = True
                    except (ValueError, OSError, KeyError):
                        item = {**example, 'processing': {'status': 'unavailable',
                                'header_status': 'unavailable', 'message': 'The current result is unavailable.'}}
                        ready = False
                    catalog.append({**{key: item[key] for key in ('id', 'name', 'pages', 'difficult',
                                                                   'baseline_id', 'pipeline_version', 'processing')},
                                    'example': bool(item.get('example')), 'ready': ready})
                for item in current_uploads():
                    catalog.append({**{key: item[key] for key in ('id', 'name', 'pages', 'difficult',
                                                                   'baseline_id', 'pipeline_version', 'processing')},
                                    'example': False, 'ready': True})
                return self.send_json(catalog)
            if path == '/api/job':
                return self.send_json(self.server.intake.status(single(query, 'id')))
            if path == '/api/session':
                return self.send_json(self.server.review.session())
            if path == '/api/document':
                return self.send_json(document_payload(single(query, 'id')))
            if path == '/api/accuracy':
                item = get_document(single(query, 'id'))
                return self.send_json(accuracy_payload(item, self.server.corrections))
            if path == '/api/corrections':
                identifier = single(query, 'id')
                item = get_document(identifier)
                return self.send_json(self.server.corrections.load(item, document_payload(identifier)))
            if path == '/api/review-state':
                identifier = single(query, 'id')
                item = get_document(identifier)
                return self.send_json(self.server.review.load(item, document_payload(identifier)))
            if path == '/api/feedback':
                identifier = single(query, 'id')
                item, doc = get_document(identifier), document_payload(identifier)
                expected = {key: revision_query(query, key) for key in ('corrections', 'cases', 'review')}
                with self.server.transaction():
                    output = make_feedback(item, doc, self.server.corrections, self.server.review,
                                           self.server.difficult_cases, expected)
                return self.respond(output, 'application/zip', filename=Path(item['name']).stem + '_feedback_v1.zip')
            if path == '/api/difficult-cases':
                if 'id' not in query:
                    return self.send_json(self.server.difficult_cases.global_state())
                identifier = single(query, 'id')
                item = get_document(identifier)
                return self.send_json(self.server.difficult_cases.document_state(item, document_payload(identifier)))
            if path == '/api/comparison':
                identifier = single(query, 'id')
                item = get_document(identifier)
                if not item.get('baseline_id'):
                    raise ValueError('No previous result is available for this document')
                return self.send_json(compare_documents(document_payload(item['baseline_id']),
                                                        document_payload(identifier)))
            if path == '/api/pdf':
                item = get_document(single(query, 'id'))
                return self.send_file(item['pdf'], 'application/pdf', item['name'], 'inline')
            if path == '/api/page':
                item = get_document(single(query, 'id'))
                page = single(query, 'page')
                if not page.isdecimal() or not 0 <= int(page) < item['pages']:
                    raise ValueError('Unknown page')
                return self.send_file(view_root(item['run']) / f'page_{int(page)}' / 'page.png', 'image/png')
            return self.send_json({'error': 'Unknown route'}, 404)
        except CorrectionConflict as error:
            return self.send_correction_conflict(error)
        except FeedbackError as error:
            self.log_error('%s', error)
            return self.send_json({'error': str(error), 'code': 'feedback_verification_failed'}, 500)
        except CorrectionStorageError:
            return self.send_json({'error': 'Saved review data could not be read. Check local storage.'}, 500)
        except (ValueError, KeyError, IndexError) as error:
            return self.send_json({'error': str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            self.log_error('%s', error)
            return self.send_json({'error': 'The requested review could not be loaded'}, 500)

    def do_POST(self):
        if not self.authorized():
            return self.send_json({'error': 'Only local requests are allowed'}, 403)
        try:
            path, query = self.request_url()
            if path == '/api/upload':
                name = single(query, 'name')
                data = self.read_body(MAX_PDF_BYTES, 'application/pdf')
                return self.send_json(self.server.intake.submit(name, data))
            if path == '/api/session':
                identifier = single(query, 'id')
                item = get_document(identifier)
                value = decode_snapshot(self.read_body(1024, 'application/json'))
                if value != {}:
                    raise ValueError('An empty session request is required')
                with self.server.transaction():
                    result = self.server.review.open_document(item, document_payload(identifier))
                return self.send_json(result)
            if path == '/api/corrections':
                identifier = single(query, 'id')
                item = get_document(identifier)
                value = decode_snapshot(self.read_body(MAX_EDITS_BYTES, 'application/json'))
                with self.server.transaction():
                    result = self.server.corrections.save(item, document_payload(identifier), value)
                return self.send_json(result)
            if path == '/api/review-state':
                identifier = single(query, 'id')
                item = get_document(identifier)
                value = decode_snapshot(self.read_body(MAX_EDITS_BYTES, 'application/json'))
                with self.server.transaction():
                    result = self.server.review.save(item, document_payload(identifier), value)
                return self.send_json(result)
            if path == '/api/difficult-cases':
                identifier = single(query, 'id')
                item = get_document(identifier)
                value = decode_snapshot(self.read_body(16384, 'application/json'))
                with self.server.transaction():
                    result = self.server.difficult_cases.save(item, document_payload(identifier), value)
                return self.send_json(result)
            if path == '/api/export':
                document_id = single(query, 'id')
                item = get_document(document_id)
                headers, rows = worksheet(document_id)
                value = json.loads(self.read_body(MAX_EDITS_BYTES, 'application/json'))
                if not isinstance(value, dict) or not isinstance(value.get('edits'), dict):
                    raise ValueError('An edits object is required')
                excluded = value.get('excludedRows', [])
                if (not isinstance(excluded, list) or any(type(row) is not int or not 0 <= row < len(rows)
                                                          for row in excluded)):
                    raise ValueError('Excluded rows must be valid zero-based worksheet row numbers')
                output = export_xlsx(headers, rows, value['edits'], excluded_rows=excluded)
                filename = Path(item['name']).stem + '_review.xlsx'
                return self.respond(output, 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', filename=filename)
            return self.send_json({'error': 'Unknown route'}, 404)
        except CorrectionConflict as error:
            return self.send_correction_conflict(error)
        except CaseConflict as error:
            return self.send_json({'error': str(error), 'revision': error.revision}, 409)
        except CorrectionStorageError:
            return self.send_json({'error': 'The review could not be saved. Check local storage.',
                                   'code': 'storage_failure'}, 500)
        except (ValueError, KeyError, IndexError, UnicodeError) as error:
            return self.send_json({'error': str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            self.log_error('%s', error)
            return self.send_json({'error': 'The request could not be completed'}, 500)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8791)
    parser.add_argument('--open', action='store_true')
    parser.add_argument('--corrections-dir', type=Path)
    parser.add_argument('--difficult-cases-dir', type=Path)
    parser.add_argument('--review-data-dir', type=Path)
    args = parser.parse_args()
    try:
        server = Server(('127.0.0.1', args.port), corrections_dir=args.corrections_dir,
                        difficult_cases_dir=args.difficult_cases_dir, review_data_dir=args.review_data_dir)
    except OSError as error:
        url = f'http://127.0.0.1:{args.port}'
        try:
            with build_opener(ProxyHandler({})).open(url + '/api/catalog', timeout=2) as response:
                ours = response.headers.get('Server', '').startswith('LTERReview/1.0')
        except OSError:
            ours = False
        if ours:
            print(f'LTER review studio is already running: {url}', flush=True)
            if args.open:
                webbrowser.open(url)
            return
        raise SystemExit(f'Could not open {url}. The port may be in use: {error}')
    with server:
        print(f'LTER review studio: http://127.0.0.1:{server.server_port}', flush=True)
        if args.open:
            webbrowser.open(f'http://127.0.0.1:{server.server_port}')
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
