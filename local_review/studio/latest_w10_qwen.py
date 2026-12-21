import hashlib
import json
import math
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from ocr_pipeline.llm import validate_response
from ocr_pipeline.w10_v3_page import FIELDS, center, label_parts, parse_value

from .intake import OLLAMA_URL


MODEL = 'qwen2.5:7b'
HOST = OLLAMA_URL
PROMPT_VERSION = 1
SYSTEM = ('Read only the supplied OCR text boxes from a handwritten survey page. '
          'Identify written SITE, TRANSECT, DATE, DATE_COLLECTED, DATE_SORTED and OBS_CODE headers. '
          'For each clear header return its label box ID and the box IDs containing its written value in reading order. '
          'A label and value in the same box use the same ID. A title such as FROND LOSS AT ABCD can use its own ID '
          'for SITE. Do not infer missing text, use row numbers as transects, or treat printed revision dates as survey dates. '
          'Keep separate panels and collection and sorting dates distinct. Return an empty candidates list when unclear. '
          'Return JSON only.')


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(encoded(value))
    temporary.replace(path)


def write_lines(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        for value in values:
            stream.write(encoded(value) + b'\n')
    temporary.replace(path)


def request_json(path, body=None):
    request = Request(HOST + path, data=encoded(body) if body is not None else None,
                      headers={'Content-Type': 'application/json'})
    with build_opener(ProxyHandler({})).open(request, timeout=300) as response:
        return json.load(response)


def model_identity():
    try:
        models = request_json('/api/tags').get('models', [])
    except (OSError, ValueError, URLError) as error:
        raise RuntimeError(f'Cannot reach the local header model at {HOST}: {error}') from error
    found = [m for m in models if m.get('name') == MODEL]
    if len(found) != 1 or not found[0].get('digest'):
        raise RuntimeError(f'Local Ollama model {MODEL} or its digest is unavailable')
    return {'name': MODEL, 'digest': found[0]['digest']}


def page_sources(staged):
    sources = []
    for index, box in enumerate(staged['page'].get('boxes', [])):
        bounds, text = box.get('bbox') or [], str(box.get('text') or '').strip()
        if len(bounds) != 4 or not text or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bounds):
            continue
        x, y = center(bounds)
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1] or not 0 <= x < staged['width'] or not 0 <= y < staged['height']:
            continue
        in_body = any(p['bbox'][0] <= x < p['bbox'][2] and p['body_top'] + .65*p['row_height'] <= y < p['bbox'][3]
                      for p in staged['panels'])
        if in_body:
            continue
        sources.append({'id': f'b{index:04d}', 'text': text, 'bbox': bounds, 'conf': box.get('conf')})
    return sources


def make_schema(sources):
    ids = [s['id'] for s in sources] or ['']
    candidate = {'type': 'object', 'additionalProperties': False,
                 'required': ['field', 'label_id', 'value_ids'],
                 'properties': {'field': {'type': 'string', 'enum': list(FIELDS)},
                                'label_id': {'type': 'string', 'enum': ids},
                                'value_ids': {'type': 'array', 'maxItems': 3,
                                              'items': {'type': 'string', 'enum': ids}}}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['candidates'],
            'properties': {'candidates': {'type': 'array', 'maxItems': 24, 'items': candidate}}}


def validate_candidates(parsed, sources):
    ids = {s['id'] for s in sources}
    seen = set()
    for candidate in parsed['candidates']:
        label, values = candidate['label_id'], candidate['value_ids']
        if ((label and label not in ids) or (not label and values) or any(v not in ids for v in values)
                or len(set(values)) != len(values)):
            raise ValueError('Header model returned an invalid source ID')
        identity = (candidate['field'], label, tuple(values))
        if identity in seen:
            raise ValueError('Header model returned a duplicate candidate')
        seen.add(identity)
    return parsed


def valid_cache(path, key, identity, schema, sources):
    if not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
        if (saved.get('status') != 'ok' or saved.get('cache_key') != key or saved.get('identity') != identity
                or not isinstance(saved.get('response'), str) or json.loads(saved['response']) != saved.get('parsed')
                or saved.get('done_reason') == 'length' or not isinstance(saved.get('prompt_eval_count'), int)
                or saved['prompt_eval_count'] < 1 or not isinstance(saved.get('eval_count'), int) or saved['eval_count'] < 1):
            return None
        validate_candidates(validate_response(saved['parsed'], schema), sources)
        return saved
    except (OSError, ValueError, TypeError, KeyError):
        return None


def header_cache_path(folder, key):
    if not re.fullmatch(r'[0-9a-f]{64}', key):
        raise ValueError('Invalid header cache key')
    cache = Path(folder) / 'header_cache'
    short = cache / (key[:32] + '.json')
    legacy = cache / (key + '.json')
    if short.is_file():
        try:
            saved_key = json.loads(short.read_text(encoding='utf-8')).get('cache_key')
        except (OSError, ValueError, AttributeError):
            saved_key = None
        if saved_key and saved_key != key:
            raise ValueError('Header cache filename collision')
        return short
    return legacy if legacy.is_file() else short


def infer_page(page, family, staged, destination, model):
    sources = page_sources(staged)
    prompt = json.dumps({'page': page, 'survey': family, 'size': [staged['width'], staged['height']],
                         'boxes': sources}, ensure_ascii=False, separators=(',', ':'))
    if len(prompt.encode('utf-8')) > 32000:
        raise ValueError(f'Header evidence for {page} exceeds the local model input budget')
    schema = make_schema(sources)
    options = {'temperature': 0, 'seed': 42, 'num_ctx': 16384, 'num_predict': 768}
    identity = {'version': PROMPT_VERSION, 'model': model, 'system': SYSTEM, 'prompt': prompt,
                'schema': schema, 'options': options}
    key = hashlib.sha256(encoded(identity)).hexdigest()
    result = {'page': page, 'family': family, 'model': MODEL, 'model_digest': model['digest'], 'cache_key': key,
              'cache_hit': False, 'status': 'failed', 'sources': sources}
    try:
        cache_path = header_cache_path(destination, key)
        saved = valid_cache(cache_path, key, identity, schema, sources)
        if saved:
            result.update({k: saved[k] for k in ('status', 'response', 'parsed', 'prompt_eval_count', 'eval_count', 'done_reason')})
            result['cache_hit'] = True
        else:
            response = request_json('/api/chat', {'model': MODEL, 'stream': False, 'format': schema,
                'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
                'options': options, 'keep_alive': '5m'})
            content = response.get('message', {}).get('content')
            result.update(response=content, prompt_eval_count=response.get('prompt_eval_count'),
                          eval_count=response.get('eval_count'), done_reason=response.get('done_reason'))
            if not response.get('done') or response.get('done_reason') == 'length' or not isinstance(content, str):
                raise ValueError('Header model returned an incomplete response')
            if not isinstance(result['prompt_eval_count'], int) or result['prompt_eval_count'] < 1 or not isinstance(result['eval_count'], int) or result['eval_count'] < 1:
                raise ValueError('Header model returned no token counts')
            parsed = validate_candidates(validate_response(json.loads(content), schema), sources)
            result.update(status='ok', parsed=parsed)
            write_json(cache_path, {'status': 'ok', 'cache_key': key, 'identity': identity,
                                    **{k: result[k] for k in ('response', 'parsed', 'prompt_eval_count', 'eval_count', 'done_reason')}})
    except (OSError, URLError, HTTPError, ValueError, TypeError, KeyError) as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}')
    return result


def source_candidates(call, staged, reading, codes):
    sources = {s['id']: s for s in call['sources']}
    accepted, decisions = [], []
    for candidate in call.get('parsed', {}).get('candidates', []):
        if not candidate['label_id'] or not candidate['value_ids']:
            decisions.append({'candidate': candidate, 'reason': 'model_did_not_identify_source_value', 'entry': None})
            continue
        field, label = candidate['field'], sources[candidate['label_id']]
        values = [sources[i] for i in candidate['value_ids']]
        label_text = label['text']
        parts = label_parts(label_text, call.get('family', ''))
        title = field == 'SITE' and re.fullmatch(r'FROND\s+(?:LOSS|DENSITY)\s+AT\s+[A-Z]{2,8}', label_text, re.I)
        reason = 'label_field_mismatch'
        entry = None
        if title and len(values) == 1 and values[0]['id'] == label['id']:
            raw = title.group().split()[-1]
        elif parts and parts[0] == field:
            if len(values) == 1 and values[0]['id'] == label['id']:
                raw = parts[2]
            elif label['id'] not in candidate['value_ids']:
                lx, ly = center(label['bbox'])
                h = max(1, label['bbox'][3] - label['bbox'][1])
                aligned = all(abs(center(v['bbox'])[1]-ly) <= 1.2*h and center(v['bbox'])[0] > lx
                              and -.4*h <= v['bbox'][0]-label['bbox'][2] <= 8*h for v in values)
                raw = ' '.join(v['text'] for v in values) if aligned else ''
            else:
                raw = ''
        else:
            raw = ''
        if raw:
            value, why = parse_value(field, raw, label_text, codes)
            if value:
                bounds = [min(v['bbox'][0] for v in values), min(v['bbox'][1] for v in values),
                          max(v['bbox'][2] for v in values), max(v['bbox'][3] for v in values)]
                matches = [e for e in reading['entries'] if e['field'] == field and e['label_bbox'] == label['bbox']
                           and e['evidence_bbox'] == bounds and e['value'] == value]
                if matches:
                    entry = {**matches[0], 'qwen_candidate': candidate}
                    reason = 'model_and_source_agree'
                elif min(float(v.get('conf') or 0) for v in values) >= .90:
                    panels = [p for p in staged['panels'] if p['bbox'][0] <= center(label['bbox'])[0] < p['bbox'][2]
                              and p['body_top'] - 3*p['row_height'] <= center(label['bbox'])[1] < p['body_top']]
                    scope = panels[0]['bbox'] if len(panels) == 1 else [0, 0, staged['width'], staged['height']]
                    entry = {'field': field, 'value': value, 'raw': raw, 'reason': why,
                             'kind': 'table_header' if len(panels) == 1 else 'page_header',
                             'label_bbox': label['bbox'], 'evidence_bbox': bounds, 'scope_bbox': scope,
                             'qwen_candidate': candidate}
                    reason = 'model_nominated_source_header'
                else:
                    reason = 'unconfirmed_source_header'
            else:
                reason = 'invalid_source_value'
        if entry:
            accepted.append(entry)
        decisions.append({'candidate': candidate, 'reason': reason, 'entry': entry})
    return accepted, decisions
