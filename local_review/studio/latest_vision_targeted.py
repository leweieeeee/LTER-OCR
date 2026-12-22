import copy
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from ocr_pipeline import models
from ocr_pipeline.common import load_config
from ocr_pipeline.w8_rows.align import align_rows
from ocr_pipeline.w8_rows.ctc import RowRecognizer
from ocr_pipeline.w8_rows.layout import panel_columns
from ocr_runtime.four_fixes.grid_v1 import arrow_grid
from ocr_runtime.page import conservative
from ocr_runtime.page.placement import image_evidence

from .latest_vision import ROOT, digest, pages, read, write


VERSION = 'review-targeted-20261220-v1'
TRAINED = ROOT / 'models/row-reader-v3'
STOCK = Path.home() / '.paddlex/official_models/PP-OCRv6_medium_rec'
TRAINED_HASHES = {
    'inference.json': 'ae0b8027ccc36442d4325f9f0effe337fcb53bf2f789a76a58eeac07d1034585',
    'inference.pdiparams': '653386c5827f0c1d935a0dfef4a5e0c1e46c0902dee4edcd91ee8f1ce634bd56',
    'inference.yml': '498f5173c7e9822831d6f1465ecba96eb9f45a9ac8899085f7543c89a2951524',
}


def write_lines(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def model_identity():
    try:
        trained = {name: digest(TRAINED / name) for name in TRAINED_HASHES}
    except OSError as error:
        raise ValueError('The bundled row reader is missing. Restore models/row-reader-v3 from the release.') from error
    if trained != TRAINED_HASHES:
        raise ValueError('The bundled row reader changed. Restore models/row-reader-v3 from the release.')
    stock = {p.name: digest(p) for p in sorted(STOCK.glob('inference.*')) if p.is_file()}
    if not {'inference.json', 'inference.pdiparams', 'inference.yml'} <= set(stock):
        raise ValueError('The local stock reader is incomplete')
    return {'trained_epoch_3': trained, 'stock_v6': stock}


class Readers:
    def __init__(self, device='cpu'):
        if device not in ('cpu', 'gpu'):
            raise ValueError('LTER_VISION_DEVICE must be cpu or gpu')
        self.device = device
        self.stock = None
        self.row = None
        self.fallbacks = []

    def model(self, trained, device):
        os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
        from paddleocr import TextRecognition

        model = TextRecognition(model_name='PP-OCRv6_medium_rec', model_dir=str(TRAINED) if trained else str(STOCK),
                                device=device, cpu_threads=2, enable_mkldnn=False)
        models._restrict_english(model.paddlex_predictor)
        return model

    def stock_predict(self, images):
        if not images:
            return []
        try:
            if self.stock is None:
                self.stock = self.model(False, self.device)
            result = [models.result_dict(r) for r in self.stock.predict(input=images, batch_size=8)]
        except (RuntimeError, OSError, ValueError) as error:
            if self.device != 'gpu':
                raise
            self.fallbacks.append({'reader': 'stock', 'error': str(error)})
            self.stock = self.model(False, 'cpu')
            self.device = 'cpu'
            result = [models.result_dict(r) for r in self.stock.predict(input=images, batch_size=8)]
        if len(result) != len(images):
            raise ValueError('Stock reader returned a different number of crops')
        return [(str(r.get('rec_text') or '').strip(), float(r.get('rec_score') or 0)) for r in result]

    def row_predict(self, crops):
        if not crops:
            return []
        try:
            if self.row is None:
                self.row = self.row_model(self.device)
            return self.row.predict(crops)
        except (RuntimeError, OSError, ValueError) as error:
            if self.device != 'gpu':
                raise
            self.fallbacks.append({'reader': 'row', 'error': str(error)})
            self.row = self.row_model('cpu')
            self.device = 'cpu'
            return self.row.predict(crops)

    def row_model(self, device):
        wrapper = self.model(True, device)
        recognizer = RowRecognizer.__new__(RowRecognizer)
        recognizer.predictor = wrapper.paddlex_predictor
        decoder = recognizer.predictor.post_op
        recognizer.characters = getattr(decoder, '_inner', decoder).character
        return recognizer


def crop_cell(image, ink, bbox):
    x1, y1, x2, y2 = map(lambda v: int(round(v)), bbox)
    x1, y1, x2, y2 = max(0, x1+2), max(0, y1+2), min(image.shape[1], x2-2), min(image.shape[0], y2-2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = image[y1:y2, x1:x2].copy()
    mask = cv2.dilate((ink[y1:y2, x1:x2] > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    crop[mask == 0] = 255
    crop = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.copyMakeBorder(crop, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def trigger(cell, evidence):
    text = str(cell.get('text_page') or '').strip()
    if not evidence['usable']:
        return 'invalid_crop'
    if evidence['blank']:
        return 'no_visible_ink' if not text else 'page_read_without_interior_ink'
    if evidence['line_like'] and evidence['component_count'] <= 2:
        return 'line_or_arrow_only'
    if cell.get('reading_evidence', {}).get('crossing_box_ids'):
        return 'crossing_page_box'
    if not text:
        return 'visible_ink_without_page_read'
    if float(cell.get('conf_page', 0)) < .78:
        return 'low_page_confidence'
    if any(ord(ch) < 32 or ord(ch) > 126 for ch in text):
        return 'unusual_page_characters'
    return 'not_flagged'


def reread_decision(cell, reason, text, confidence):
    before = str(cell.get('text_page') or '').strip()
    before_conf = float(cell.get('conf_page') or 0)
    if not text:
        return False, 'empty_reread'
    if text == before:
        return False, 'same_text'
    if not any(ch.isalnum() or ch in '-.,/|><' for ch in text):
        return False, 'no_readable_characters'
    if not before:
        return (True, 'ink_gap_recovered') if confidence >= .55 else (False, 'reread_confidence_too_low')
    if reason == 'crossing_page_box':
        return (True, 'cleaner_local_read') if confidence >= max(.60, before_conf + .02) else (False, 'page_read_retained')
    if confidence >= max(.65, before_conf + .06):
        return True, 'higher_confidence_local_read'
    return False, 'page_read_retained'


def stock_cells(grid, image, ink, boxes, readers):
    traces, jobs = [], []
    for cell in grid['cells']:
        if cell['row'] <= grid['header_row']:
            continue
        reason = trigger(cell, image_evidence(cell, ink))
        trace = {'row': cell['row'], 'col': cell['col'], 'bbox': cell['bbox'], 'trigger': reason,
                 'before': cell.get('text_page', ''), 'before_conf': cell.get('conf_page', 0),
                 'requested': False, 'candidate': None, 'candidate_conf': None, 'accepted': False, 'decision': reason}
        traces.append(trace)
        if reason in ('crossing_page_box', 'visible_ink_without_page_read', 'low_page_confidence', 'unusual_page_characters'):
            crop = crop_cell(image, ink, cell['bbox'])
            if crop is not None:
                trace['requested'] = True
                jobs.append((cell, crop, trace))
    jobs.sort(key=lambda j: j[1].shape[1] / j[1].shape[0])
    for start in range(0, len(jobs), 32):
        batch = jobs[start:start+32]
        results = readers.stock_predict([j[1] for j in batch])
        for (cell, _, trace), (text, confidence) in zip(batch, results, strict=True):
            accepted, decision = reread_decision(cell, trace['trigger'], text, confidence)
            trace.update(candidate=text, candidate_conf=confidence, accepted=accepted, decision=decision)
            cell.update(text_cell=text, conf_cell=confidence, reocr_attempted=True)
    cells = {(c['row'], c['col']): c for c in grid['cells']}
    for trace in traces:
        cell = cells[trace['row'], trace['col']]
        previous = {k: trace[k] for k in ('accepted', 'decision')}
        role = conservative.header_role(grid, trace['col'])
        accepted, decision, evidence = conservative.choose(trace, role, ink, boxes, cell)
        trace.update(previous_accepted=previous['accepted'], previous_decision=previous['decision'],
                     accepted=accepted, decision=decision, selection_evidence=evidence)
        before = str(cell.get('text_page') or '')
        cell.update(text=before, conf=float(cell.get('conf_page') or 0), source='page_ocr' if before else 'none')
        if accepted:
            cell.update(text=trace['candidate'], conf=trace['candidate_conf'], source='cell_reocr')
        cell.setdefault('reading_evidence', {})['reread'] = {k: trace.get(k) for k in (
            'trigger', 'requested', 'candidate', 'candidate_conf', 'accepted', 'decision',
            'previous_accepted', 'previous_decision', 'selection_evidence')}
    return traces


def unresolved(trace):
    if not trace['requested'] or trace['accepted']:
        return None
    before = str(trace.get('before') or '').strip()
    candidate = str(trace.get('candidate') or '').strip()
    confidence = float(trace.get('before_conf') or 0)
    reason = trace['trigger']
    if reason == 'visible_ink_without_page_read' and not before:
        return 'visible_gap_after_cell_read'
    if reason == 'crossing_page_box' and (not before or confidence < .65 or candidate != before):
        return 'crossing_after_cell_read'
    if reason in ('low_page_confidence', 'unusual_page_characters') and confidence < .55 and candidate != before:
        return 'uncertain_after_cell_read'
    return None


def row_targets(grid, traces):
    panels = panel_columns(grid)
    by_column = {c: p for p, columns in enumerate(panels) for c in columns}
    cells = {(c['row'], c['col']): c for c in grid['cells']}
    grouped, skipped, targets = defaultdict(list), [], []
    for trace in traces:
        row, col = trace['row'], trace['col']
        reason = unresolved(trace)
        if reason and col in by_column:
            grouped[row, by_column[col]].append({'row': row, 'col': col, 'reason': reason})
        elif reason:
            skipped.append({'row': row, 'col': col, 'reason': 'outside_detected_panels'})
    for (row, panel), flags in sorted(grouped.items()):
        cols = panels[panel]
        x1, x2 = grid['col_bounds'][cols[0]][0], grid['col_bounds'][cols[-1]][1]
        y1, y2 = grid['row_bounds'][row]
        flagged = {f['col'] for f in flags}
        neighbors = [col for col in cols if col not in flagged and str(cells.get((row, col), {}).get('text_page') or '').strip()]
        reason = ('narrow_context' if (x2-x1)/max(1, y2-y1) < 3 else
                  'no_other_page_reading_in_row' if not neighbors else None)
        if reason:
            skipped.extend(dict(f, skip_reason=reason) for f in flags)
        else:
            targets.append({'row': row, 'panel': panel, 'columns': cols, 'bounds': [x1, y1, x2, y2], 'flags': flags})
    return targets, skipped


def row_crop(image, target):
    x1, y1, x2, y2 = target['bounds']
    x1, x2 = max(0, round(x1)), min(image.shape[1], round(x2))
    y1, y2 = max(0, round(y1)-3), min(image.shape[0], round(y2)+3)
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Invalid wide row crop')
    return {'row': target['row'], 'panel': target['panel'], 'columns': target['columns'],
            'x1': x1, 'x2': x2, 'y1': y1, 'y2': y2, 'image': image[y1:y2, x1:x2].copy()}


def text_shape(text):
    import re

    text = str(text or '').strip()
    for name, pattern in (('dash', r'[-–—]+'), ('digits', r'\d+'), ('decimal', r'\d+[.,]\d+'),
                          ('range', r'\d+\s*[-/xX]\s*\d+'), ('parentheses', r'\d*\s*\(\s*\d+\s*\)'),
                          ('letter', r'[A-Za-z]'), ('letters', r'[A-Za-z]{2,8}'), ('mixed', r'[A-Za-z0-9]+')):
        if re.fullmatch(pattern, text):
            return name
    return 'other' if text else 'empty'


def profile_for(grid, col):
    import re

    header = ' '.join(str(c.get('text') or '') for c in grid['cells'] if c['col'] == col and c['row'] <= grid['header_row'])
    role = conservative.header_role(grid, col)
    if role == 'text' and re.search(r'\bCODE\b|SP[_ ]?CODE', header, re.I):
        role = 'code'
    values = [str(c.get('text_page') or '').strip() for c in grid['cells']
              if c['col'] == col and c['row'] > grid['header_row'] and str(c.get('text_page') or '').strip()]
    shapes = Counter(text_shape(v) for v in values)
    if role == 'unknown' and len(values) >= 3:
        if sum(shapes[k] for k in ('digits', 'decimal', 'range', 'parentheses')) >= .80*len(values):
            role = 'number'
        elif sum(bool(conservative.valid_text(v, 'side')) for v in values) >= .80*len(values):
            role = 'side'
    return {'role': role, 'header': header, 'observations': len(values), 'shapes': dict(shapes)}


def dash_shape(ink, bbox):
    x1, y1, x2, y2 = map(lambda v: int(round(v)), bbox)
    h, w = ink.shape
    left, top, right, bottom = max(0, x1+3), max(0, y1+3), min(w, x2-3), min(h, y2-3)
    if right <= left or bottom <= top:
        return False
    ys, xs = np.nonzero(ink[top:bottom, left:right] > 0)
    if len(xs) < 5:
        return False
    width, height = int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)
    return bool(width >= 2.5*height and height <= .30*max(1, y2-y1) and width <= .70*max(1, x2-x1)
                and .2 <= (ys.mean()+top-y1)/max(1, y2-y1) <= .8)


def choose_row(candidate, cell, arrow, profile, ink):
    import re

    before, text = str(cell.get('text') or '').strip(), str(candidate.get('row_candidate') or '').strip()
    role, form, counts = profile['role'], text_shape(text), profile['shapes']
    evidence = {'profile': profile, 'before': before, 'candidate_shape': form, 'dash_shaped_ink': None, 'crossing_stroke': None}
    if candidate['status'] != 'read' or not text:
        return False, 'no_usable_row_reading', evidence
    if arrow.get('filled_by') or arrow.get('unresolved_arrow') or str(arrow.get('text') or '').strip() != before:
        return False, 'arrow_or_link_retained', evidence
    if text == before:
        return False, 'same_text', evidence
    if before and (conservative.valid_text(before, role) or any(c.isdigit() for c in before) or text_shape(before) == 'dash'):
        return False, 'existing_reading_retained', evidence
    compatible = form == 'dash' or (role == 'code' and bool(re.fullmatch(r'[A-Z][A-Z0-9]{1,7}', text)))
    if role not in ('unknown', 'code') and conservative.valid_text(text, role):
        compatible = not (role == 'number' and form in ('range', 'parentheses') and counts.get(form, 0) < 2
                          or role == 'identifier' and form == 'letter' and counts.get('letter', 0) < 2
                          or role == 'text' and len(conservative.letters_and_digits(text)) < 2 and counts.get('letter', 0) < 2)
    if not compatible:
        return False, 'row_reading_does_not_fit_column', evidence
    image = image_evidence(cell, ink)
    if not image['usable'] or image['blank'] or image['line_like']:
        return False, 'insufficient_cell_ink', evidence
    evidence['crossing_stroke'] = conservative.crossing_stroke(ink, cell['bbox'])
    if evidence['crossing_stroke']:
        return False, 'stroke_crosses_row_boundary', evidence
    evidence['dash_shaped_ink'] = dash_shape(ink, cell['bbox'])
    if form == 'dash' and not evidence['dash_shaped_ink']:
        return False, 'dash_without_matching_ink', evidence
    if form != 'dash' and evidence['dash_shaped_ink']:
        return False, 'number_or_text_on_dash_shaped_ink', evidence
    chars = [c for c in candidate.get('characters', []) if not str(c.get('char') or '').isspace()]
    if not chars:
        return False, 'missing_character_locations', evidence
    left, _, right, _ = cell['bbox']
    for char in chars:
        width = max(1, char['x2']-char['x1'])
        if max(0, min(right, char['x2'])-max(left, char['x1']))/width < .70:
            return False, 'row_character_crosses_column', evidence
    confidence = float(candidate.get('candidate_conf') or 0)
    minimum = min(float(c.get('confidence') or 0) for c in chars)
    evidence.update(confidence=confidence, minimum_character_confidence=minimum)
    threshold = .90 if form == 'dash' else .80 if len(chars) == 1 else .75
    if confidence < threshold or minimum < .60:
        return False, 'row_confidence_too_low', evidence
    return True, 'flagged_row_reading_selected', evidence


def reread_rows(grid, arrows, image, ink, traces, readers):
    targets, skipped = row_targets(grid, traces)
    crops = [row_crop(image, t) for t in targets]
    predictions = readers.row_predict(crops)
    aligned, alignment = align_rows(predictions, crops, grid, ink)
    cells = {(c['row'], c['col']): c for c in grid['cells']}
    arrow_cells = {(c['row'], c['col']): c for c in arrows['cells']}
    profiles = {col: profile_for(grid, col) for col in range(grid['n_cols'])}
    decisions = []
    for target in targets:
        for flag in target['flags']:
            key = flag['row'], flag['col']
            reading = aligned.get(key, {})
            text = reading.get('text')
            chars = reading.get('characters', [])
            status = 'read' if text else 'empty'
            if text and key[1] == target['columns'][0] and text == str(key[0]-grid['header_row']):
                nonspace = [c for c in chars if not c['char'].isspace()]
                a, b = grid['col_bounds'][key[1]]
                if nonspace and all(c['x'] < a + .4*(b-a) for c in nonspace):
                    status = 'possible_printed_index'
            candidate = {**flag, 'row_candidate': text, 'candidate_conf': reading.get('confidence'),
                         'characters': chars, 'status': status, 'panel': target['panel']}
            cell = cells[key]
            accepted, decision, evidence = choose_row(candidate, cell, arrow_cells[key], profiles[key[1]], ink)
            record = {**candidate, 'reader': 'trained_epoch_3', 'accepted': accepted, 'decision': decision,
                      'selection_evidence': evidence}
            decisions.append(record)
            cell.update(text_row=text or '', conf_row=reading.get('confidence') or 0, row_attempted=True,
                        row_reader='trained_epoch_3', row_characters=chars)
            cell.setdefault('reading_evidence', {})['row_reread'] = {k: record.get(k) for k in (
                'reader', 'reason', 'status', 'row_candidate', 'candidate_conf', 'accepted', 'decision', 'selection_evidence')}
            if accepted:
                cell.update(text=text, conf=reading['confidence'], source='row_ctc')
    return {'targets': targets, 'skipped': skipped, 'decisions': decisions, 'alignment': alignment}


def prepare_targeted(run: Path, family: str):
    run = Path(run)
    prepared = run / 'latest_w8_prepared'
    output = run / 'latest_w8_readings'
    device = os.environ.get('LTER_VISION_DEVICE', 'cpu')
    identity = {'version': VERSION, 'family': family, 'device': device,
                'prepared_receipt_sha256': digest(prepared / 'receipt.json'),
                'prepared_grid_sha256': {str(p.relative_to(prepared)): digest(p) for p in sorted(prepared.glob('page_*/table_*/grid.json'))},
                'code_sha256': {p.name: digest(p) for p in (Path(__file__), Path(conservative.__file__),
                                                          ROOT / 'ocr_pipeline/w8_rows/align.py',
                                                          ROOT / 'ocr_pipeline/w8_rows/ctc.py')},
                'model_sha256': model_identity()}
    receipt = output / 'receipt.json'
    if receipt.is_file():
        saved = read(receipt)
        if saved.get('identity') != identity or any(digest(output / p) != h for p, h in saved['output_sha256'].items()):
            raise ValueError('Targeted readings no longer match their inputs')
        return output
    if output.exists():
        raise FileExistsError('Incomplete targeted readings exist')
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
    cv2.setNumThreads(1)
    cfg = dict(load_config(), survey_type=family)
    readers, counts = Readers(device), Counter()
    with tempfile.TemporaryDirectory(prefix='w8-read-', dir=run) as temporary:
        staging = Path(temporary) / 'view'
        staging.mkdir()
        for page in pages(prepared):
            for table in sorted(page.glob('table_*')):
                image = cv2.imread(str(table / 'table.png'))
                ink = cv2.imread(str(table / 'ink.png'), cv2.IMREAD_GRAYSCALE)
                if image is None or ink is None:
                    raise ValueError('Prepared table image or ink mask is unavailable')
                grid = read(table / 'grid.json')
                boxes = read(table / 'ocr.json')['boxes']
                traces = stock_cells(grid, image, ink, boxes, readers)
                preliminary, _ = arrow_grid(grid, image, ink, cfg)
                row_trace = reread_rows(grid, preliminary, image, ink, traces, readers)
                arrows, links = arrow_grid(grid, image, ink, cfg)
                folder = staging / page.name / table.name
                folder.mkdir(parents=True)
                for name, value in (('grid.json', grid), ('grid_arrows.json', arrows), ('arrows.json', links),
                                    ('stock_rereads.json', traces), ('row_rereads.json', row_trace)):
                    write(folder / name, value)
                counts.update(pages=0, tables=1, stock_requested=sum(t['requested'] for t in traces),
                              stock_accepted=sum(t['accepted'] for t in traces), row_targets=len(row_trace['targets']),
                              row_candidates=len(row_trace['decisions']), row_accepted=sum(t['accepted'] for t in row_trace['decisions']))
        counts['pages'] = len(pages(prepared))
        outputs = {str(p.relative_to(staging)): digest(p) for p in staging.rglob('*') if p.is_file()}
        write(staging / 'receipt.json', {'status': 'complete', 'identity': identity, 'output_sha256': outputs,
                                         'counts': dict(counts), 'device_fallbacks': readers.fallbacks,
                                         'reference_data_read': False})
        staging.rename(output)
    return output
