import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from ocr_pipeline import models
from ocr_pipeline.common import load_config
from ocr_pipeline.stages import s01_render, s02_orient, s03_layout, s04_crop, s05_cells, s07_grid, s07_supported_edges, s08_arrows
from ocr_runtime.page.placement import local_boxes, place


VERSION = 'review-vision-20261220-v1'
ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def progress(status, message, stage):
    if status is not None:
        write(status, {'status': 'running', 'message': message, 'stage': stage})


def pages(run):
    return sorted((p for p in Path(run).glob('page_*') if p.is_dir() and p.name[5:].isdigit()),
                  key=lambda p: int(p.name[5:]))


def full_page_read(image, cfg):
    from paddleocr import PaddleOCR

    o = cfg['ocr']
    device = os.environ.get('LTER_VISION_DEVICE', 'cpu')
    kwargs = dict(lang='en', device=device, cpu_threads=2, enable_mkldnn=False,
                  use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                  text_det_limit_side_len=o['text_det_limit_side_len'], text_det_limit_type=o['text_det_limit_type'])
    cache = getattr(full_page_read, '_models', {})
    if device not in cache:
        model = PaddleOCR(**kwargs)
        models._restrict_english(model.paddlex_pipeline.text_rec_model)
        cache[device] = model
        full_page_read._models = cache
    result = list(cache[device].predict(image))
    if len(result) != 1:
        raise ValueError('Full-page OCR did not return one page')
    data = models.result_dict(result[0])
    boxes = []
    for text, conf, poly in zip(data['rec_texts'], data['rec_scores'], data['rec_polys'], strict=True):
        points = [[float(x), float(y)] for x, y in poly]
        boxes.append({'text': str(text), 'conf': float(conf), 'poly': points,
                      'bbox': [min(p[0] for p in points), min(p[1] for p in points),
                               max(p[0] for p in points), max(p[1] for p in points)]})
    return boxes


def fresh_inputs(pdf, destination, cfg, status):
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
    progress(status, 'Rendering PDF pages', 'render')
    s01_render.run(pdf, destination, cfg)
    progress(status, 'Straightening PDF pages', 'orient')
    s02_orient.run(destination, cfg)
    for page in pages(destination):
        progress(status, f'Reading {page.name} in full', 'ocr')
        image = cv2.imread(str(page / 'page.png'))
        write(page / 'page_ocr.json', {'boxes': full_page_read(image, cfg)})
    progress(status, 'Detecting table regions', 'layout')
    s03_layout.run(destination, cfg)
    s04_crop.run(destination, cfg)
    progress(status, 'Detecting table cells', 'cells')
    s05_cells.run(destination, cfg)


def code_binding():
    from .latest_pipeline import implementation_sha256

    return {'runtime_sha256': implementation_sha256()}
