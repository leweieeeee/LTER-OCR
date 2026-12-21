import hashlib

import os

from pathlib import Path

from . import models

VIEWS = ('original_pad6', 'clahe_pad6', 'upscale_150')


MODEL_NAME = 'PP-OCRv6_medium_rec'


def pixel_hash(image):
    digest = hashlib.sha256(str((image.shape, str(image.dtype))).encode('ascii'))
    digest.update(image.tobytes())
    return digest.hexdigest()


def stock_recognizer(model_name=MODEL_NAME):
    if model_name not in (MODEL_NAME, 'PP-OCRv4_server_rec_doc'):
        raise ValueError('Only the two installed stock recognizers are supported.')
    model_dir = Path.home() / '.paddlex' / 'official_models' / model_name
    if not (model_dir / 'inference.yml').is_file():
        raise FileNotFoundError(f'Stock local recognizer is missing: {model_dir}')
    artifacts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model_dir.glob('inference.*') if p.is_file()}
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
    from paddleocr import TextRecognition

    model = TextRecognition(model_name=model_name, model_dir=str(model_dir), device='cpu',
                            enable_mkldnn=False, cpu_threads=2)
    models._restrict_english(model.paddlex_predictor)

    def recognize(images):
        results = [models.result_dict(item) for item in model.predict(input=images, batch_size=8)]
        if len(results) != len(images):
            raise RuntimeError('Stock recognition did not return one result per crop.')
        return [{'text': str(item.get('rec_text') or ''), 'confidence': float(item.get('rec_score') or 0)}
                for item in results]

    return recognize, {'name': model_name, 'device': 'cpu',
                       'artifacts_sha256': artifacts, 'english_decoder': True}

