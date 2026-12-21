from pathlib import Path

import numpy as np

from .common import ROOT

_cache = {}


def _get(key, factory):
    if key not in _cache:
        _cache[key] = factory()
    return _cache[key]


def layout_model(cfg):
    from paddleocr import LayoutDetection

    name = cfg["layout"]["model_name"]
    return _get(("layout", name), lambda: LayoutDetection(model_name=name, enable_mkldnn=False))


def cell_model(cfg):
    from paddleocr import TableCellsDetection

    name = cfg["cells"]["model_name"]
    return _get(("cells", name), lambda: TableCellsDetection(model_name=name, enable_mkldnn=False))


def orientation_model(cfg):
    from paddleocr import DocImgOrientationClassification

    name = cfg["orientation"]["model_name"]
    return _get(("ori", name), lambda: DocImgOrientationClassification(model_name=name, enable_mkldnn=False))


def rec_model_dir(cfg):
    """Fine-tuned recognition directory, or None to keep the stock model."""
    raw = (cfg.get("ocr") or {}).get("rec_model_dir")
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    if not ((path / "inference.yml").exists() or (path / "inference.json").exists()):
        raise ValueError(f"Configured recognition export is invalid: {path}")
    return str(path)


class _EnglishDecoder:
    """CTC decode of the same model, with every non-ASCII class removed from the argmax."""

    def __init__(self, inner):
        self._inner = inner
        blocked = []
        for i, ch in enumerate(inner.character):
            if i == 0:
                continue
            text = ch if isinstance(ch, str) else str(ch)
            if not text or any(ord(c) < 32 or ord(c) > 126 for c in text):
                blocked.append(i)
        self._blocked = np.asarray(blocked, dtype=np.int64)

    def __call__(self, pred, *args, **kwargs):
        if len(self._blocked) == 0:
            return self._inner(pred, *args, **kwargs)
        parts = list(pred)
        logits = np.array(parts[0], copy=True)
        fill = np.finfo(logits.dtype).min if np.issubdtype(logits.dtype, np.floating) else -10**9
        logits[..., self._blocked] = fill
        parts[0] = logits
        return self._inner(parts, *args, **kwargs)


def _restrict_english(predictor):
    post = getattr(predictor, "post_op", None)
    if post is None:
        raise RuntimeError("text recognizer has no CTC decoder to restrict to English")
    if not isinstance(post, _EnglishDecoder):
        predictor.post_op = _EnglishDecoder(post)


def _english(cfg):
    return str((cfg.get("ocr") or {}).get("lang", "en")).lower() == "en"


def recognition_model(cfg):
    from paddleocr import TextRecognition

    o = cfg["ocr"]
    name = o.get("rec_model_name", "PP-OCRv6_medium_rec")
    model_dir = rec_model_dir(cfg)

    def build():
        model = TextRecognition(model_name=name, model_dir=model_dir, enable_mkldnn=False)
        if _english(cfg):
            _restrict_english(model.paddlex_predictor)
        return model

    return _get(("rec", name, model_dir, _english(cfg)), build)


def ocr_model(cfg):
    from paddleocr import PaddleOCR

    o = cfg["ocr"]
    model_dir = rec_model_dir(cfg)
    # lang selects the model. For "en" that is still PP-OCRv6, so model names are left
    # unset unless a fine-tuned export is in use. The decoder mask is what drops Chinese.
    kwargs = dict(
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_det_limit_side_len=o["text_det_limit_side_len"],
        text_det_limit_type=o["text_det_limit_type"],
    )
    if model_dir:
        kwargs["text_detection_model_name"] = "PP-OCRv6_medium_det"
        kwargs["text_recognition_model_name"] = o.get("rec_model_name", "PP-OCRv6_medium_rec")
        kwargs["text_recognition_model_dir"] = model_dir
    else:
        kwargs["lang"] = o["lang"]

    def build():
        model = PaddleOCR(**kwargs)
        if _english(cfg):
            _restrict_english(model.paddlex_pipeline.text_rec_model)
        return model

    return _get(
        ("ocr", o["lang"], o["text_det_limit_side_len"], o["text_det_limit_type"], model_dir, _english(cfg)),
        build,
    )


def result_dict(res):
    """Plain dict of a Paddle result object (the same content save_to_json writes)."""
    j = res.json
    return j.get("res", j)

