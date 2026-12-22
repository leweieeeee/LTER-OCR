import argparse
import importlib
import sys
from pathlib import Path

from local_review.studio.intake import MODEL_NAMES, HEADER_MODEL, check_models, local_metadata_available
from local_review.studio.latest_vision_targeted import model_identity


def download_models():
    from paddleocr import (DocImgOrientationClassification, LayoutDetection, TableCellsDetection,
                           TextDetection, TextRecognition)

    constructors = (DocImgOrientationClassification, LayoutDetection, TableCellsDetection,
                    TextDetection, TextRecognition, TextRecognition)
    for name, constructor in zip(MODEL_NAMES, constructors, strict=True):
        print(f'Preparing {name}', flush=True)
        constructor(model_name=name, device='cpu', enable_mkldnn=False, cpu_threads=2)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true')
    group.add_argument('--download', action='store_true')
    parser.add_argument('--check-ollama', action='store_true')
    args = parser.parse_args()
    try:
        for name in ('numpy', 'pandas', 'cv2', 'pymupdf', 'yaml', 'paddle', 'paddleocr', 'paddlex', 'openpyxl'):
            importlib.import_module(name)
        if args.download:
            download_models()
        check_models()
        model_identity()
        print('Python dependencies and bundled and stock OCR models are ready.')
        if args.check_ollama:
            if not local_metadata_available(HEADER_MODEL):
                raise ValueError('Start local Ollama and install qwen2.5:7b.')
            print('Local qwen2.5:7b is available.')
    except (ImportError, OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == '__main__':
    main()
