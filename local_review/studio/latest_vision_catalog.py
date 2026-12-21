import hashlib
import tempfile
import time
from pathlib import Path

from . import latest_vision as vision
from .survey_catalog import FAMILIES, INVENTORY, detect_family

VERSION = 'review-vision-catalog-20261220-v1'


def selector_identity():
    value = hashlib.sha256()
    for path in (Path(__file__).resolve(), Path(__file__).with_name('survey_catalog.py'), INVENTORY):
        value.update(path.name.encode('utf-8'))
        value.update(path.read_bytes())
    return {'version': VERSION, 'sha256': value.hexdigest()}


def build_catalog_grids(run, cfg, status, family):
    if family not in FAMILIES:
        raise ValueError('The survey type is not supported for grid reconstruction.')
    cfg = {**cfg, 'survey_type': family}
    counts = []
    for page in vision.pages(run):
        page_boxes = vision.read(page / 'page_ocr.json')['boxes']
        for table in sorted(page.glob('table_*')):
            vision.progress(status, f'Reconstructing {page.name} {table.name}', 'grid')
            crop = vision.read(table / 'crop.json')
            image = vision.cv2.imread(str(table / 'table.png'))
            cells = vision.read(table / 'cells.json')['cells']
            boxes = vision.local_boxes(page_boxes, crop['bbox'])
            x1, y1, x2, y2 = crop['bbox']
            full = [b for b in boxes if 0 <= b['bbox'][0] < b['bbox'][2] <= x2-x1
                    and 0 <= b['bbox'][1] < b['bbox'][3] <= y2-y1]
            trace = {}

            def transform(*args):
                return vision.s07_supported_edges.transform_geometry(*args, trace=trace)

            grid = vision.s07_grid.improved_grid(image, cells, full, cfg, table, allow_reocr=False,
                                                 geometry_transform=transform)
            if not grid.get('row_bounds') or not grid.get('col_bounds') or not grid.get('cells'):
                raise ValueError(f'No usable grid for {page.name} {table.name}')
            ink = vision.cv2.imread(str(table / 'ink.png'), vision.cv2.IMREAD_GRAYSCALE)
            placement = vision.place(grid, boxes, crop['bbox'], ink)
            vision.write(table / 'ocr.json', {'boxes': boxes, 'scope': 'full_page_stock_localized'})
            vision.write(table / 'page_placement.json', placement)
            vision.write(table / 'geometry_trace.json', trace)
            vision.write(table / 'grid.json', grid)
            counts.append({'page': page.name, 'table': table.name, 'rows': grid['n_rows'], 'columns': grid['n_cols']})
    if not counts:
        raise ValueError('No supported table regions were detected.')
    vision.progress(status, 'Checking detected arrows and repeated values', 'arrows')
    vision.s08_arrows.run(run, cfg)
    return counts


def prepare_catalog_vision(pdf, run, status=None, source=None):
    pdf, run = Path(pdf).resolve(), Path(run).resolve()
    if source is not None:
        raise ValueError('Only fresh PDF processing is supported.')
    receipt_path = run / 'vision_receipt.json'
    expected = {'version': vision.VERSION, 'pdf_sha256': vision.digest(pdf), 'code_sha256': vision.code_binding(),
                'source': None}
    if receipt_path.is_file():
        receipt = vision.read(receipt_path)
        if (any(receipt.get(k) != v for k, v in expected.items()) or receipt.get('catalog_selector') != selector_identity()
                or any(vision.digest(run / name) != sha for name, sha in receipt['output_sha256'].items())):
            raise ValueError('The saved vision result changed. Use a new review data folder.')
        return run
    if run.exists() and any(p.name != 'pdf_identity.json' for p in run.iterdir()):
        raise FileExistsError(f'Incomplete vision output exists: {run}')
    run.parent.mkdir(parents=True, exist_ok=True)
    cfg = vision.load_config()
    vision.cv2.setNumThreads(1)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='vision-', dir=run.parent) as temporary:
        staging = Path(temporary) / 'run'
        staging.mkdir()
        vision.fresh_inputs(pdf, staging, cfg, status)
        vision.progress(status, 'Identifying survey before reconstructing the table', 'identify')
        family = detect_family(staging, expected['pdf_sha256'])
        counts = build_catalog_grids(staging, cfg, status, family)
        outputs = {str(p.relative_to(staging)): vision.digest(p) for p in staging.rglob('*') if p.is_file()}
        vision.write(staging / 'vision_receipt.json', {**expected, 'status': 'complete', 'source_kind':
                     'fresh_stock_vision', 'tables': counts,
                     'output_sha256': outputs, 'reference_data_read': False, 'seconds': time.perf_counter()-start,
                     'catalog_selector': selector_identity(), 'geometry_family': family})
        if run.exists():
            for path in staging.iterdir():
                if path.name != 'vision_receipt.json':
                    path.replace(run / path.name)
            (staging / 'vision_receipt.json').replace(receipt_path)
        else:
            staging.replace(run)
    return run
