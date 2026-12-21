from functools import lru_cache
from itertools import combinations
from statistics import median

from ocr_pipeline.common import load_json, page_dirs, table_dirs
from ocr_runtime.page import overlap_policy_v1


@lru_cache(maxsize=1)
def overlap_policy():
    return overlap_policy_v1


def page_box(box, offset):
    return [box[i] + offset[i % 2] for i in range(4)]


def table_geometry(table):
    grid_path, crop_path = table / 'grid_arrows.json', table / 'crop.json'
    if not grid_path.is_file() or not crop_path.is_file() or not (table / 'ink.png').is_file():
        return None
    grid, crop = load_json(grid_path), load_json(crop_path)
    rows, cols = grid.get('row_bounds', []), grid.get('col_bounds', [])
    header = grid.get('header_row', 0)
    if not rows or not cols or not 0 <= header < len(rows) - 1:
        return None
    offset = crop.get('offset', crop['bbox'][:2])
    heights = [b - a for a, b in rows[header + 1:] if b > a]
    if not heights:
        return None
    cells, ids = [], set()
    for cell in grid.get('cells', []):
        if cell['row'] <= header:
            continue
        cells.append(page_box(cell['bbox'], offset))
        ids.update(cell.get('reading_evidence', {}).get('page_box_ids', []))
    physical_path = table / 'physical_cells.jsonl'
    if physical_path.is_file():
        ids.clear()
        import json
        with physical_path.open(encoding='utf-8') as stream:
            for line in stream:
                cell = json.loads(line)
                ids.update(cell.get('read_evidence', {}).get('page_box_ids', []))
    return {'name': table.name, 'bbox': crop['bbox'], 'extent': page_box(
        [cols[0][0], rows[0][0], cols[-1][1], rows[-1][1]], offset),
        'height': median(heights), 'cells': cells, 'ids': ids, 'path': table, 'offset': offset}


def select_overlaps(view):
    policy = overlap_policy()
    dropped, audit = set(), []
    for page in page_dirs(view):
        boxes_path = page / 'page_ocr.json'
        if not boxes_path.is_file():
            continue
        boxes = [box['bbox'] for box in load_json(boxes_path).get('boxes', [])]
        tables = [g for table in table_dirs(page) if (g := table_geometry(table)) is not None]
        pairs = []
        for a, b in combinations(tables, 2):
            if any(i < 0 or i >= len(boxes) for i in a['ids'] | b['ids']):
                raise ValueError('Overlap evidence references an unknown page OCR box')
            pair = policy.compare(a, b, boxes)
            if pair is None:
                continue
            if pair['drop']:
                index = pair['tables'].index(pair['drop'])
                if pair['exclusive_ink'][index]['pixels']:
                    pair.update(proposed_drop=pair['drop'], proposed_keep=pair['keep'], drop=None, keep=None,
                                reason='distinct_ink_outside_retained_grid')
            pairs.append(pair)
        drop = {p['drop'] for p in pairs if p['drop']}
        keep = {p['keep'] for p in pairs if p['keep']}
        if drop & keep:
            raise ValueError('Conflicting table overlap decisions')
        dropped.update((page.name, name) for name in drop)
        if pairs:
            audit.append({'page': page.name, 'pairs': pairs, 'dropped': sorted(drop)})
    return dropped, audit
