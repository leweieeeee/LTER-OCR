import json
import math
from pathlib import Path


DEFAULT_CASES_DIR = Path(__file__).resolve().parent / 'data/difficult_cases'
SCHEMA_VERSION = 1


def read_registry(root=DEFAULT_CASES_DIR):
    path = Path(root) / 'cases.json'
    if not path.is_file():
        return {'schema_version': SCHEMA_VERSION, 'revision': 0, 'cases': [], 'history': []}
    value = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(value, dict) or value.get('schema_version') != SCHEMA_VERSION
            or type(value.get('revision')) is not int or value['revision'] < 0
            or not isinstance(value.get('cases'), list) or not isinstance(value.get('history'), list)):
        raise ValueError('The difficult-case registry is invalid')
    return value


def load_cases(root=DEFAULT_CASES_DIR, include_inactive=False):
    cases = read_registry(root)['cases']
    return cases if include_inactive else [case for case in cases if case.get('status') == 'active']


def normalized_box(box, page_size):
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or not isinstance(page_size, (list, tuple)) or len(page_size) != 2):
        return None
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
           for value in [*box, *page_size]):
        return None
    width, height = page_size
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    return [x1 / width, y1 / height, x2 / width, y2 / height]


def compatible_transforms(first, second, first_size, second_size):
    a, b = first.get('raw_to_page'), second.get('raw_to_page')
    if not isinstance(a, list) or not isinstance(b, list) or len(a) < 2 or len(b) < 2:
        return False
    for row in range(2):
        if not isinstance(a[row], list) or not isinstance(b[row], list) or min(len(a[row]), len(b[row])) < 3:
            return False
        values = [*a[row][:3], *b[row][:3]]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in values):
            return False
        if any(abs(a[row][col] - b[row][col]) > .005 for col in range(2)):
            return False
        if abs(a[row][2] / first_size[row] - b[row][2] / second_size[row]) > .002:
            return False
    return True


def same_frame(case, page_size, page_image_sha256=None, orientation=None):
    original_size = case.get('page_size')
    if (not isinstance(page_size, (list, tuple)) or len(page_size) != 2
            or not isinstance(original_size, (list, tuple)) or len(original_size) != 2
            or normalized_box([0, 0, *page_size], page_size) is None
            or normalized_box([0, 0, *original_size], original_size) is None):
        return False
    old_hash = case.get('page_image_sha256')
    old_orientation = case.get('orientation')
    old_ratio = original_size[0] / original_size[1]
    new_ratio = page_size[0] / page_size[1]
    if abs(old_ratio / new_ratio - 1) > .005:
        return False
    if isinstance(old_orientation, dict) and isinstance(orientation, dict):
        if old_orientation.get('right_angle') != orientation.get('right_angle'):
            return False
        old_skew, new_skew = old_orientation.get('skew_deg'), orientation.get('skew_deg')
        if isinstance(old_skew, (int, float)) and isinstance(new_skew, (int, float)) and abs(old_skew - new_skew) > .25:
            return False
    if old_hash and page_image_sha256 and old_hash == page_image_sha256:
        return True
    if isinstance(old_orientation, dict) and isinstance(orientation, dict):
        return (old_orientation.get('right_angle') is not None and orientation.get('right_angle') is not None
                and old_orientation.get('skew_deg') is not None and orientation.get('skew_deg') is not None
                and compatible_transforms(old_orientation, orientation, original_size, page_size))
    if old_hash and page_image_sha256:
        return False
    return list(original_size) == list(page_size)


def same_box(first, second):
    if not first or not second or len(first) != 4 or len(second) != 4:
        return False
    ax, ay, bx, by = first
    cx, cy, dx, dy = second
    if bx <= ax or by <= ay or dx <= cx or dy <= cy:
        return False
    overlap = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    union = (bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - overlap
    return (union > 0 and overlap / union >= .92
            and max(abs(ax - cx), abs(bx - dx)) <= .1 * min(bx - ax, dx - cx)
            and max(abs(ay - cy), abs(by - dy)) <= .1 * min(by - ay, dy - cy))


def match_cases(cases, pdf_sha256, page, box, page_size, kind=None, *, page_image_sha256=None, orientation=None):
    normalized = normalized_box(box, page_size)
    if normalized is None:
        return []
    return [case for case in cases
            if case.get('status') == 'active' and case.get('pdf_sha256') == pdf_sha256
            and case.get('page') == page and (kind is None or case.get('kind') == kind)
            and same_frame(case, page_size, page_image_sha256, orientation)
            and same_box(case.get('normalized_box'), normalized)]
