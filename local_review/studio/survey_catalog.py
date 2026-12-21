import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

PROFILE_DIR = Path(__file__).resolve().parent / 'profiles'
INVENTORY = PROFILE_DIR / 'catalog.json'
FAMILIES = (
    'BCE_COMMUNITY', 'BENTHIC_CRYPTIC_FISH', 'BENTHIC_FISH', 'BENTHIC_KELP', 'BENTHIC_QUADS',
    'BENTHIC_SWATH', 'BENTHIC_UPC', 'BRUSH_INVERTEBRATES', 'CRYPTIC_FISH', 'DETRITUS', 'FISH',
    'FROND_DENSITY', 'FROND_LOSS', 'KELP', 'QUAD', 'SWATH', 'UPC', 'URCHIN',
)
TITLES = {
    'BCE_COMMUNITY': r'FISH SWATH KELP URCHIN|ROCK CIRCLE EXPERIMENT',
    'BRUSH_INVERTEBRATES': r'INVERTEBRATE RECRUITMENT',
    'CRYPTIC_FISH': r'CRYPTIC FISH',
    'DETRITUS': r'DETRITUS COLLECTION',
    'FISH': r'FISH COUNTS?',
    'FROND_DENSITY': r'FROND DENSITY',
    'FROND_LOSS': r'FROND LOSS',
    'KELP': r'KELP COUNTS?',
    'QUAD': r'QUADRAT COUNTS?|QUAD COUNTS?',
    'SWATH': r'SWATH COUNTS?',
    'UPC': r'UNIFORM POINT CONTACT',
    'URCHIN': r'URCHIN COUNTS?',
}
PAIRED = {
    'CRYPTIC_FISH': 'BENTHIC_CRYPTIC_FISH',
    'FISH': 'BENTHIC_FISH',
    'KELP': 'BENTHIC_KELP',
    'QUAD': 'BENTHIC_QUADS',
    'SWATH': 'BENTHIC_SWATH',
    'UPC': 'BENTHIC_UPC',
}
SUPPORT = {
    'BCE_COMMUNITY': (2, ('PLOT', 'SP CODE', 'SIZE', 'COUNT', 'OBSERVER CODE')),
    'BRUSH_INVERTEBRATES': (2, ('BRUSH', 'SORTER', 'DATE SORTED', 'SITE BRUSH', 'SPECIES')),
    'CRYPTIC_FISH': (3, ('TRANSECT', 'SECTION', 'SIDE', 'SPECIES', 'SIZE', 'COUNT')),
    'DETRITUS': (2, ('SP CODE', 'WET WT', 'SORTED BY', 'QUAD')),
    'FISH': (2, ('TRANSECT', 'VISIBILITY', 'INVESTIGATOR', 'SPECIES', 'SIZE')),
    'FROND_DENSITY': (3, ('TRANSECT', 'DISTANCE', 'C P T', 'FRONDS 1M', 'SFC LONG', 'MEAN F')),
    'FROND_LOSS': (2, ('PLANT TAG', 'F 1M', 'OLD', 'NEW', 'LOCATION')),
    'KELP': (2, ('F 1M', 'SECTION', 'SIDE', 'TR')),
    'QUAD': (2, ('SP CODE', 'COUNT', 'SIZE', 'Q0 OFF')),
    'SWATH': (2, ('INSHORE', 'OFFSHORE', 'COUNT', 'SIZE', 'SP CODE', 'CODE')),
    'UPC': (2, ('SUBSTRATE', 'TRANSECT', 'SIDE', 'POSITION')),
    'URCHIN': (2, ('TRANSECT', 'SIZE', 'SP CODE', 'COUNT')),
}


def normalized(value):
    return re.sub(r'[^A-Z0-9]+', ' ', str(value).upper()).strip()


def contains(text, pattern):
    return re.search(r'(?<![A-Z0-9])(?:' + pattern + r')(?![A-Z0-9])', text) is not None


def identity_key(sha):
    sha = str(sha or '').lower()
    if not re.fullmatch(r'[0-9a-f]{64}', sha):
        return None
    return hashlib.sha256(b'LTER-OCR-v1-pdf-identity\0' + bytes.fromhex(sha)).hexdigest()


@lru_cache(maxsize=1)
def catalog():
    result = json.loads(INVENTORY.read_text(encoding='utf-8'))
    if result.get('format') != 1 or set(result['defaults']) != set(FAMILIES):
        raise ValueError('The survey catalog is invalid.')
    return result


def known_family(sha):
    entry = catalog()['known'].get(identity_key(sha))
    return entry[0] if entry else None


def schema_headers(family, pdf_sha256=None):
    if family not in FAMILIES:
        raise ValueError('Unsupported survey type.')
    data = catalog()
    entry = data['known'].get(identity_key(pdf_sha256))
    if entry and entry[0] != family:
        raise ValueError('The PDF and survey type disagree.')
    headers = data['schemas'][entry[1] if entry else data['defaults'][family]]
    if not headers or any(not isinstance(header, str) or not header.strip() for header in headers):
        raise ValueError('The survey schema is incomplete.')
    return list(headers)


def page_evidence(page):
    orientation = json.loads((page / 'orientation.json').read_text(encoding='utf-8'))
    height = float(orientation['height'])
    if height <= 0:
        raise ValueError('The page has invalid dimensions.')
    boxes = json.loads((page / 'page_ocr.json').read_text(encoding='utf-8')).get('boxes', [])
    title = []
    labels = []
    for box in boxes:
        bounds = box.get('bbox') or []
        if len(bounds) != 4 or float(box.get('conf') or 0) < .55:
            continue
        text = normalized(box.get('text', ''))
        if not text:
            continue
        if bounds[1] < height * .12:
            title.append(text)
        if bounds[1] < height * .45:
            labels.append(text)
    for table in page.glob('table_*'):
        grid = table / 'grid.json'
        if not grid.is_file():
            continue
        value = json.loads(grid.read_text(encoding='utf-8'))
        row = value.get('header_row')
        if row is None:
            continue
        labels.extend(normalized(cell.get('text_page') or '') for cell in value.get('cells', [])
                      if cell.get('row') == row)
    return title, labels


def page_candidates(title, labels):
    titles = ' | '.join(title)
    label_text = ' | '.join(labels)
    groups = {family for family, pattern in TITLES.items()
              if any(contains(line, pattern) for line in title)}
    if 'CRYPTIC_FISH' in groups:
        groups.discard('FISH')
    matches = {family for family in groups
               if sum(contains(label_text, word) for word in SUPPORT[family][1]) >= SUPPORT[family][0]}
    benthic = contains(titles, r'BENTHIC MONITORING DATA|BENTHIC UPC')
    seasonal = contains(titles, r'SEASONAL BENTHIC SURVEY DATA')
    if benthic and seasonal:
        raise ValueError('The page has conflicting survey headings.')
    result = set()
    for family in matches:
        if family not in PAIRED:
            result.add(family)
        elif benthic:
            result.add(PAIRED[family])
        elif seasonal:
            result.add(family)
        else:
            result.update((family, PAIRED[family]))
    return result, groups


def detect_family(run, pdf_sha256=None):
    run = Path(run)
    if pdf_sha256 is not None and not re.fullmatch(r'[0-9a-fA-F]{64}', str(pdf_sha256)):
        raise ValueError('The PDF identity is invalid.')
    known = known_family(pdf_sha256) if pdf_sha256 else None
    candidates = None
    title_groups = set()
    for page in sorted(run.glob('page_*')):
        if not page.is_dir() or not page.name[5:].isdigit():
            continue
        if not (page / 'orientation.json').is_file() or not (page / 'page_ocr.json').is_file():
            raise ValueError('The PDF has incomplete page readings.')
        found, groups = page_candidates(*page_evidence(page))
        if len(groups) > 1:
            raise ValueError('The PDF contains more than one survey type.')
        title_groups.update(groups)
        if len(title_groups) > 1:
            raise ValueError('The PDF contains more than one survey type.')
        if not found:
            continue
        candidates = found if candidates is None else candidates & found
        if not candidates:
            raise ValueError('The PDF contains more than one survey type.')
    if not candidates:
        raise ValueError('Could not identify a supported survey from the page title and table headers.')
    if known:
        if known not in candidates:
            raise ValueError('The PDF and printed survey headings disagree.')
        return known
    if len(candidates) != 1:
        raise ValueError('The survey type is ambiguous. The PDF needs review.')
    return next(iter(candidates))
