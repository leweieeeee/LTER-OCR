import json

import re

from pathlib import Path

from collections import Counter, defaultdict

import pandas as pd

from .common import load_json, norm_label, page_dirs, table_dirs

from .confidence_policy import decide as confidence_decide

from .recognition_policies import strict_date

from .date_normalization import parse_explicit_date

from .survey_brush import interpret_brush_records

from .survey_bce import filter_context_only_bce_records

from .survey_density import has_repeated_density_panels, interpret_density_records

from .survey_kelp import interpret_kelp_records

from .survey_swath import deduplicate_swath_observations, interpret_swath_row

from .survey_urchin import interpret_urchin_row

from .survey_upc import interpret_upc_row

ALIASES={'F_1M':'Fronds_1m','F_SFC':'Fronds_SFC','SFC_LONG':'SFC_LENGTH','MEAN_F':'MEAN_FROND',
         'DIST':'DISTANCE','SIDE_N_OR_S':'SIDE','DISTANCE_M':'DISTANCE','C_P_T_M':'C_P_T',
         'PLANT_TAG':'PLANT','OLD':'OLD_TAG','NEW':'NEW_TAG','CODE':'SP_CODE'}


METADATA_PATTERNS={'DATE':r'(?<![A-Za-z])DATE\s*:?\s*','SITE':r'(?<![A-Za-z])SITE\s*:?\s*',
    'OBS_CODE':r'\b(?:OBS[_\s]*CODE|OBSERVER\s+CODE|INVESTIGATOR)\s*:?\s*',
    'TRANSECT':r'\b(?:TRANSECT|TR(?=\s|:|\d|$))\s*:?\s*',
    'VIS':r'\b(?:VIS(?:IBILITY)?)(?:\s*\(m\))?\s*:?\s*'}


PAGE_METADATA_PROFILES={
    'BRUSH_INVERTEBRATES': {'site_value_cell': {'row': 0, 'label_col': 1, 'value_col': 2,
                                                'fraction': .30,
                                                'site_pattern': r'^[A-Za-z]{4}',
                                                'anchors': (r'\bSORTER\b', r'\bDATE\s+COLLECTED\b')}},
    'BCE_COMMUNITY': {'observer_region': (.84, .05, .92, .09),
                      'anchors': (r'\bSITE(?:\b|(?=[A-Z]{2,8}\b))', r'\bPLOT', r'\bDATE(?:\b|(?=\d))')},
    'FROND_DENSITY': {'observer_region': (.20, .05, .27, .09),
                      'anchors': (r'FROND\s+DENSITY', r'\bSITE\b')},
}


CARD_LABELS={'DATE':'DATE','SITE':'SITE','OBS_CODE':'OBS_CODE','OBSERVER_CODE':'OBS_CODE',
             'INVESTIGATOR':'OBS_CODE','TRANSECT':'TRANSECT','TR':'TRANSECT','VIS':'VIS',
             'VISIBILITY':'VIS','VISIBILITY_M':'VIS'}


OBSERVATION_LABELS={'SP_CODE','SPECIES','SPECIES_CODE','COUNT','SIZE','QUAD','WET_WT','DISTANCE','POSITION'}


_SITE_STRUCTURAL_LABELS = set(CARD_LABELS) | OBSERVATION_LABELS | {
    'OBSERVER', 'CODE', 'SECTION', 'SIDE', 'DEPTH', 'NOTES', 'PLOT', 'REMARKS',
    'SORTER', 'DATE', 'COLLECTED', 'BRUSH', 'SAMPLING', 'ROUND',
}


ROW_INTERPRETERS = {'SWATH': interpret_swath_row, 'BENTHIC_SWATH': interpret_swath_row,
                    'URCHIN': interpret_urchin_row,
                    'UPC': interpret_upc_row, 'BENTHIC_UPC': interpret_upc_row}


DOCUMENT_INTERPRETERS = {'KELP': interpret_kelp_records, 'BENTHIC_KELP': interpret_kelp_records,
                         'BRUSH_INVERTEBRATES': interpret_brush_records}


TABLE_TOP_HEADER_SURVEYS = {'QUAD', 'BENTHIC_QUADS', 'SWATH', 'BENTHIC_SWATH', 'KELP',
                            'BENTHIC_KELP', 'URCHIN', 'UPC', 'BENTHIC_UPC', 'BCE_COMMUNITY'}


CRYPTIC_SURVEYS = {'CRYPTIC_FISH', 'BENTHIC_CRYPTIC_FISH'}


CRYPTIC_FIELD_ALIASES = {'SECTION_0_20_20_40': 'SECTION', 'SIDE_1_0': 'SIDE', 'SIZE_CM': 'SIZE',
                         'SPECIES': 'SP_CODE', 'SPECIES_CODE': 'SP_CODE'}


ANNUAL_QUAD_SIDE_MAP = {'I': 'ON', 'IN': 'ON', 'ON': 'ON', 'O': 'OFF', 'OUT': 'OFF', 'OFF': 'OFF'}


KELP_OBSERVATION_LABELS = {'F_1M', 'F1M', 'FROND', 'FRONDS'}


def cryptic_field_alias(name, survey):
    token = norm_label(name)
    if survey == 'BENTHIC_CRYPTIC_FISH' and token == '1_0_SIDE':
        return 'SIDE'
    return CRYPTIC_FIELD_ALIASES.get(token)


def semantic_name(name,header):
    names={norm_label(h):h for h in header};n=norm_label(name)
    if n in names:return names[n]
    if n in {'DIST','DISTANCE','DISTANCE_M'}:
        matches=[names[key] for key in ('DIST','DISTANCE','DISTANCE_M') if key in names]
        return matches[0] if len(matches)==1 else None
    candidate=ALIASES.get(n,n)
    if norm_label(candidate) in names:return names[norm_label(candidate)]
    prefix=[h for k,h in names.items() if len(k)>3 and re.fullmatch(re.escape(k)+r'_\d+',n)]
    return prefix[0] if len(prefix)==1 else None


def _structural_site_literal(value):
    return any(norm_label(token) in _SITE_STRUCTURAL_LABELS for token in value.split('/'))


def _metadata_rejection(field, value, default):
    if field == 'SITE' and _structural_site_literal(value):
        return 'structural_label_not_site_value'
    return default


def validated_metadata_value(field,value):
    value=value.strip(' :;,_')
    if field in {'DATE', 'DATE_COLLECTED', 'DATE_SORTED'}:
        parsed = parse_explicit_date(value)
        return parsed['display'] if parsed['status'] == 'valid' else None
    if field in ('OBS_CODE','TRANSECT'):return value if re.fullmatch(r'\d+',value) else None
    if field=='VIS':return value if re.fullmatch(r'\d+(?:\.\d+)?',value) else None
    if field=='SITE':
        if re.fullmatch(r'[A-Za-z]{2,8}(?:\s*/\s*[A-Za-z]{2,8})*', value) and not _structural_site_literal(value):
            return value.upper()
        return None
    return None


def metadata_value_key(field, value):
    if field in {'DATE', 'DATE_COLLECTED', 'DATE_SORTED'}:
        parsed = parse_explicit_date(value)
        if parsed['status'] == 'valid':
            return parsed['calendar_key']
    return str(value)


def metadata_table_fields(grid, additional_observation_labels=()):
    if grid.get('n_rows',0)>8 or grid.get('n_cols',0)>6:return set()
    texts=[str(cell.get('text','')).strip() for cell in grid.get('cells',[])]
    if any(norm_label(text) in OBSERVATION_LABELS or norm_label(text) in additional_observation_labels or
           ('COUNT' in norm_label(text) and 'SIZE' in norm_label(text)) for text in texts):return set()
    fields=set()
    for text in texts:
        token=norm_label(text)
        if token in CARD_LABELS:
            fields.add(CARD_LABELS[token])
            continue
        for field,pattern in METADATA_PATTERNS.items():
            if re.match(pattern,text,re.I):fields.add(field)
    return fields


def metadata_value_crosses_label(field, label_box, value_box, boxes):
    x1,y1,x2,y2 = map(float,label_box['bbox'])
    ax,ay,bx,by = map(float,value_box['bbox'])
    for other in boxes:
        if float(other.get('conf',0)) < .5:
            continue
        ox,oy,ex,ey = map(float,other['bbox'])
        if not ((x1+x2)/2 < (ox+ex)/2 < (ax+bx)/2 and
                abs((oy+ey-y1-y2)/2) <= .6*max(ey-oy,y2-y1)):
            continue
        text = str(other.get('text',''))
        if any(name!=field and re.search(pattern,text,re.I) for name,pattern in METADATA_PATTERNS.items()):
            return True
    return False


def _profile_anchors_match(boxes, patterns):
    text = '\n'.join(str(box.get('text', '')) for box in boxes)
    return all(re.search(pattern, text, re.I) for pattern in patterns)


def _table_ocr_date_candidates(pdir, survey):
    role_patterns = {
        'DATE_COLLECTED': re.compile(r'\b(?:DATE[\s,;:/_-]+COLLECTED|COLLECTED[\s,;:/_-]+DATE)\b', re.I),
        'DATE_SORTED': re.compile(r'\b(?:DATE\s+SORTED|SORTED\s+DATE)\b', re.I),
    }
    generic_pattern = re.compile(r'\bDATE\b(?!\s+(?:COLLECTED|SORTED))', re.I)
    other_label = re.compile(
        r'\b(?:SITE|TRANSECT|TR|OBS[_\s]*CODE|OBSERVER\s+CODE|SORTER|SAMPLING\s+ROUND)\b\s*:?', re.I)
    brush = str(survey or '').upper() == 'BRUSH_INVERTEBRATES'
    found = []

    def bounds(box):
        bbox = box.get('bbox') or []
        return tuple(map(float, bbox)) if len(bbox) == 4 else None

    def labels_in(text, brush_has_roles):
        labels = []
        for field, pattern in role_patterns.items():
            if brush and pattern:
                labels.extend((match.start(), match.end(), field) for match in pattern.finditer(text))
        for match in generic_pattern.finditer(text):
            if any(match.start() < end and match.end() > start
                   for start, end, field in labels if field in {'DATE_COLLECTED', 'DATE_SORTED'}):
                continue
            field = ('DATE_UNRESOLVED' if brush_has_roles else
                     'DATE_COLLECTED' if brush else 'DATE')
            labels.append((match.start(), match.end(), field))
        return sorted(labels)

    for table in table_dirs(pdir):
        crop_path, ocr_path = table / 'crop.json', table / 'ocr.json'
        grid_path = table / 'grid_arrows.json'
        if not grid_path.exists():
            grid_path = table / 'grid.json'
        if not all(path.is_file() for path in (crop_path, grid_path, ocr_path)):
            continue
        crop, grid, ocr = load_json(crop_path), load_json(grid_path), load_json(ocr_path)
        if metadata_table_fields(grid):
            continue
        crop_bbox = crop.get('bbox', [])
        if len(crop_bbox) != 4:
            continue
        offset = crop.get('offset', crop_bbox[:2])
        row_bounds = grid.get('row_bounds', [])
        header_row = int(grid.get('header_row', 0))
        if row_bounds and 0 <= header_row < len(row_bounds):
            header_bottom = float(row_bounds[header_row][1]) + 8
        else:
            header_bottom = min(180.0, float(crop_bbox[3]) - float(crop_bbox[1]))
        boxes = [box for box in ocr.get('boxes', [])
                 if bounds(box) and float(box.get('conf') or 0) >= .5 and
                 (bounds(box)[1] + bounds(box)[3]) / 2 <= header_bottom]
        texts = [str(box.get('text') or '') for box in boxes]
        brush_has_roles = brush and any(
            pattern.search(text) for text in texts for pattern in role_patterns.values())
        labels = []
        for box in boxes:
            text = str(box.get('text') or '')
            for start, end, field in labels_in(text, brush_has_roles):
                labels.append((box, start, end, field, text))
        for label_box, start, end, field, label_text in labels:
            label_bounds = bounds(label_box)
            if label_bounds is None:
                continue
            label_left, label_top, label_right, label_bottom = label_bounds
            text_labels = labels_in(label_text, brush_has_roles)
            later_labels = [item[0] for item in text_labels if item[0] > start]
            next_label = min(later_labels, default=len(label_text))
            segment = label_text[end:next_label]
            other = other_label.search(segment)
            if other:
                segment = segment[:other.start()]
            raw_inline = segment.strip(' :;,_')
            parsed_inline = parse_explicit_date(raw_inline)
            values = []
            if parsed_inline['status'] == 'valid':
                values.append((label_box, raw_inline, 'table_ocr_inline_date_label_value'))
            else:
                height = label_bottom - label_top
                nearby = []
                for value_box in boxes:
                    if value_box is label_box:
                        continue
                    value_bounds = bounds(value_box)
                    if value_bounds is None:
                        continue
                    left, top, right, bottom = value_bounds
                    gap = left - label_right
                    if not (-.1 * height <= gap <= max(180, 6 * height)):
                        continue
                    if abs((top + bottom - label_top - label_bottom) / 2) > .6 * max(height, bottom - top):
                        continue
                    between = []
                    for other_box in boxes:
                        if other_box is label_box or other_box is value_box:
                            continue
                        other_bounds = bounds(other_box)
                        if other_bounds is None:
                            continue
                        ox1, oy1, ox2, oy2 = other_bounds
                        if label_right < (ox1 + ox2) / 2 < (left + right) / 2 and \
                                abs((oy1 + oy2 - label_top - label_bottom) / 2) <= .6 * max(height, oy2 - oy1):
                            other_text = str(other_box.get('text') or '')
                            if labels_in(other_text, brush_has_roles) or other_label.search(other_text):
                                between.append(other_text)
                    if between:
                        continue
                    raw = str(value_box.get('text') or '').strip(' :;,_')
                    parsed = parse_explicit_date(raw)
                    if parsed['status'] == 'valid':
                        nearby.append((max(0, gap), value_box, raw))
                if nearby:
                    nearest_gap = min(item[0] for item in nearby)
                    values.extend((value_box, raw, 'table_ocr_nearest_same_line_label_value')
                                  for gap, value_box, raw in nearby if abs(gap - nearest_gap) < 1e-6)
            for value_box, raw, method in values:
                parsed = parse_explicit_date(raw)
                value = validated_metadata_value(field, raw)
                value_bounds = bounds(value_box)
                label_value_bounds = bounds(label_box)
                if not value or value_bounds is None or label_value_bounds is None:
                    continue
                page_bbox = [value_bounds[0] + float(offset[0]), value_bounds[1] + float(offset[1]),
                             value_bounds[2] + float(offset[0]), value_bounds[3] + float(offset[1])]
                page_label_bbox = [label_value_bounds[0] + float(offset[0]),
                                   label_value_bounds[1] + float(offset[1]),
                                   label_value_bounds[2] + float(offset[0]),
                                   label_value_bounds[3] + float(offset[1])]
                found.append({'field': field, 'value': value, 'raw_value': raw,
                              'source_text': str(value_box.get('text') or ''),
                              'label_text': label_text, 'table': table.name,
                              'bbox': page_bbox, 'label_bbox': page_label_bbox,
                              'bbox_crop': list(value_bounds), 'label_bbox_crop': list(label_value_bounds),
                              'table_bbox': crop_bbox, 'crop_offset': list(offset),
                              'calendar_key': parsed['calendar_key'], 'method': method,
                              'table_ocr': True})
    return found


def _page_dimensions(pdir):
    image = Path(pdir) / 'page.png'
    if not image.is_file():
        return None
    try:
        from PIL import Image
        with Image.open(image) as opened:
            return opened.size
    except (OSError, ImportError):
        return None


def _profile_observer_layout(pdir, survey, boxes):
    profile = PAGE_METADATA_PROFILES.get(str(survey or '').upper(), {})
    region = profile.get('observer_region')
    if not region or not _profile_anchors_match(boxes, profile.get('anchors', ())):
        return None
    size = _page_dimensions(pdir)
    if not size or min(size) <= 0:
        return None
    return region, size


def _profile_observer_candidates(pdir, survey, boxes):
    layout = _profile_observer_layout(pdir, survey, boxes)
    if not layout:
        return []
    region, size = layout
    width, height = size
    x0, y0, x1, y1 = region
    found = []
    for box in boxes:
        bounds = box.get('bbox', [])
        if len(bounds) != 4 or float(box.get('conf') or 0) < .5:
            continue
        left, top, right, bottom = map(float, bounds)
        cx, cy = (left + right) / 2, (top + bottom) / 2
        if not (x0 * width <= cx <= x1 * width and y0 * height <= cy <= y1 * height):
            continue
        value = validated_metadata_value('OBS_CODE', str(box.get('text', '')).strip())
        if value:
            found.append({'value': value, 'bbox': bounds, 'source_text': box.get('text', ''),
                          'method': 'survey_layout_observer_region'})
    return found


def _brush_site_profile_candidates(pdir, boxes):
    profile = PAGE_METADATA_PROFILES['BRUSH_INVERTEBRATES']['site_value_cell']
    if not _profile_anchors_match(boxes, profile['anchors']):
        return []
    labels = [box for box in boxes if re.search(r'\bSITE\s*&\s*BRUSH\b', str(box.get('text', '')), re.I)]
    found = []
    for table in table_dirs(pdir):
        grid_path = table / 'grid_arrows.json'
        if not grid_path.exists():
            grid_path = table / 'grid.json'
        crop_path = table / 'crop.json'
        if not grid_path.is_file() or not crop_path.is_file():
            continue
        grid, crop = load_json(grid_path), load_json(crop_path)
        cells = {(cell['row'], cell['col']): cell for cell in grid.get('cells', [])}
        value_cell = cells.get((profile['row'], profile['value_col']))
        if not value_cell or len(value_cell.get('bbox', [])) != 4:
            continue
        offset = crop.get('offset', crop.get('bbox', [0, 0])[:2])
        left, top, right, bottom = map(float, value_cell['bbox'])
        left += float(offset[0]); right += float(offset[0])
        top += float(offset[1]); bottom += float(offset[1])
        region_right = left + profile['fraction'] * (right - left)
        label = next((box for box in labels if top <= (box['bbox'][1] + box['bbox'][3]) / 2 <= bottom), None)
        eligible = []
        for box in boxes:
            bounds = box.get('bbox', [])
            if len(bounds) != 4 or float(box.get('conf') or 0) < .5:
                continue
            first_word = re.match(r'^\s*([A-Za-z]+)', str(box.get('text', '')))
            if first_word and norm_label(first_word.group(1)) in _SITE_STRUCTURAL_LABELS:
                continue
            x1, y1, x2, y2 = map(float, bounds)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if not (left <= cx <= region_right and top - 20 <= cy <= bottom + 20):
                continue
            match = re.match(profile['site_pattern'], str(box.get('text', '')), re.I)
            if not match:
                continue
            suffix = re.match(r'^\s*([A-Za-z0-9]+)', str(box.get('text', ''))[match.end():])
            if _structural_site_literal(match.group(0)):
                continue
            site = validated_metadata_value('SITE', match.group(0))
            if not site:continue
            gap = 0.0
            if label:
                label_bounds = list(map(float, label['bbox']))
                label_height = label_bounds[3] - label_bounds[1]
                gap = x1 - label_bounds[2]
                if (gap < -0.35 * label_height or gap > max(180, 6 * label_height) or
                        abs((y1 + y2 - label_bounds[1] - label_bounds[3]) / 2) >
                        .6 * max(label_height, y2 - y1)):
                    continue
            eligible.append((max(0.0, gap), site, box, match.group(0), suffix.group(1) if suffix else ''))
        if label and eligible:
            nearest = min(item[0] for item in eligible)
            eligible = [item for item in eligible if item[0] == nearest]
        for _, site, box, token, brush_raw in eligible:
            found.append({'value': site, 'bbox': box['bbox'], 'source_text': box.get('text', ''),
                          'raw_value': box.get('text', ''), 'site_token': token,
                          'brush_number_candidate': {'raw_value': brush_raw,
                                                     'status': 'unresolved_ocr_token' if brush_raw and not brush_raw.isdigit() else 'observed'} if brush_raw else None,
                          'label_bbox': label.get('bbox') if label else None,
                          'method': ('brush_site_value_from_labeled_cell' if label else
                                     'brush_site_value_from_layout_region'),
                          'table': table.name})
        if not eligible:
            cell_text = str(value_cell.get('text', '')).strip()
            first_word = re.match(r'^\s*([A-Za-z]+)', cell_text)
            match = re.match(profile['site_pattern'], cell_text, re.I)
            if match and not (first_word and norm_label(first_word.group(1)) in _SITE_STRUCTURAL_LABELS):
                site = validated_metadata_value('SITE', match.group(0))
                if site:
                    suffix = re.match(r'^\s*([A-Za-z0-9]+)', cell_text[match.end():])
                    found.append({'value': site, 'bbox': value_cell['bbox'], 'source_text': cell_text,
                                  'raw_value': cell_text, 'site_token': match.group(0),
                                  'brush_number_candidate': {'raw_value': suffix.group(1),
                                                             'status': 'unresolved_ocr_token' if not suffix.group(1).isdigit() else 'observed'} if suffix else None,
                                  'label_bbox': label.get('bbox') if label else None,
                                  'method': 'brush_site_value_cell_prefix', 'table': table.name})
    return found


def page_metadata(pdir,include_table_top_headers=False,survey='',reject_crossed_labels=True):
    """Require an actual field label and a geometrically associated current CV value.

    An updated-form date, footer number, historical mode, or page-wide list cannot
    become a survey date/site. Conflicting supported candidates remain unresolved.
    """
    boxes=load_json(pdir/'page_ocr.json')['boxes'];candidates=defaultdict(list)
    observation_labels = KELP_OBSERVATION_LABELS if survey in {'KELP', 'BENTHIC_KELP'} else ()
    upc_header = survey in {'UPC', 'BENTHIC_UPC'}
    table_bounds=[load_json(t/'crop.json')['bbox'] for t in table_dirs(pdir) if (t/'crop.json').exists()]

    def in_table(box):
        x1,y1,x2,y2=box['bbox'];cx=(x1+x2)/2;cy=(y1+y2)/2
        return any(a<=cx<=c and b<=cy<=d for a,b,c,d in table_bounds)

    def nearby_value(field, label_box, value_box, table_evidence=None):
        text = str(value_box.get('text') or '')
        x1,y1,x2,y2 = map(float, label_box['bbox'])
        ax,ay,bx,by = map(float, value_box['bbox'])
        height, gap = y2-y1, ax-x2
        allowed_overlap = (.35 if field == 'OBS_CODE' or
                           (upc_header and ax > (x1+x2)/2 and bx > x2) else .1)*height
        if not (-allowed_overlap <= gap <= max(180, 6*height) and
                abs((ay+by-y1-y2)/2) <= .6*max(height, by-ay)):
            return None
        if reject_crossed_labels and metadata_value_crosses_label(field,label_box,value_box,boxes):
            unresolved_candidates[field].append({'raw_value':text,'bbox':value_box['bbox'],
                'label_bbox':label_box['bbox'],'source_text':text,'reason':'intervening_metadata_label',
                **(table_evidence or {})})
            return None
        if field == 'SITE' and _structural_site_literal(text):
            unresolved_candidates[field].append({
                'raw_value':text,'bbox':value_box['bbox'],'label_bbox':label_box['bbox'],'source_text':text,
                'reason':'structural_label_not_site_value',**(table_evidence or {}),
            })
            return None
        if upc_header and norm_label(text) in CARD_LABELS:
            return None
        value = validated_metadata_value(field, text)
        return (max(0, gap), value_box, value) if value else None

    patterns=METADATA_PATTERNS
    unresolved_candidates=defaultdict(list)
    for field,pattern in patterns.items():
        for b in boxes:
            if b['conf']<.5 or in_table(b):continue
            m=re.search(pattern,b['text'],re.I)
            if not m:continue
            next_label=min((other.start() for other_field,other_pattern in patterns.items() if other_field!=field
                            for other in [re.search(other_pattern,b['text'],re.I)] if other and other.start()>m.start()),
                           default=len(b['text']))
            raw_value=b['text'][m.end():next_label].strip(' :;,_')
            direct=validated_metadata_value(field,raw_value)
            if direct:
                candidates[field].append({'value':direct,'bbox':b['bbox'],'source_text':b['text'],
                                          'raw_value':raw_value,
                                          'method':'combined_label_value_same_CV_box' if m.start()>0 else 'label_and_value_same_CV_box'});continue
            if raw_value:
                unresolved_candidates[field].append({'raw_value':raw_value,'bbox':b['bbox'],'source_text':b['text'],
                                                     'reason':_metadata_rejection(field,raw_value,'fixed_CV_text_did_not_match_field_syntax')})
            nearby=[]
            for c in boxes:
                if c is b or c['conf']<.5 or in_table(c):continue
                candidate = nearby_value(field, b, c)
                if candidate:nearby.append(candidate)
            if nearby:
                _,c,v=min(nearby,key=lambda v:v[0]);candidates[field].append({'value':v,'bbox':c['bbox'],'source_text':c['text'],'raw_value':c['text'],'label_bbox':b['bbox'],'method':'nearest_same_line_label_value'})
    if include_table_top_headers:
        for table in table_dirs(pdir):
            crop_path=table/'crop.json'
            grid_path=table/'grid.json' if (table/'grid.json').exists() else table/'grid_arrows.json'
            if not crop_path.exists() or not grid_path.exists():continue
            crop=load_json(crop_path);grid=load_json(grid_path)
            row_bounds=grid.get('row_bounds',[])
            if not row_bounds or not row_bounds[0]:continue
            offset=crop.get('offset',[crop.get('bbox',[0,0])[0],crop.get('bbox',[0,0])[1]])
            crop_bbox=crop.get('bbox',[])
            if len(crop_bbox)!=4:continue
            header_bottom=float(offset[1])+float(row_bounds[0][0])
            region=[]
            for box in boxes:
                bbox=box.get('bbox') or []
                if len(bbox)!=4 or float(box.get('conf') or 0)<.5:continue
                x1,y1,x2,y2=map(float,bbox);cx=(x1+x2)/2;cy=(y1+y2)/2
                if float(crop_bbox[0])<=cx<=float(crop_bbox[2]) and float(offset[1])<=cy<header_bottom:
                    region.append(box)
            if not region:continue
            for field in ('SITE','TRANSECT'):
                pattern=(r'\b(?:TRANSECT|TR(?=\s|:|\d|$))\s*:?\s*'
                         if field=='TRANSECT' else patterns[field])
                for box in region:
                    text=str(box.get('text') or '')
                    match=re.search(pattern,text,re.I)
                    if not match:continue
                    next_label=min((other.start() for other_field,other_pattern in patterns.items()
                                    if other_field!=field
                                    for other in [re.search(other_pattern,text,re.I)]
                                    if other and other.start()>match.start()),default=len(text))
                    raw_value=text[match.end():next_label].strip(' :;,_')
                    direct=validated_metadata_value(field,raw_value)
                    table_evidence={'table':table.name,'table_bbox':crop_bbox,'header_region_bottom':header_bottom}
                    if direct:
                        candidates[field].append({'value':direct,'bbox':box['bbox'],'source_text':text,
                                                  'raw_value':raw_value,'method':'table_top_header_labeled_value_same_CV_box',
                                                  **table_evidence})
                        continue
                    if raw_value:
                        unresolved_candidates[field].append({'raw_value':raw_value,'bbox':box['bbox'],
                            'source_text':text,'reason':_metadata_rejection(
                                field,raw_value,'fixed_table_top_header_text_did_not_match_field_syntax'),
                            **table_evidence})
                    nearby=[]
                    for value_box in region:
                        if value_box is box:continue
                        candidate = nearby_value(field, box, value_box, table_evidence)
                        if candidate:nearby.append(candidate)
                    if nearby:
                        nearest_gap=min(item[0] for item in nearby)
                        nearest=[item for item in nearby if abs(item[0]-nearest_gap)<1e-6]
                        for _,value_box,value in nearest:
                            candidates[field].append({'value':value,'bbox':value_box['bbox'],
                                'source_text':value_box.get('text',''),'label_bbox':box['bbox'],
                                'method':'table_top_header_nearest_same_line_label_value',**table_evidence})
    for table in table_dirs(pdir):
        grid_path=table/'grid.json' if (table/'grid.json').exists() else table/'grid_arrows.json'
        if not grid_path.exists():continue
        grid=load_json(grid_path)
        if not metadata_table_fields(grid, observation_labels):continue
        table_cells={(cell['row'],cell['col']):cell for cell in grid.get('cells',[])}
        for (row,column),cell in table_cells.items():
            text=str(cell.get('text','')).strip()
            if not text:continue
            token=norm_label(text)
            field=CARD_LABELS.get(token)
            raw_values=[]
            if field:
                raw_values=[str(table_cells[(row,col)].get('text','')).strip()
                            for col in range(column+1,grid.get('n_cols',0))
                            if str(table_cells.get((row,col),{}).get('text','')).strip()]
            else:
                label=next(((name,re.match(pattern,text,re.I)) for name,pattern in patterns.items()
                            if re.match(pattern,text,re.I)),None)
                if not label:continue
                field,match=label
                raw_values=[text[match.end():].strip(' :;,_')]
            raw_values=[value for value in raw_values if value]
            for raw_value in raw_values:
                direct=validated_metadata_value(field,raw_value)
                method='labeled_card_table_row'
                if not direct and field=='TRANSECT':
                    numbers=re.findall(r'\d+',raw_value)
                    if numbers and len(set(numbers))==1:
                        direct=numbers[0]
                        method='repeated_card_values_same'
                if not direct and field=='SITE':
                    site=re.match(r'^\s*([A-Za-z]{2,8})(?=\d)',raw_value)
                    if site:
                        direct=validated_metadata_value(field,site[1])
                        method='site_prefix_from_explicit_card_label'
                if direct:
                    candidates[field].append({'value':direct,'bbox':cell.get('bbox',[]),'source_text':text,
                                              'raw_value':raw_value,'table':table.name,'method':method})
                else:
                    unresolved_candidates[field].append({'raw_value':raw_value,'bbox':cell.get('bbox',[]),
                                                         'source_text':text,'table':table.name,
                                                         'reason':_metadata_rejection(
                                                             field,site[1] if field=='SITE' and site else raw_value,
                                                             'fixed_card_text_did_not_match_field_syntax')})
    result={};audit=[]
    if not candidates.get('SITE'):
        for b in boxes:
            match=re.search(r'\bFROND\s+(?:LOSS|DENSITY)\s+AT\s+([A-Z]{2,8})\b',b['text'],re.I)
            if match and b['conf']>=.5:
                title_site=validated_metadata_value('SITE',match[1])
                if title_site:
                    candidates['SITE'].append({'value':title_site,'bbox':b['bbox'],'source_text':b['text'],'method':'explicit_site_in_current_form_title'})
    if str(survey or '').upper() == 'BRUSH_INVERTEBRATES':
        candidates['SITE'].extend(_brush_site_profile_candidates(pdir, boxes))
    candidates['OBS_CODE'].extend(_profile_observer_candidates(pdir, survey, boxes))
    table_ocr_dates = _table_ocr_date_candidates(pdir, survey) if include_table_top_headers else []
    for candidate in table_ocr_dates:
        candidates[candidate['field']].append(candidate)
    for field,cs in candidates.items():
        page_candidates = [c for c in cs if not c.get('table_ocr')]
        by_key = {}
        for candidate in page_candidates:
            by_key.setdefault(metadata_value_key(field, candidate['value']), candidate)
        if len(by_key)==1:result[field]=next(iter(by_key.values()))['value']
        audit.append({'field':field,'candidates':cs,'accepted':result.get(field,''),'ambiguous':len(by_key)>1,
                      'unresolved_candidates':unresolved_candidates.get(field,[])})
    for field,cs in unresolved_candidates.items():
        if field not in candidates:
            audit.append({'field':field,'candidates':[],'accepted':'','ambiguous':False,'unresolved_candidates':cs})
    return result,audit


def scoped_header_context(pdir, survey):
    _, notes = page_metadata(pdir, True, survey)
    result = {}
    body_tops = []
    for table in table_dirs(pdir):
        gp = table / 'grid_arrows.json'
        if not gp.exists():gp = table / 'grid.json'
        if not gp.exists() or not (table / 'crop.json').exists():continue
        grid, crop = load_json(gp), load_json(table / 'crop.json')
        if metadata_table_fields(grid):continue
        bounds = crop.get('bbox', [])
        if len(bounds) != 4:continue
        offset = crop.get('offset', bounds[:2])
        rb = grid.get('row_bounds', [])
        body_tops.append(offset[1] + rb[0][0] if rb else bounds[1])
    site_notes = [n for n in notes if n['field'] == 'SITE']
    site_candidates = [c for n in site_notes for c in n['candidates']]
    shared = [c for c in site_candidates if not c.get('table') and len(c.get('bbox', [])) == 4
              and body_tops and (c['bbox'][1]+c['bbox'][3])/2 <= min(body_tops)+20]
    if len({c['value'] for c in site_candidates}) != 1:
        shared = []
    if any(c.get('reason') != 'intervening_metadata_label' for n in site_notes
           for c in n.get('unresolved_candidates', [])):
        shared = []
    for table in table_dirs(pdir):
        crop_path = table / 'crop.json'
        grid_path = table / 'grid_arrows.json'
        if not grid_path.exists():
            grid_path = table / 'grid.json'
        if not crop_path.exists() or not grid_path.exists():
            continue
        crop, grid = load_json(crop_path), load_json(grid_path)
        if metadata_table_fields(grid):
            continue
        bounds = crop.get('bbox', [])
        if len(bounds) != 4:
            continue
        offset = crop.get('offset', bounds[:2])
        row_bounds = grid.get('row_bounds', [])
        top = offset[1] + row_bounds[0][0] if row_bounds else bounds[1]
        values, evidence, blocked = {}, {}, []

        def belongs(candidate):
            if candidate.get('table'):
                return candidate['table'] == table.name
            box = candidate.get('bbox', [])
            return (len(box) == 4 and bounds[0] <= (box[0]+box[2])/2 <= bounds[2]
                    and top-180 <= (box[1]+box[3])/2 <= top+20)

        for field in ('SITE', 'TRANSECT'):
            entries = [n for n in notes if n['field'] == field]
            candidates = [c for n in entries for c in n['candidates'] if belongs(c)]
            unresolved = [c for n in entries for c in n.get('unresolved_candidates', []) if belongs(c)]
            distinct = {c['value'] for c in candidates}
            multiple = field == 'TRANSECT' and any(len(re.findall(r'\d+', str(c.get('raw_value','')))) > 1 for c in unresolved)
            atom = r'[A-Za-z]{2,8}' if field == 'SITE' else r'\d+'
            if len(distinct) == 1 and not multiple and re.fullmatch(atom, str(next(iter(distinct)))):
                values[field] = next(iter(distinct))
                evidence[field] = candidates
            elif distinct or unresolved:
                blocked.append(field)
        if 'SITE' not in values and 'SITE' not in blocked and shared:
            values['SITE'] = shared[0]['value']
            evidence['SITE'] = [{**c, 'scope_method': 'shared_page_header'} for c in shared]
        markers = []
        for cell in grid.get('cells', []):
            if cell['row'] <= grid.get('header_row', 0):
                continue
            text = str(cell.get('text', '')).strip()
            for field, pattern in [('SITE', r'^SITE\s*:?\s*(.*)$'),
                                   ('TRANSECT', r'^(?:TRANSECT|TR)(?=\s|:|\d|$)\s*:?\s*(.*)$')]:
                match = re.fullmatch(pattern, text, re.I)
                if match:
                    atom = r'[A-Za-z]{2,8}' if field == 'SITE' else r'\d+'
                    value = validated_metadata_value(field, match[1]) if re.fullmatch(atom, match[1]) else None
                    markers.append({'row': cell['row'], 'field': field, 'value': value,
                                    'source_text': text, 'bbox': cell.get('bbox')})
        result[table.name] = {'values': values, 'evidence': evidence, 'blocked_fields': blocked,
                              'row_markers': markers}
    return result


def scoped_header_values(context, physical_row):
    values = dict(context.get('values', {}))
    evidence = dict(context.get('evidence', {}))
    for field in ('SITE', 'TRANSECT'):
        markers = [m for m in context.get('row_markers', []) if m['field'] == field and m['row'] < physical_row]
        if markers:
            last = max(m['row'] for m in markers)
            latest = [m for m in markers if m['row'] == last]
            distinct = {m['value'] for m in latest}
            if len(distinct) == 1 and next(iter(distinct)):
                values[field] = next(iter(distinct))
                evidence[field] = latest
            else:
                values.pop(field, None)
                evidence.pop(field, None)
    return values, evidence


def apply_scoped_header_values(record, context, survey=''):
    if survey in CRYPTIC_SURVEYS:
        return {}
    owned = set(json.loads(record.get('_authoritative_fields') or '[]'))
    suppressed = set(json.loads(record.get('_suppress_page_metadata') or '[]'))
    values, evidence = scoped_header_values(context, int(record.get('_row', 0)))
    applied = {}
    for field, value in values.items():
        if field in owned or field in suppressed or str(record.get(field, '')).strip() not in ('', '.'):
            continue
        record[field] = value
        applied[field] = evidence[field]
    if applied:
        record['_source_header_context'] = json.dumps(applied, ensure_ascii=False)
    return applied


def _cryptic_page_site_context(pdir, table_dir, grid, row_index):
    page = load_json(pdir/'page_ocr.json')
    crop = load_json(table_dir/'crop.json')
    boxes = page.get('boxes', [])
    offset = crop.get('offset', [0, 0])
    row_bounds = grid.get('row_bounds', [])
    col_bounds = grid.get('col_bounds', [])
    row_bounds = row_bounds[row_index] if 0 <= row_index < len(row_bounds) else None
    if row_bounds is None or not col_bounds:
        return '', '', {'method': 'cryptic_site_context_unavailable', 'page': pdir.name,
                        'table': table_dir.name, 'review_required': True}
    center_y = float(offset[1]) + (float(row_bounds[0]) + float(row_bounds[1])) / 2
    first_column_left = float(offset[0]) + float(col_bounds[0][0])
    label_boxes = []
    for box in boxes:
        text = str(box.get('text') or '').strip()
        bbox = box.get('bbox') or []
        if len(bbox) != 4 or float(box.get('conf') or 0) < 0.5:
            continue
        x1, y1, x2, y2 = map(float, bbox)
        if x2 > first_column_left + 12 or y2 < float(offset[1]) + float(grid['row_bounds'][0][0]):
            continue
        if y1 > float(offset[1]) + float(grid['row_bounds'][-1][1]):
            continue
        if not re.fullmatch(r'[A-Za-z0-9]{3,8}', text):
            continue
        label_boxes.append(box)
    label_boxes.sort(key=lambda box: (float(box['bbox'][1]), float(box['bbox'][0])))
    data_rows = [index for index in range(1, len(grid['row_bounds']))]
    row_centers = {index: float(offset[1]) +
                   (float(grid['row_bounds'][index][0]) + float(grid['row_bounds'][index][1])) / 2
                   for index in data_rows}
    marker_starts = []
    for box in label_boxes:
        y1 = float(box['bbox'][1])
        start = next((index for index in data_rows if row_centers[index] >= y1), None)
        if start is not None:
            marker_starts.append((start, box))
    marker_starts.sort(key=lambda item: (item[0], float(item[1]['bbox'][1])))
    marker_starts = [(start, box) for i, (start, box) in enumerate(marker_starts)
                     if i == 0 or start != marker_starts[i - 1][0]]
    active_markers = [(start, box) for start, box in marker_starts if start <= row_index]
    begins_at_first_row = bool(marker_starts and marker_starts[0][0] == min(data_rows, default=1))
    block_number = len(active_markers) if begins_at_first_row else len(active_markers) + 1
    block_number = max(1, block_number)
    block_id = f'{pdir.name}/{table_dir.name}/site_block_{block_number}'

    site_candidates = []
    for box in boxes:
        text = str(box.get('text') or '').strip()
        if float(box.get('conf') or 0) < 0.5:
            continue
        match = re.search(r'\bSITE\b\s*:?\s*(.+)$', text, re.I)
        if not match:
            continue
        compact = re.sub(r'[^A-Za-z]', '', match.group(1)).upper()
        value = validated_metadata_value('SITE', compact)
        if value:
            site_candidates.append({'value': value, 'source_text': text,
                                    'bbox': box['bbox'], 'method': 'site_label_internal_spacing_normalization'})
    if not site_candidates and len(label_boxes) == 0:
        metadata, _ = page_metadata(pdir)
        if metadata.get('SITE'):
            site_candidates.append({'value': metadata['SITE'], 'source_text': metadata['SITE'],
                                    'method': 'validated_single_page_site_label'})
    values = {candidate['value'] for candidate in site_candidates}
    site = next(iter(values)) if len(values) == 1 else ''
    if site and len(label_boxes) <= 1 and block_number == 1:
        source_evidence = {**site_candidates[0], 'page': pdir.name, 'table': table_dir.name,
                           'scope_block_id': block_id, 'review_required': True}
        return site, block_id, source_evidence
    marker = active_markers[-1][1] if active_markers else None
    source_evidence = {'method': 'cryptic_multisite_block_label_unresolved',
                       'page': pdir.name, 'table': table_dir.name,
                       'scope_block_id': block_id, 'review_required': True,
                       'source_text': str(marker.get('text') or '') if marker else '',
                       'bbox': marker.get('bbox', []) if marker else [],
                       'header_site_candidates': site_candidates}
    return '', block_id, source_evidence


def grid_names(g):
    cells={(c['row'],c['col']):c for c in g['cells']};seen={};names={}
    for col in range(g['n_cols']):
        n=norm_label(cells.get((g['header_row'],col),{}).get('text','')) or f'COL_{col}'
        seen[n]=seen.get(n,0)+1;names[col]=n if seen[n]==1 else f'{n}_{seen[n]}'
    return names,cells


def cryptic_combined_transect_columns(grid):
    return {cell['col'] for cell in grid.get('cells', [])
            if cell['row'] == grid.get('header_row', 0)
            and re.fullmatch(r'\s*#\s*(?:TR|TRANSECT)\s*', str(cell.get('text') or ''), re.I)}


def cryptic_combined_transect_evidence(grid, table_dir, columns):
    crop_path = table_dir / 'crop.json'
    ocr_path = table_dir.parent / 'page_ocr.json'
    rows = grid.get('row_bounds', [])
    col_bounds = grid.get('col_bounds', [])
    header_row = grid.get('header_row', 0)
    if len(columns) != 1 or not rows or not col_bounds or not crop_path.is_file() or not ocr_path.is_file():
        return {}
    column = next(iter(columns))
    if not (0 <= column < len(col_bounds) and 0 <= header_row < len(rows)):
        return {}
    offset_x, offset_y = load_json(crop_path)['offset']
    left, right = [x + offset_x for x in col_bounds[column]]
    header_top, header_bottom = [y + offset_y for y in rows[header_row]]
    boxes = [box for box in load_json(ocr_path).get('boxes', [])
             if len(box.get('bbox') or []) == 4 and float(box.get('conf') or 0) >= .5]
    header_boxes = [box for box in boxes if left <= (box['bbox'][0] + box['bbox'][2]) / 2 <= right
                    and header_top <= (box['bbox'][1] + box['bbox'][3]) / 2 < header_bottom]
    index_boxes = [box for box in header_boxes if str(box.get('text') or '').strip() == '#']
    tr_boxes = [box for box in header_boxes if str(box.get('text') or '').strip().upper() in {'TR', 'TRANSECT'}]
    if len(index_boxes) != 1 or len(tr_boxes) != 1 or index_boxes[0]['bbox'][2] > tr_boxes[0]['bbox'][0]:
        return {}
    transect_left = tr_boxes[0]['bbox'][0]
    by_row = defaultdict(list)
    for box in boxes:
        x1, y1, x2, y2 = box['bbox']
        literal = str(box.get('text') or '').strip()
        if x1 < transect_left or x2 > right or not re.fullmatch(r'[0-9]+', literal):
            continue
        mid_y = (y1 + y2) / 2 - offset_y
        row = next((i for i in range(header_row + 1, len(rows)) if rows[i][0] <= mid_y < rows[i][1]), None)
        if row is not None:
            by_row[row].append(box)
    return {'source_index_header_box': index_boxes[0], 'source_transect_header_box': tr_boxes[0],
            'transect_region_left': transect_left, 'numeric_transect_boxes_by_row': dict(by_row)}


def frond_loss_columns(names):
    columns = {name: col for col, name in names.items()}
    aliases = {'PLANT': ('PLANT_TAG', 'PLANT'), 'F_1M': ('F_1M', 'FRONDS_1M', 'FROND_1M'),
               'OLD': ('OLD', 'OLD_TAG'), 'NEW': ('NEW', 'NEW_TAG')}
    return {field: next((columns[name] for name in options if name in columns), None)
            for field, options in aliases.items()}


def fish_values(value):
    """Return explicit COUNT/SIZE pairs; never infer a decimal, separator or magnitude."""
    v=value.strip()
    if v.upper()=='NF':return [('0','.')]
    pairs=[];pos=0
    pattern=re.compile(r'(\d+(?:\.\d+)?)(?:\s*\(\s*(\d+(?:\.\d+)?)\s*\))?')
    for m in pattern.finditer(v):
        if v[pos:m.start()].strip(' ,;\n\t'):return None
        pairs.append((m[1],m[2]) if m[2] is not None else ('1',m[1]));pos=m.end()
    return pairs if pairs and not v[pos:].strip(' ,;\n\t') else None


def _fish_panel_header_context(value, page_site='', multi_panel=False, annual=False):
    text=str(value or '').strip()
    if annual:
        transect = text if re.fullmatch(r'[0-9]*[1-9][0-9]*', text) else ''
        return {'SITE': page_site, 'TRANSECT': transect,
                'status': 'numeric_transect_header' if transect else 'unrecognized_header'}
    match=re.fullmatch(r'([A-Za-z]{3,8})\s*(\d*)',text)
    reserved={'SITE','TRANSECT','COUNT','SIZE','SPECIES','SPCODE'}
    if match and norm_label(match[1]) not in reserved:
        return {'SITE':match[1].upper(),'TRANSECT':match[2],'status':'literal_site_header'}
    if re.fullmatch(r'\d+',text):
        site=str(page_site or '').strip()
        if multi_panel or not re.fullmatch(r'[A-Za-z]{2,8}',site):site=''
        return {'SITE':site.upper(),'TRANSECT':text,'status':'numeric_transect_header'}
    return {'SITE':'','TRANSECT':'','status':'unrecognized_header'}


def _fish_page_text_support(cell, value, original_export_policy=None):
    page_text=re.sub(r'\s+',' ',str(cell.get('text_page') or '').strip())
    candidate=re.sub(r'\s+',' ',str(value or '').strip())
    if not page_text or page_text!=candidate:return False
    if original_export_policy is None:return True
    page_confidence=float(cell.get('conf_page') or 0)
    page_cell={'text':page_text,'text_page':page_text,'text_cell':'','conf':page_confidence,
               'conf_page':page_confidence,'conf_cell':0,'source':'page_ocr'}
    accepted,_,_=confidence_decide(page_cell,original_export_policy)
    return accepted==page_text


def _detritus_transect_footer(values):
    pattern=re.compile(r'\s*DETritus\b[\s:;,.-]*T\s*#\s*\d*[\s:;,.-]*\s*',re.I)
    texts=[str(value or '').strip() for value in values]
    if any(pattern.fullmatch(text) for text in texts):return True
    for index,text in enumerate(texts[:-1]):
        if text and texts[index+1] and pattern.fullmatch(f'{text} {texts[index+1]}'):return True
    return False


def interpret(df,run_dir,survey,header,profiles,survey_codes,include_table_top_headers=False,
              original_export_policy=None, site_authority=None):
    """Return long-form observations plus explicit source-column routes for evaluation."""
    pages={};tables={};audit=[];routes={};output=[];frond_sections={};header_contexts={}
    include_table_top_headers = survey in TABLE_TOP_HEADER_SURVEYS
    observation_labels = KELP_OBSERVATION_LABELS if survey in {'KELP', 'BENTHIC_KELP'} else ()
    page_details = {}
    for p in page_dirs(run_dir):
        metadata,notes=page_metadata(p, include_table_top_headers, survey);pages[p.name]=metadata
        header_contexts[p.name] = scoped_header_context(p, survey)
        page_details[p.name] = {'metadata': metadata, 'evidence': notes}
        if survey == 'BENTHIC_KELP' and site_authority:
            page_details[p.name].update(site_authority=site_authority,
                                        source_boxes=load_json(p/'page_ocr.json').get('boxes', []))
        audit.append({'page':p.name,'metadata':metadata,'evidence':notes})
        for t in table_dirs(p):
            g=load_json(t/'grid_arrows.json');names,cells=grid_names(g)
            metadata_fields=metadata_table_fields(g, observation_labels)
            tables[(p.name,t.name)]={'grid':g,'names':names,'cells':cells,'page_dir':p,'table_dir':t,
                                     'metadata_only':bool(metadata_fields),'metadata_fields':sorted(metadata_fields)}
            if survey in CRYPTIC_SURVEYS and (combined := cryptic_combined_transect_columns(g)):
                tables[(p.name,t.name)].update(
                    combined_index_columns=combined,
                    combined_index_evidence=cryptic_combined_transect_evidence(g, t, combined))
            if metadata_fields:
                audit.append({'page':p.name,'table':t.name,'issue':'metadata_card_table_excluded_from_observations',
                              'fields':sorted(metadata_fields)})
    document_interpreter = DOCUMENT_INTERPRETERS.get(survey)
    if survey == 'FROND_DENSITY' and any(has_repeated_density_panels(info['grid']) for info in tables.values()):
        document_interpreter = interpret_density_records
    if document_interpreter or survey in ROW_INTERPRETERS:
        if document_interpreter:
            body_tables = {key: info for key, info in tables.items() if not info['metadata_only']}
            output, routes, details = document_interpreter(df, body_tables, page_details, header, original_export_policy)
            audit.extend(details)
        else:
            for base in df.fillna('').to_dict('records'):
                page, table = str(base['_page']), str(base['_table'])
                info = tables.get((page, table))
                if not info or info['metadata_only']:
                    continue
                records, row_routes, details = ROW_INTERPRETERS[survey](base, info, pages[page],
                                                                        original_export_policy)
                output.extend(records)
                routes.update(row_routes)
                audit.extend(details)
            if survey in {'SWATH', 'BENTHIC_SWATH'}:
                output, duplicate_audit = deduplicate_swath_observations(output, tables)
                audit.extend(duplicate_audit)
        for record in output:
            owned = json.loads(record.get('_authoritative_fields') or '[]')
            suppressed = set(json.loads(record.get('_suppress_page_metadata') or '[]'))
            for field in owned:
                target = semantic_name(field, header)
                if target and target not in record:
                    record[target] = record.get(field, '')
            for field, value in pages.get(str(record['_page']), {}).items():
                if field in header and field not in suppressed and field not in owned and not record.get(field):
                    record[field] = value
            apply_scoped_header_values(record, header_contexts.get(str(record['_page']), {}).get(str(record['_table']), {}), survey)
        out = pd.DataFrame(output) if output else df.iloc[:0].reindex(columns=[*df.columns, *[h for h in header if h not in df]])
        return _derive_dates(out, header), routes, audit
    for _,row in df.iterrows():
        page,table=str(row['_page']),str(row['_table']);info=tables.get((page,table))
        if not info:continue
        if info.get('metadata_only'):continue
        g,names,cells=info['grid'],info['names'],info['cells'];r=int(row['_row']);base=row.to_dict()
        for col in names.values():
            dst=semantic_name(col,header)
            if survey in CRYPTIC_SURVEYS:
                alias = cryptic_field_alias(col, survey)
                if alias and (alias != 'SIZE' or survey == 'BENTHIC_CRYPTIC_FISH'):
                    dst = alias
            if dst and dst!=col and str(base.get(col,'')):
                if not str(base.get(dst,'')):base[dst]=base[col]
                routes[f'{page}/{table}/{col}']=dst
        for field,value in pages[page].items():
            if survey in {'QUAD', 'BENTHIC_QUADS'} and field in {'SITE', 'TRANSECT'}:
                continue
            if survey in CRYPTIC_SURVEYS and field == 'SITE':
                continue
            if field in header and not str(base.get(field,'')):base[field]=value
        apply_scoped_header_values(base, header_contexts.get(page, {}).get(table, {}), survey)
        if survey in CRYPTIC_SURVEYS:
            site, block_id, site_evidence = _cryptic_page_site_context(
                info['page_dir'], info['table_dir'], g, r)
            base['_source_site_block_id'] = block_id
            base['_site_value_evidence'] = json.dumps(site_evidence, ensure_ascii=False)
            if site and 'SITE' in header:
                base['SITE'] = site
            if info.get('combined_index_columns'):
                evidence = info['combined_index_evidence']
                boxes = evidence.get('numeric_transect_boxes_by_row', {}).get(r, [])
                base['TRANSECT'] = str(boxes[0]['text']).strip() if len(boxes) == 1 else ''
                base['_authoritative_fields'] = json.dumps(['TRANSECT'])
                base['_cryptic_combined_transect_source'] = json.dumps({
                    'method': 'split_printed_index_and_transect_by_page_ocr_geometry',
                    'status': ('one_separate_body_box' if len(boxes) == 1 else
                               'multiple_separate_body_boxes' if boxes else 'no_separate_body_box'),
                    'excluded_mixed_grid_columns': sorted(info['combined_index_columns']),
                    'source_body_ocr_boxes': boxes,
                    'source_index_header_box': evidence.get('source_index_header_box'),
                    'source_transect_header_box': evidence.get('source_transect_header_box'),
                }, ensure_ascii=False)
        if survey in ('FISH','BENTHIC_FISH'):
            description=str(base.get('TRANSECT','')).strip()
            if description and not re.fullmatch(r'\d+',description):
                base['SOURCE_DESCRIPTION']=description
                base['TRANSECT']=pages[page].get('TRANSECT','')
        if survey=='FROND_LOSS':
            loss_fields = frond_loss_columns(names)
            if 'PLANT_TAG' in names.values() and 'PLANT' in names.values():
                base['GRAPH_PLANT'] = base.get('PLANT', '')
                base['PLANT'] = row.get('PLANT_TAG', '')
                for target in header:
                    if norm_label(target) in {'PLANT', 'PLANT_TAG'}:
                        base[target] = base['PLANT']
                base['_authoritative_fields'] = json.dumps(['PLANT'])
                base['_field_source_columns'] = json.dumps({
                    field: {'source_column': names[column], 'grid_column': column}
                    for field, column in loss_fields.items() if column is not None})
            sections=set()
            for name in names.values():
                m=re.fullmatch(r'\s*TRANSECT\s*([0-9]+|I{1,3})\s*',str(row.get(name,'')),re.I)
                if m:sections.add(str(len(m[1])) if set(m[1].upper())=={'I'} else m[1])
            if len(sections)==1:frond_sections[(page,table)]=next(iter(sections))
            if not str(base.get('TRANSECT','')) and (page,table) in frond_sections:base['TRANSECT']=frond_sections[(page,table)]
        if survey in ('QUAD','BENTHIC_QUADS'):
            species=next((n for n in names.values() if norm_label(n)=='SP_CODE'),None)
            species_column=next((ci for ci,n in names.items() if norm_label(n)=='SP_CODE'),None)
            row_cells=[str(cells.get((r,ci),{}).get('text','')).strip() for ci in range(g['n_cols'])]
            if _detritus_transect_footer(row_cells):
                audit.append({'page':page,'table':table,'row':r,'issue':'non_observation_quad_row',
                              'reason':'detritus_transect_footer','source_text':' | '.join(value for value in row_cells if value)})
                continue
            if not species:
                audit.append({'page':page,'table':table,'row':r,'issue':'non_observation_quad_row',
                              'reason':'quad_table_without_species_column'})
                continue
            species_value=str(row.get(species,'')).strip()
            panel_values=[]
            for ci,n in names.items():
                if not re.fullmatch(r'COUNT(?:_\d+)?',n):continue
                sj=ci+1;sn=names.get(sj,'')
                if not re.fullmatch(r'SIZE(?:_\d+)?',sn):continue
                count,size=str(row.get(n,'')),str(row.get(sn,''))
                if count in ('','.','-') and size in ('','.','-'):continue
                panel_values.append((ci,sj,n,sn,count,size))
            if not species_value or not panel_values:
                audit.append({'page':page,'table':table,'row':r,'issue':'non_observation_quad_row',
                              'reason':'quad_row_without_species_code' if not species_value else 'quad_species_row_without_measurement_entries',
                              'species':species_value,'source_texts':row_cells})
                continue
            for ci,sj,n,sn,count,size in panel_values:
                panel=' '.join(cells.get((g['header_row']-1,j),{}).get('text','') for j in (ci,sj)).upper()
                annual_quad = survey == 'BENTHIC_QUADS'
                heading_pattern = (r'\s*Q\s*(\d+)(?:\s+|\s*-\s*)(OFF|OUT|ON|IN|O|I)\s*'
                                   if annual_quad else r'\s*Q\s*(\d+)\s+(OFF|ON|IN)\s*')
                match=re.fullmatch(heading_pattern,panel)
                def source_cell(column):
                    source_cell = cells.get((r, column), {})
                    return {'source_column': names[column], 'grid_column': column,
                            'source': 'grid_cell', 'bbox': source_cell.get('bbox')}

                item=base.copy();item.update(SP_CODE=species_value,COUNT=count or '.',SIZE=size or '.',
                    QUAD=match[1] if match else '',SIDE=('O' if match[2]=='OFF' else 'I') if match else '',
                    _source_columns=json.dumps([species,n,sn]),_panel_column=n,
                    _authoritative_fields=json.dumps(['SP_CODE','COUNT','SIZE']),
                    _field_source_columns=json.dumps({
                        'SP_CODE': source_cell(species_column),
                        'COUNT': source_cell(ci),
                        'SIZE': source_cell(sj),
                    }, ensure_ascii=False))
                if match and annual_quad:
                    item['SIDE'] = ANNUAL_QUAD_SIDE_MAP[match[2]]
                    item['_quad_side_source'] = json.dumps({'method': 'quad_panel_header', 'source_row': g['header_row'] - 1,
                                                            'source_columns': [ci, sj], 'source_text': panel,
                                                            'source_literal_value': match[2]})
                if not match:audit.append({'page':page,'table':table,'row':r,'issue':'unresolved_Quad_panel_label','panel_text':panel})
                for source,destination in ((species,'SP_CODE'),(n,'COUNT'),(sn,'SIZE')):routes[f'{page}/{table}/{source}']=destination
                output.append(item)
        elif survey=='BCE_COMMUNITY':
            panel_columns={}
            for ci in range(g['n_cols']):
                labels=[(hr,str(cells.get((hr,ci),{}).get('text','')).strip().upper()) for hr in range(g['header_row']+1)]
                direction=next(((hr,label) for hr,label in reversed(labels) if label in {'N','E','S','W'}),None)
                if direction:panel_columns[ci]=direction
            plot_col=next((ci for ci in range(g['n_cols']) if any(
                re.search(r'\bPLOT(?:S)?\b',str(cells.get((hr,ci),{}).get('text','')),re.I)
                for hr in range(g['header_row']+1))),None)
            code_col=next((ci for ci in range(g['n_cols']) if any(
                norm_label(cells.get((hr,ci),{}).get('text','')) in {'CODE','SPECIES_CODE'}
                for hr in range(g['header_row']+1))),None)
            plot_field=names.get(plot_col,'')
            code_field=names.get(code_col,'')
            species=str(row.get(code_field,'') or base.get('SP_CODE','')).strip()
            plot=str(row.get(plot_field,'')).strip() if plot_field else ''
            source_fields=[field for field in (plot_field,code_field) if field]
            field_sources = {field: {'source_column': names[col], 'grid_column': col}
                             for field,col in [('PLOT', plot_col), ('SP_CODE', code_col)] if col is not None}
            if 'SP_CODE' not in field_sources and 'SP_CODE' in names.values():
                source_col = next(col for col, name in names.items() if name == 'SP_CODE')
                field_sources['SP_CODE'] = {'source_column': 'SP_CODE', 'grid_column': source_col}
            base.update(PLOT=plot, SP_CODE=species, COUNT='', SIZE='', TRANSECT='', SOURCE_ENTRY='',
                        _authoritative_fields=json.dumps(['COUNT','SIZE','TRANSECT','SP_CODE','PLOT','SOURCE_ENTRY']))
            emitted=False
            for ci,(heading_row,direction) in panel_columns.items():
                field=names.get(ci,'')
                if not field:continue
                entry=str(row.get(field,'')).strip()
                if not entry:continue
                pairs=fish_values(entry)
                panel_sources = {**field_sources,
                                 'TRANSECT': {'source': 'panel_header', 'source_column': field, 'grid_column': ci,
                                              'source_row': heading_row, 'source_text': direction}}
                panel_sources.update({target: {'source_column': field, 'grid_column': ci}
                                      for target in ('COUNT','SIZE','SOURCE_ENTRY')})
                panel_item=base.copy()
                panel_item.update(TRANSECT=direction,SOURCE_ENTRY=entry,
                                  _source_columns=json.dumps(source_fields+[field],ensure_ascii=False),
                                  _field_source_columns=json.dumps(panel_sources,ensure_ascii=False))
                if pairs is None or not species:
                    panel_item['_interpretation_status'] = 'missing_bce_species_code' if not species else 'unparsed_bce_count_size'
                    output.append(panel_item);emitted=True
                    audit.append({'page':page,'table':table,'row':r,
                                  'issue':'missing_bce_species_code' if not species else 'unparsed_bce_count_size',
                                  'panel':direction,'value':entry})
                    continue
                for count,size in pairs:
                    item=panel_item.copy()
                    item.update(COUNT=count, SIZE=size)
                    filled_from=json.loads(str(row.get('_filled_from','') or '{}'))
                    if plot_field in filled_from:filled_from['PLOT']=filled_from.pop(plot_field)
                    if filled_from:item['_filled_from']=json.dumps(filled_from,ensure_ascii=False)
                    output.append(item);emitted=True
                routes[f'{page}/{table}/{field}']='COUNT/SIZE by panel direction'
            if not emitted:
                audit.append({'page':page,'table':table,'row':r,'issue':'non_observation_bce_row_without_direction_entry',
                              'reason':'no_entry_in_recognized_direction_columns', 'source_species':species,
                              'source_plot':plot, 'recognized_direction_columns':list(panel_columns)})
            if code_field:routes[f'{page}/{table}/{code_field}']='SP_CODE'
            if plot_field:routes[f'{page}/{table}/{plot_field}']='PLOT'
        elif survey in ('FISH','BENTHIC_FISH'):
            annual = survey == 'BENTHIC_FISH'
            support=Counter()
            for c in g['cells']:
                if c['row']>g['header_row'] and c.get('text','').upper() in survey_codes:support[c['col']]+=1
            if not support or max(support.values())<2:
                if annual:
                    audit.append({'page':page, 'table':table, 'row':r,
                                  'issue':'non_observation_annual_fish_species_column_unresolved'})
                continue
            code_col=max(support,key=support.get);species=str(row.get(names[code_col],'')).strip()
            species_rows=[source_row for source_row in range(g['header_row']+1,g['n_rows'])
                          if str(cells.get((source_row,code_col),{}).get('text','')).strip().upper() in survey_codes]
            panel_columns={}
            for ci in range(code_col+1,g['n_cols']):
                panel_header=str(cells.get((g['header_row'],ci),{}).get('text','')).strip()
                has_entries=any(str(cells.get((source_row,ci),{}).get('text','')).strip()
                                for source_row in species_rows)
                if panel_header or has_entries:
                    panel_columns[ci]=panel_header
            multi_panel=len(panel_columns)>1
            if annual and species.upper() not in survey_codes:
                audit.append({'page':page, 'table':table, 'row':r,
                              'issue':'non_observation_annual_fish_species_code_unresolved',
                              'raw_species_literal':species, 'code_column':code_col})
                continue
            if annual and not multi_panel and not any(re.fullmatch(r'[0-9]*[1-9][0-9]*', name)
                                                      for name in panel_columns.values()):
                audit.append({'page':page, 'table':table, 'row':r,
                              'issue':'non_observation_annual_fish_panel_geometry_unresolved',
                              'panel_columns':panel_columns})
                continue
            site = pages[page].get('SITE','')
            if annual and not any(entry.get('field') == 'SITE' and entry.get('accepted') == site
                                  and any(c.get('method') == 'labeled_card_table_row' for c in entry.get('candidates', []))
                                  for entry in page_details[page]['evidence']):
                site = ''
            panel_contexts={ci:_fish_panel_header_context(text,site,multi_panel,annual)
                            for ci,text in panel_columns.items()}
            if multi_panel:
                audit.append({'page':page,'table':table,'row':r,'issue':'fish_panel_context_scoped',
                              'suppress_page_metadata_fields':['TRANSECT'] if annual else ['SITE','TRANSECT'],
                              'panel_headers':[{'column':ci,'text':panel_columns[ci],**panel_contexts[ci]}
                                               for ci in sorted(panel_columns)]})
            for ci,context in panel_contexts.items():
                if context['status']=='unrecognized_header':
                    audit.append({'page':page,'table':table,'row':r,'issue':'unresolved_fish_panel_header',
                                  'column':ci,'panel_header':panel_columns[ci]})
            if not species:continue
            emitted=False
            for ci in sorted(panel_columns):
                n=names[ci];entry=str(row.get(n,'')).strip()
                panel_cell=dict(cells.get((r,ci),{}))
                if annual and panel_cell.get('panel_geometry_status') == 'unresolved_annual_fish_divider':
                    audit.append({'page':page, 'table':table, 'row':r, 'column':ci,
                                  'issue':'unresolved_annual_fish_row_panel_geometry'})
                    continue
                raw_panel_entry=str(panel_cell.get('text') or entry).strip()
                if raw_panel_entry:
                    routes[f'{page}/{table}/{n}']='SOURCE_ENTRY'
                    routes[f'{page}/{table}/{names[code_col]}']='SP_CODE'
                if original_export_policy is not None:
                    if not str(panel_cell.get('text') or '').strip():panel_cell['text']=raw_panel_entry
                    selected_entry,policy_state,policy_threshold=confidence_decide(panel_cell,original_export_policy)
                    if not selected_entry:
                        if raw_panel_entry:
                            audit.append({'page':page,'table':table,'row':r,'issue':'fish_entry_excluded',
                                          'reason':'original_confidence_policy_rejected_or_blank',
                                          'column':n,'value':raw_panel_entry,'policy_state':policy_state,
                                          'policy_threshold':policy_threshold,'confidence':panel_cell.get('conf',0),
                                          'page_ocr_text':panel_cell.get('text_page','')})
                        continue
                    entry=str(selected_entry).strip()
                else:
                    policy_state='not_applied'
                    panel_cell.setdefault('text',entry)
                if not entry:continue
                page_supported=_fish_page_text_support(panel_cell,entry,original_export_policy)
                pairs=fish_values(entry)
                if pairs is None and original_export_policy is not None and not page_supported:
                    audit.append({'page':page,'table':table,'row':r,'issue':'fish_entry_excluded',
                                  'reason':'unparsed_cell_only_without_page_ocr_support','column':n,
                                  'value':entry,'page_ocr_text':panel_cell.get('text_page',''),
                                  'policy_state':policy_state,'confidence':panel_cell.get('conf',0)})
                    continue
                if (entry=='1' and original_export_policy is not None and not page_supported and
                        float(panel_cell.get('conf') or 0)<float(original_export_policy.get('conf_review',1.0))):
                    audit.append({'page':page,'table':table,'row':r,'issue':'fish_entry_excluded',
                                  'reason':'ambiguous_cell_only_singleton_one_below_review_threshold',
                                  'column':n,'value':entry,'confidence':panel_cell.get('conf',0),
                                  'review_threshold':original_export_policy.get('conf_review',1.0),
                                  'policy_state':policy_state})
                    continue
                context=panel_contexts[ci]
                heading=panel_columns[ci]
                if annual:
                    entry_routes = {field: {'source_column': n, 'grid_column': ci} for field in ('SOURCE_ENTRY', 'COUNT', 'SIZE')}
                    entry_routes['SP_CODE'] = {'source_column': names[code_col], 'grid_column': code_col}
                    entry_routes['TRANSECT'] = {'source_column': n, 'grid_column': None, 'source': 'panel_header',
                                                'source_header_row': g['header_row'], 'source_header_grid_column': ci,
                                                'source_text': heading}
                    if site:
                        entry_routes['SITE'] = {'source_column':'page_metadata:SITE','grid_column':None,
                                                'source':'page_metadata','source_text':site}
                    base = {**base,
                            '_authoritative_fields': json.dumps(['TRANSECT', 'SITE', 'SP_CODE', 'SOURCE_ENTRY', 'COUNT', 'SIZE']),
                            '_field_source_columns': json.dumps(entry_routes),
                            '_suppress_page_metadata': json.dumps(['TRANSECT','SITE'])}
                if pairs is None:
                    item=base.copy();item.update(SP_CODE=species,SOURCE_ENTRY=entry,COUNT='' if annual else '.',SIZE='' if annual else '.',_interpretation_status='unparsed_fish_entry',_source_columns=json.dumps([names[code_col],n]))
                    item.update(SITE=context['SITE'],TRANSECT=context['TRANSECT'])
                    if context['status']=='unrecognized_header':item['SOURCE_SECTION_HEADER']=heading
                    output.append(item);emitted=True
                    audit.append({'page':page,'table':table,'row':r,'issue':'unparsed_fish_entry','value':entry})
                else:
                    for count,size in pairs:
                        item=base.copy();item.update(SP_CODE=species,SOURCE_ENTRY=entry,COUNT=count,SIZE=size,_source_columns=json.dumps([names[code_col],n]))
                        item.update(SITE=context['SITE'],TRANSECT=context['TRANSECT'])
                        if context['status']=='unrecognized_header':item['SOURCE_SECTION_HEADER']=heading
                        output.append(item);emitted=True
            if not emitted:
                audit.append({'page':page,'table':table,'row':r,
                              'issue':'non_observation_species_row_without_entries','species':species,
                              'reason':'no_confidence_accepted_or_page_supported_panel_entries'})
        else:
            base['_source_columns']=json.dumps(list(names.values()));output.append(base)
    if survey == 'BCE_COMMUNITY':
        output, exclusions = filter_context_only_bce_records(output)
        audit.extend(exclusions)
    out=pd.DataFrame(output)
    if out.empty and survey in {'BCE_COMMUNITY', 'BENTHIC_FISH'}:
        return df.iloc[:0].copy(),routes,audit
    if out.empty:return df.copy(),{},audit+[{'issue':'no_interpretable_observations; raw records retained'}]
    return _derive_dates(out, header), routes, audit


def _derive_dates(out, header):
    for i,row in out.iterrows():
        d=strict_date(str(row.get('DATE','')))
        if d:
            if 'YEAR' in header:out.at[i,'YEAR']=str(d.year)
            if 'MONTH' in header:out.at[i,'MONTH']=str(d.month)
    return out.fillna('')

