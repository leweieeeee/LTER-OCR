import re

LABEL = re.compile(
    r'(?<![A-Za-z0-9_])(?P<label>DATE\s+(?:COLLECTED|SORTED)|(?:COLLECTION|COLLECTED|SORTED)\s+DATE|'
    r'OBS(?:ERVER)?[ _]+CODE|INVESTIGATOR|TRANSECT(?:S|\(S\))?|SITE|DATE|TR(?=\s|:|\d|$))', re.I)


OTHER_LABEL = re.compile(r'\b(?:PLOT(?:\(S\))?|VIS(?:IBILITY)?|DEPTH|SORTER|OBSERVER|COLLECTOR|'
                         r'UPDATED?|REV(?:ISION)?|PRINT(?:ED)?|FORM|NOTES?)\b', re.I)


ROLE_PREFIX = re.compile(r'\b(?:UPDATED?|REV(?:ISION)?|PRINT(?:ED)?|FORM|FOOTER)\s*$', re.I)


def field_for_label(label, survey):
    label = re.sub(r'[ _]+', ' ', label.strip().upper())
    if label in ('DATE COLLECTED', 'COLLECTION DATE', 'COLLECTED DATE'):
        return 'DATE_COLLECTED'
    if label in ('DATE SORTED', 'SORTED DATE'):
        return 'DATE_SORTED'
    if label in ('OBS CODE', 'OBSERVER CODE', 'INVESTIGATOR'):
        return 'OBS_CODE'
    if label in ('TRANSECT', 'TRANSECTS', 'TRANSECT(S)', 'TR'):
        return 'TRANSECT'
    if label == 'DATE' and str(survey).upper().removeprefix('SBS_') == 'BRUSH_INVERTEBRATES':
        return 'DATE_COLLECTED'
    return label


def labels_in(text, survey):
    text = str(text)
    matches = []
    for match in LABEL.finditer(text):
        if match.group().upper() == 'DATE' and ROLE_PREFIX.search(text[:match.start()]):
            continue
        if match.group().upper() == 'DATE' and re.match(r'\s*(?:UPDATED?|REV(?:ISION)?|PRINT(?:ED)?|FORM)\b',
                                                        text[match.end():], re.I):
            continue
        matches.append((field_for_label(match.group(), survey), match.start(), match.end()))
    return matches


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def column_field(text, survey):
    token = re.sub(r'[^A-Z0-9]+', ' ', str(text or '').upper()).strip()
    aliases = {'DATE': 'DATE', 'DATE COLLECTED': 'DATE_COLLECTED', 'COLLECTED DATE': 'DATE_COLLECTED',
               'COLLECTION DATE': 'DATE_COLLECTED', 'DATE SORTED': 'DATE_SORTED', 'SORTED DATE': 'DATE_SORTED',
               'SITE': 'SITE', 'TR': 'TRANSECT', 'TRANSECT': 'TRANSECT', 'TRANSECT SIDE': 'TRANSECT',
               'OBS CODE': 'OBS_CODE', 'OBSERVER CODE': 'OBS_CODE', 'INVESTIGATOR': 'OBS_CODE'}
    field = aliases.get(token)
    return field_for_label('DATE', survey) if field == 'DATE' else field

