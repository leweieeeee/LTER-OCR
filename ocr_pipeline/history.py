KNOWN_SURVEY_FAMILIES = frozenset({
    'BCE_COMMUNITY', 'BENTHIC_CRYPTIC_FISH', 'BENTHIC_FISH', 'BENTHIC_KELP',
    'BENTHIC_QUADS', 'BENTHIC_SWATH', 'BENTHIC_UPC', 'BRUSH_INVERTEBRATES',
    'CRYPTIC_FISH', 'DETRITUS', 'FISH', 'FROND_DENSITY', 'FROND_LOSS', 'KELP',
    'QUAD', 'SWATH', 'UPC', 'URCHIN',
})


def normalize_survey_family(value):
    return str(value or '').strip().upper().replace('-', '_').replace(' ', '_').removeprefix('SBS_')
