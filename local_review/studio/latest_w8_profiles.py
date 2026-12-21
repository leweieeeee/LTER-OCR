import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from ocr_pipeline.common import norm_label
from ocr_pipeline.history import normalize_survey_family
from ocr_pipeline.w8_hard.current_survey_policies import master_codes
from ocr_pipeline.workflow import field_role

from .survey_catalog import PROFILE_DIR, identity_key


PROFILES = PROFILE_DIR / 'w8.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def frozen_profiles():
    data = json.loads(PROFILES.read_text(encoding='utf-8'))
    if data.get('format') != 1:
        raise ValueError('The W8 profile resource is invalid.')
    return data


def build_context(run, family, headers):
    identity = json.loads((Path(run) / 'pdf_identity.json').read_text(encoding='utf-8-sig'))
    pdf_hash = identity.get('pdf_sha256')
    if not isinstance(pdf_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', pdf_hash):
        raise ValueError('W8 needs a verified PDF identity for training-source exclusion.')
    family = normalize_survey_family(family)
    data = frozen_profiles()
    guarded = identity_key(pdf_hash) in data['guard_ids']
    names = {norm_label(c) for c in headers if not str(c).startswith('_')}
    ranking = []
    if not guarded:
        for priority, group in enumerate(data['families'].get(family, ())):
            normalized = {norm_label(c) for c in group['fields']}
            overlap = len(normalized & names) / max(1, len(normalized | names))
            ranking.append((overlap, -priority, group))
    ranking.sort(key=lambda item: (-item[0], -item[1]))
    if ranking and ranking[0][0] > 0:
        overlap, _, group = ranking[0]
        fields = list(group['fields'])
        profiles = {field: {**group['profiles'][field],
                            'vocab': dict(group['profiles'][field].get('vocab') or {})} for field in fields}
    else:
        overlap, fields = 0., sorted(names)
        profiles = {field: {'type': field_role(field, {}), 'vocab': {}} for field in fields}
    _, by_survey, master_hash = master_codes()
    catalog_family = 'FISH' if family == 'BENTHIC_FISH' else family
    if 'SP_CODE' in profiles:
        codes = set(profiles['SP_CODE'].get('vocab') or {}) | by_survey.get(catalog_family, set())
        profiles['SP_CODE']['vocab'] = {value: 1 for value in sorted(codes)}
    context = {'survey_family': family, 'survey': family, 'schema_header': fields,
               'field_roles': {field: field_role(field, profile) for field, profile in profiles.items()},
               'profiles': profiles, 'codebook': {field: list(profiles[field].get('vocab') or {}) for field in
                            ('SITE', 'SIDE', 'SP_CODE', 'C_P_T', 'DIR1', 'DIR2') if field in profiles},
               'context_evidence_ids': ['frozen aggregate survey profiles', 'frozen species master']}
    evidence = {'profile_resource_sha256': digest(PROFILES), 'adapter_sha256': digest(__file__),
                'species_master_sha256': master_hash, 'current_pdf_sha256': pdf_hash,
                'header_overlap': overlap, 'fallback': not bool(ranking and ranking[0][0] > 0),
                'reason': 'known_training_input' if guarded else 'frozen_aggregate_profiles'}
    return context, evidence
