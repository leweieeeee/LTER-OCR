import csv

import hashlib

from collections import defaultdict

from .common import ROOT

def master_codes(path=None):
    path=ROOT/'ocr_pipeline/w8_hard/species_master_snapshot.csv' if path is None else path
    with path.open(encoding='cp1252',newline='') as f:rows=list(csv.DictReader(f))
    codes={r['SP_CODE'].strip().casefold():r['SP_CODE'].strip() for r in rows if r['SP_CODE'].strip()}
    by_survey=defaultdict(set)
    for r in rows:by_survey[r['SURVEY'].strip().upper()].add(r['SP_CODE'].strip())
    return codes,by_survey,hashlib.sha256(path.read_bytes()).hexdigest()

