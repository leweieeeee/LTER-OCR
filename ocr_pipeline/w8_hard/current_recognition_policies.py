import re

from datetime import date

from . import current_corrections_support as old

def strict_date(v):
    m=re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})",v.strip())
    if not m:return None
    mm,dd,yy=map(int,m.groups());yy=yy+2000 if len(m[3])==2 else yy
    try:return date(yy,mm,dd)
    except ValueError:return None


def numeric(raw, typ):
    """RR-02: punctuation is information; history is not a magnitude constraint."""
    v=raw.strip()
    if not v or v=='.': return raw,'preserve_empty_or_missing',None
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?',v):
        return raw,'preserve_valid_number',None
    if re.fullmatch(r'\d+(?:\s*[,;]\s*\d+)+|\d+\s*-\s*\d+',v):
        return raw,'preserve_numeric_list_or_range','REVIEW_numeric_expression_no_expansion'
    if v in old.DASHES: return raw,'preserve_mark','REVIEW_missing_or_cancellation_mark'
    # Only zero/one optical confusions. Brackets, g, T, B and S can be
    # meaningful notation or letters, so they are never unconditional digits.
    candidate=v.translate(str.maketrans({'O':'0','o':'0','I':'1','l':'1','|':'1'}))
    if candidate!=v and re.fullmatch(r'\d+(?:\.\d+)?',candidate):
        return candidate,'numeric_zero_one_confusion',None
    return raw,'preserve_unparsed_number','REVIEW_unparsed_number'


def dates(raw):
    """RR-03: retain valid dates; fix separators only for a unique calendar date.

    No filename month, column majority, historical mode, or confidence ranking
    can select between different valid dates. All parser candidates compete.
    """
    if not raw.strip(): return raw,'preserve_empty',None
    if strict_date(raw): return raw,'preserve_valid_date',None
    if re.fullmatch(r'\d{1,2}/\d{1,2}/(?:\d{2}|\d{4})',raw.strip()):
        return raw,'preserve_invalid_calendar_inscription','REVIEW_invalid_calendar_do_not_drop_digits'
    if not re.fullmatch(r'[\d/\-.\sOoIlSs]+',raw):
        return raw,'preserve_non_date_text','REVIEW_unparseable_date'
    clean=raw.strip().translate(str.maketrans({'O':'0','o':'0','I':'1','l':'1','S':'5','s':'5'}))
    candidates=old._date_candidates(clean)
    unique={(m,d,y) for m,d,y,_,_ in candidates}
    if len(unique)!=1:
        return raw,'preserve_ambiguous_date',f'REVIEW_date_candidates={len(unique)}'
    mm,dd,yy=next(iter(unique))
    # Keep a visibly present four-digit year; otherwise retain two-digit style.
    year=str(yy) if clean.endswith(str(yy)) else str(yy%100).zfill(2)
    return f'{mm}/{dd}/{year}','unique_calendar_separator_repair',None


def codes(raw, field, prof):
    """RR-04: closed categories allow unique optical repairs; IDs remain open.

    Frequency cannot create truth. Preserve marks and valid new plant/tag IDs.
    History values containing digits indicate identifiers, not a closed codebook.
    """
    if not raw.strip(): return raw,'preserve_empty',None
    if raw.strip() in old.DASHES or raw.strip()=='.':
        return raw,'preserve_code_mark',None
    vocab=(prof or {}).get('vocab') or {}
    if field in ('OLD','NEW') or any(re.search(r'\d',v) for v in vocab):
        return raw,'preserve_open_identifier',None
    up=raw.upper().strip()
    if not vocab: return raw,'preserve_unprofiled_code','REVIEW_no_same_survey_codebook'
    if up in vocab: return up,'exact_codebook_entry',None
    ranked=sorted((old.weighted_distance(up,v),v) for v in vocab)
    best,candidate=ranked[0]
    margin=ranked[1][0]-best if len(ranked)>1 else float('inf')
    if best<=0.5 and margin>=0.4:
        return candidate,'unique_optical_code_repair',None
    return raw,'preserve_unknown_or_ambiguous_code','REVIEW_codebook_mismatch'


def scalar_grammar(raw, typ, confidence, cfg):
    """RR-05: balanced numeric enclosures are markup, not extra digits.

    Only scalar measurements/counts enter here. Fish count(size) grammar,
    one-sided brackets, minus signs, lists, and missing marks stay literal.
    S/5 is allowed only in a decimal token with another visible digit.
    """
    enclosure=re.fullmatch(r'\((\d+(?:\.\d+)?)\)',raw.strip())
    if enclosure:
        return enclosure[1],'balanced_scalar_enclosure',None
    if re.fullmatch(r'[\dS]+\.[\dS]+',raw.strip()) and raw.count('S')==1 and re.search(r'\d',raw):
        return raw.replace('S','5'),'embedded_decimal_S_to_5',None
    value,rule,flag=numeric(raw,typ)
    if not flag and confidence<cfg['export']['conf_review']:
        flag='REVIEW_low_confidence_kept_literal'
    return value,rule,flag

