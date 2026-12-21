import re

import csv

import hashlib

from collections import defaultdict

import cv2

import numpy as np

PACKAGE = __import__("pathlib").Path(__file__).resolve().parent


def group(field):
    if re.fullmatch(r'Q\d+_(?:ON|OFF)_(?:COUNT|SIZE)',field):return field.rsplit('_',1)[-1]
    if field.endswith('_ENTRY'):return 'ENTRY'
    if field.startswith('VIS_'):return 'VIS'
    return field


def one_edit(a,b):
    if abs(len(a)-len(b))>1:return False
    if len(a)==len(b):return sum(x!=y for x,y in zip(a,b))==1
    if len(a)>len(b):a,b=b,a
    return any(a==b[:i]+b[i+1:] for i in range(len(b)))


def master_codes(path=None):
    path=PACKAGE/'species_master_snapshot.csv' if path is None else path
    with path.open(encoding='cp1252',newline='') as f:rows=list(csv.DictReader(f))
    codes={r['SP_CODE'].strip().casefold():r['SP_CODE'].strip() for r in rows if r['SP_CODE'].strip()}
    by_survey=defaultdict(set)
    for r in rows:by_survey[r['SURVEY'].strip().upper()].add(r['SP_CODE'].strip())
    return codes,by_survey,hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value,vocab):
    return vocab.get(value.casefold())


def compile_value(cell,rule,profiles,all_sites,master,survey_codes,shared,numeric_maps,cv_reads):
    field=group(cell['field']);current=cell['current'];raw=cell['raw'];role=cell['role']
    if not current.strip() or current in ('.','-'):return current,'preserve_empty_or_mark'
    if field=='SP_CODE':
        # An actual CV read valid in the authoritative master outranks a
        # historical rewrite, even if both codes happen to be valid.
        known=canonical(raw,master)
        if known:return known,'protect_master_valid_original_CV'
        known=canonical(current,master)
        if known:return known,'protect_master_valid_current'
        allowed=set(survey_codes)|set(profiles.get(field,{}).get('vocab') or {})
        vocab={v.casefold():v for v in allowed if v.casefold() in master}
    elif role=='code':
        allowed=set(profiles.get(field,{}).get('vocab') or {})
        if field=='SITE' and shared:allowed.update(all_sites)
        vocab={v.casefold():v for v in allowed}
        known=canonical(raw,vocab) or canonical(current,vocab)
        if known:return known,'casefold_valid_original_CV_or_current'
        if field=='SITE' and '/' in current:
            pieces=re.split(r'(/)',current)
            if all(p=='/' or p.strip().casefold() in vocab for p in pieces):
                return ''.join(p if p=='/' else p.replace(p.strip(),vocab[p.strip().casefold()]) for p in pieces),'casefold_valid_composite_site'
    elif role in ('int','decimal'):
        pattern=r'[+-]?\d+' if role=='int' else r'[+-]?\d+(?:\.\d+)?'
        if re.fullmatch(pattern,current):return current,'preserve_valid_number'
        choices=defaultdict(set)
        for m in numeric_maps:choices[m['from']].update(m['to'])
        mapping={c:sorted(v) for c,v in choices.items()}
        if not mapping:return current,'review_invalid_numeric_no_learned_map'
        # Only unambiguous digit-target maps transfer between numeric fields.
        proposal=''.join(mapping[c][0] if c in mapping and len(mapping[c])==1 else c for c in current)
        if proposal!=current and re.fullmatch(pattern,proposal):return proposal,'learned_numeric_optical_map'
        return current,'review_numeric_ambiguity'
    else:return current,'preserve_other_field'
    candidates={v for k,v in vocab.items() if one_edit(current.casefold(),k)}
    # Direct local CV evidence is stronger than an edit-distance hypothesis.
    supported={vocab[v.casefold()] for v in cv_reads if v.casefold() in vocab and vocab[v.casefold()] in candidates}
    if len(supported)==1:return next(iter(supported)),'localized_CV_supported_code'
    if len(supported)>1:return current,'review_conflicting_CV_codes'
    if len(candidates)==1:return next(iter(candidates)),'unique_authoritative_optical_candidate'
    return current,'review_code_ambiguity'


def strokes(image):
    gray=image.copy() if isinstance(image,np.ndarray) else cv2.imread(str(image),0)
    if gray is None:raise ValueError(str(image))
    h,w=gray.shape;dark=(gray<160).astype(np.uint8)*255
    bw=cv2.bitwise_or(dark,cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,5))
    mask=np.zeros_like(bw)
    for horizontal,kernel in [(True,np.ones((1,max(3,int(w*.8))),np.uint8)),(False,np.ones((max(3,int(h*.8)),1),np.uint8))]:
        lines=cv2.morphologyEx(dark,cv2.MORPH_OPEN,kernel)
        n,labels,stats,_=cv2.connectedComponentsWithStats(lines)
        for i in range(1,n):
            x,y,ww,hh,area=stats[i]
            edge=(y+hh<=h*.15 or y>=h*.85) if horizontal else (x+ww<=w*.15 or x>=w*.85)
            span=(x<=2 and x+ww>=w-2) if horizontal else (y<=2 and y+hh>=h-2)
            if edge and span:mask[labels==i]=255
    mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
    lines=cv2.HoughLinesP(dark,1,np.pi/180,max(10,round(max(h,w)*.25)),minLineLength=max(8,round(min(h,w)*.65)),maxLineGap=5)
    if lines is not None:
        for x1,y1,x2,y2 in lines.reshape(-1,4):
            dx=abs(x2-x1);dy=abs(y2-y1);xm=(x1+x2)/2;ym=(y1+y2)/2
            if (dx>=w*.7 and dy<=dx*.1 and (ym<h*.18 or ym>h*.82)) or (dy>=h*.7 and dx<=dy*.1 and (xm<w*.18 or xm>w*.82)):
                cv2.line(mask,(int(x1),int(y1)),(int(x2),int(y2)),255,5)
    clean=cv2.bitwise_and(bw,cv2.bitwise_not(mask));clean[:2]=0;clean[-2:]=0;clean[:,:2]=0;clean[:,-2:]=0
    n,labels,stats,_=cv2.connectedComponentsWithStats(clean)
    parts=[(i,s) for i,s in enumerate(stats[1:],1) if s[4]>=6]
    dash=False;shape={}
    if len(parts)==1:
        i,(x,y,ww,hh,area)=parts[0]
        shape={'width':int(ww),'height':int(hh),'area':int(area),'x_center_fraction':round(float((x+ww/2)/w),3),'y_center_fraction':round(float((y+hh/2)/h),3)}
        dash=bool(ww>=max(6,w*.12) and ww>=3*hh and hh<=h*.3 and .15<=(y+hh/2)/h<=.85 and .12<=(x+ww/2)/w<=.88 and area/(ww*hh)>=.35)
    return {'isolated_horizontal_mark':dash,'meaningful_components':len(parts),'shape':shape,'image_width':w,'image_height':h}


def confirmed_dash(e):
    """A horizontal candidate must also be central and shorter than the cell.

    Long cross-outs and surviving off-center frame fragments remain review
    evidence, never accepted missing-value marks.
    """
    s=e['shape']
    limit=.95 if e.get('continuation_checked',False) else .7
    return bool(not e.get('continues_across_cell',False) and e['isolated_horizontal_mark'] and s['width']<=e['image_width']*limit
        and .25<=s['x_center_fraction']<=.75 and .25<=s['y_center_fraction']<=.75)


def tag(value,r,page_prefixes=None):
    for prefix in r['identifier_prefixes']:
        # Prefix length selects the optical positions, never the tag's digits.
        m=re.fullmatch(r'([A-Za-z0-9]{'+str(len(prefix))+r'})(\s*)(\d+)',value)
        if not m or len(m[3]) not in r['identifier_digits']:continue
        if m[1].casefold()==prefix.casefold():return prefix.upper()+m[2]+m[3],'canonical_identifier_prefix'
    choices={}
    for m in r['character_map']:choices[m['from']]=m['to']
    candidates=set()
    for prefix in r['identifier_prefixes']:
        m=re.fullmatch(r'([A-Za-z0-9]{'+str(len(prefix))+r'})(\s*)(\d+)',value)
        if not m or len(m[3]) not in r['identifier_digits']:continue
        if all(a.casefold()==b.casefold() or b.casefold() in {x.casefold() for x in choices.get(a,[])} for a,b in zip(m[1],prefix)):
            candidates.add(prefix.upper()+m[2]+m[3])
    if len(candidates)==1:return next(iter(candidates)),'unique_prefix_optical_repair'
    if r.get('prefix_resolution')=='consistent_page_prefix' and page_prefixes and len(page_prefixes)==1:
        prefix=next(iter(page_prefixes))
        m=re.fullmatch(r'([A-Za-z0-9]{'+str(len(prefix))+r'})(\s*)(\d+)',value)
        if m and len(m[3]) in r['identifier_digits'] and one_edit(m[1].casefold(),prefix.casefold()):
            return prefix+m[2]+m[3],'unique_optical_prefix_supported_by_distinct_page_tags'
    return value,'review_identifier_ambiguity'


def direction(values,items,r):
    allowed={v.upper() for v in r['valid_values'] if len(v)==1 and v.isalpha()}
    if not allowed:return {}
    maps={m['from']:{x.upper() for x in m['to']} for m in r['character_map']}
    changes={};groups=defaultdict(list);active=None
    for rid,x in items:
        tr=x['transect']
        if re.fullmatch(r'\d+',tr) and not x['empty_crop']:active=tr
        if active is not None:groups[active].append(rid)
    byid=dict(items)
    valid=lambda v:v.upper() in allowed
    paired=[]
    for rs in groups.values():
        occupied=[i for i in rs if not byid[i]['empty_crop']]
        if len(occupied)==2 and {values[i].upper() for i in occupied}=={'N','S'}:paired.append(occupied)
    for rid,x in items:
        v=values[rid]
        if valid(v) or x['empty_crop'] or x.get('protected_symbol',False):continue
        # The generated structural policy applies to invalid single-digit
        # category reads even when the model's optical examples are incomplete.
        # It still needs an observed group/pair/run discriminator below.
        candidates=(maps[v]&allowed) if v in maps else allowed if len(v)==1 and v.isdigit() and r['side_context']=='transect_structure' else set()
        if not candidates:continue
        if len(candidates)==1:changes[rid]=(next(iter(candidates)),'unique_direction_optical_map');continue
        if r['side_context']!='transect_structure':continue
        rs=next((g for g in groups.values() if rid in g),[])
        occupied=[i for i in rs if not byid[i]['empty_crop']]
        labels={values[i].upper() for i in occupied if valid(values[i])}
        if len(occupied)>=3 and len(labels)==1 and labels<=candidates:
            changes[rid]=(next(iter(labels)),'same_transect_consistent_direction_group');continue
        if len(occupied)==2 and len(paired)>=2 and len(labels)==1 and allowed=={'N','S'}:
            other=next(iter(allowed-labels))
            if other in candidates:changes[rid]=(other,'independently_repeated_opposite_transect_pair');continue
        if len(occupied)==2 and 0<len(paired)<2:
            # A possible alternating pair is not a homogeneous run. One other
            # pair is insufficient evidence to choose either interpretation.
            continue
        idx=next(i for i,(k,_) in enumerate(items) if k==rid)
        left=next((values[k].upper() for k,_ in reversed(items[:idx]) if valid(values[k])),None)
        right=next((values[k].upper() for k,_ in items[idx+1:] if valid(values[k])),None)
        if left==right and left in candidates:changes[rid]=(left,'bounded_consistent_direction_run')
    return changes

