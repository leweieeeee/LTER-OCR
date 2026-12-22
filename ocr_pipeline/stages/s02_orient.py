import cv2

import numpy as np

import re

from .. import models

from ..common import page_dirs, save_json

def _rotate_right_angle(img, angle):
    """Undo the classifier's angle (content rotated clockwise by `angle`)."""
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def estimate_skew(img, max_deg):
    """Median angle of long near-horizontal lines (table rulings, underlines)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    min_len = img.shape[1] // 4
    lines = cv2.HoughLinesP(bw, 1, np.pi / 1800, threshold=200, minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return 0.0, 0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(float):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) <= max_deg:
            angles.append(a)
    if not angles:
        return 0.0, 0
    return float(np.median(angles)), len(angles)


def _rotate_small(img, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def page_transform(raw_shape, angle, skew=0):
    """Pixel-coordinate transform matching the rotations above, for provenance/evaluation."""
    h,w=raw_shape[:2]
    matrices={0:[[1,0,0],[0,1,0]],90:[[0,1,0],[-1,0,w-1]],
              180:[[-1,0,w-1],[0,-1,h-1]],270:[[0,-1,h-1],[1,0,0]]}
    a=np.vstack([np.asarray(matrices[angle],float),[0,0,1]])
    oh,ow=(w,h) if angle in (90,270) else (h,w)
    b=np.vstack([cv2.getRotationMatrix2D((ow/2,oh/2),skew,1),[0,0,1]])
    return b@a


def orientation_evidence(img,cfg):
    """Use printed field labels, never handwriting answers, to check a weak rotation."""
    labels=set('SITE DATE TRANSECT SIDE DISTANCE COUNT SIZE SPECIES PLANT TAG FRONDS DEPTH NOTES LOCATION OLD NEW WET WT OBS CODE'.split())
    res=models.result_dict(next(iter(models.ocr_model(cfg).predict(img))))
    found=set()
    for text,score in zip(res.get('rec_texts',[]),res.get('rec_scores',[])):
        if score>=.6:found.update(set(re.findall('[A-Z]+',text.upper()))&labels)
    return {'printed_label_count':len(found),'labels':sorted(found)}


def run(run_dir, cfg, selected_pages=None):
    ocfg = cfg["orientation"]
    out = []
    for pdir in page_dirs(run_dir) if selected_pages is None else selected_pages:
        img = cv2.imread(str(pdir / "page_raw.png"))
        raw_shape=img.shape
        info = {"page": pdir.name, "right_angle": 0, "right_angle_score": None, "skew_deg": 0.0, "skew_lines": 0}
        if ocfg["use_doc_orientation_model"]:
            res = models.result_dict(next(iter(models.orientation_model(cfg).predict(img))))
            info["right_angle"] = int(res["label_names"][0])
            info["right_angle_score"] = float(res["scores"][0])
            if info['right_angle'] and info['right_angle_score'] < ocfg.get('validate_below_confidence',.8):
                candidates={angle:orientation_evidence(_rotate_right_angle(img,angle),cfg) for angle in (0,info['right_angle'])}
                proposed=info['right_angle'];gain=candidates[0]['printed_label_count']-candidates[proposed]['printed_label_count']
                if gain>=2:info['right_angle']=0
                info['rotation_validation']={'classifier_angle':proposed,'candidates':candidates,'selected_angle':info['right_angle'],
                    'needs_review':abs(gain)<2,'method':'independent_printed_label_readability'}
            img = _rotate_right_angle(img, info["right_angle"])
        if ocfg["deskew"]:
            deg, n = estimate_skew(img, ocfg["max_skew_deg"])
            info["skew_lines"] = n
            if abs(deg) >= ocfg["min_skew_deg"]:
                info["skew_deg"] = deg
                img = _rotate_small(img, deg)
        cv2.imwrite(str(pdir / "page.png"), img)
        info["height"], info["width"] = img.shape[:2]
        info['raw_to_page']=page_transform(raw_shape,info['right_angle'],info['skew_deg']).tolist()
        save_json(info, pdir / "orientation.json")
        out.append(info)
    return out

