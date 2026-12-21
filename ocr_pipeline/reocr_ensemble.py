from collections import defaultdict

import hashlib

import cv2

from . import models

from .null_policy import key

VIEWS=('original_pad6','tight_pad2','clahe_pad6','loose_pad10','grayscale_pad6',
       'upscale_150','unsharp','adaptive_threshold','rotate_plus075','rotate_minus075')


def crop_view(clean,bbox,name):
    x1,y1,x2,y2=map(int,bbox);pad=2 if name=='tight_pad2' else 10 if name=='loose_pad10' else 6
    crop=clean[max(0,y1-pad):y2+pad,max(0,x1-pad):x2+pad]
    if crop.size==0 or min(crop.shape[:2])<7 or x2<=x1 or y2<=y1:return None
    crop=crop.copy()
    if name in ('clahe_pad6','grayscale_pad6','adaptive_threshold'):
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        if name=='clahe_pad6':gray=cv2.createCLAHE(clipLimit=2,tileGridSize=(4,4)).apply(gray)
        if name=='adaptive_threshold':gray=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,25,9)
        crop=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    elif name=='upscale_150':crop=cv2.resize(crop,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
    elif name=='unsharp':crop=cv2.addWeighted(crop,1.5,cv2.GaussianBlur(crop,(0,0),1),-.5,0)
    elif name.startswith('rotate_'):
        h,w=crop.shape[:2];angle=.75 if name=='rotate_plus075' else -.75
        matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
        crop=cv2.warpAffine(crop,matrix,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    return crop


def recognize_views(img,mask,cells,cfg,passes=10,identical=False,predictor=None):
    if passes not in (1,3,10):raise ValueError('Supported recognition pass counts: 1, 3, 10')
    rec=predictor if predictor is not None else models.recognition_model(cfg)
    clean=img.copy();clean[mask>0]=255;output={i:[] for i in range(len(cells))}
    for number in range(passes):
        name='original_pad6' if identical else VIEWS[number]
        crops=[];indices=[];hashes=[]
        for i,cell in enumerate(cells):
            crop=crop_view(clean,cell['bbox'],name)
            if crop is not None:
                crops.append(crop);indices.append(i);hashes.append(hashlib.sha256(crop.tobytes()).hexdigest())
        predictions=list(rec.predict(input=crops,batch_size=16)) if crops else []
        if len(predictions)!=len(indices):raise RuntimeError(f'Repeated OCR returned {len(predictions)} predictions for {len(indices)} crops')
        for i,pred,sha in zip(indices,predictions,hashes):
            p=models.result_dict(pred)
            output[i].append({'pass':number+1,'view':name,'text':str(p.get('rec_text','')),
                'confidence':float(p.get('rec_score',0)),'crop_sha256':sha})
    return output


def select(cell,candidates,policy='consensus',pass_rate=.5):
    if policy not in ('consensus','max_confidence'):raise ValueError('Unknown OCR selection policy')
    if not candidates:return {'text':cell.get('text_page',''),'conf':cell.get('conf_page',0),'source':'page_ocr','ensemble_votes':0,'ensemble_total':0}
    groups=defaultdict(list)
    for c in candidates:groups[key(c['text'])].append(c)
    if policy=='consensus':
        token,group=max(groups.items(),key=lambda pair:(len(pair[1]),sum(c['confidence'] for c in pair[1])/len(pair[1]),
            max(c['confidence'] for c in pair[1]),pair[0]==key(cell.get('text_page',''))))
        chosen=max(group,key=lambda c:c['confidence'])
        text='' if token=='' else chosen['text'].strip()
        source='cell_reocr_consensus'
    else:
        chosen=max(candidates,key=lambda c:c['confidence']);group=groups[key(chosen['text'])]
        prefer_crop=bool(cell.get('split')) and chosen['confidence']>=pass_rate
        if cell.get('text_page') and cell.get('conf_page',0)>=chosen['confidence'] and not prefer_crop:
            return {'text':cell['text_page'],'conf':cell['conf_page'],'source':'page_ocr','ensemble_votes':0,'ensemble_total':len(candidates)}
        text=chosen['text'].strip();source='cell_reocr_max_confidence'
    return {'text':text,'conf':chosen['confidence'],'source':source,'text_cell':text,'conf_cell':chosen['confidence'],
        'ensemble_votes':len(group),'ensemble_total':len(candidates),
        'ensemble_mean_score':sum(c['confidence'] for c in group)/len(group),'ensemble_selected_view':chosen['view']}

