import cv2

import numpy as np

import math

def ink_evidence(path,strict_frame_segments=False):
    """Measure ink without destroying faint central strokes or original pixels."""
    gray=path.copy() if isinstance(path,np.ndarray) else cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if gray is None:raise ValueError(f'Missing image {path}')
    h,w=gray.shape;dark=(gray<160).astype(np.uint8)*255
    faint=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,5)
    bw=cv2.bitwise_or(dark,faint);mask=np.zeros_like(bw)
    for axis,kernel in [(0,np.ones((1,max(3,math.ceil(w*.8))),np.uint8)),
                        (1,np.ones((max(3,math.ceil(h*.8)),1),np.uint8))]:
        lines=cv2.morphologyEx(dark,cv2.MORPH_OPEN,kernel)
        n,labels,stats,_=cv2.connectedComponentsWithStats(lines)
        for i in range(1,n):
            x,y,ww,hh,area=stats[i]
            edge=(y+hh<=h*.15 or y>=h*.85) if axis==0 else (x+ww<=w*.15 or x>=w*.85)
            span=(x<=2 and x+ww>=w-2) if axis==0 else (y<=2 and y+hh>=h-2)
            if edge and span:mask[labels==i]=255
    mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
    # Slightly skewed rectangle borders have no long axis-aligned pixel run.
    # Hough segments are accepted only at the outer cell frame, never through
    # the interior where a long thin genuine digit1 may occur.
    segments=cv2.HoughLinesP(dark,1,np.pi/180,threshold=max(10,round((min(h,w) if strict_frame_segments else max(h,w))*.25)),
                minLineLength=max(8,round(min(h,w)*.65)),maxLineGap=5)
    if segments is not None:
        for x1,y1,x2,y2 in segments.reshape(-1,4):
            dx=abs(x2-x1);dy=abs(y2-y1);xm=(x1+x2)/2;ym=(y1+y2)/2
            vertical=(dy>=h*.7 and dx<=dy*.1 and (xm<w*.18 or xm>w*.82))
            if strict_frame_segments:
                vertical=vertical and dy>=h*.9 and min(y1,y2)<=max(2,h*.05) and max(y1,y2)>=h-max(2,h*.05)
            if (dx>=w*.7 and dy<=dx*.1 and (ym<h*.18 or ym>h*.82)) or vertical:
                cv2.line(mask,(int(x1),int(y1)),(int(x2),int(y2)),255,5)
    cleaned=cv2.bitwise_and(bw,cv2.bitwise_not(mask))[2:-2,2:-2]
    _,_,stats,_=cv2.connectedComponentsWithStats(cleaned)
    components=[int(s[4]) for s in stats[1:] if s[4]>=6]
    return {'empty_candidate':not components,'meaningful_ink_pixels':sum(components),
            'components':len(components),'border_pixels_removed':int((mask>0).sum()),
            'method':'dark+adaptive_faint_ink; axis/Hough outer-frame masks only; min_component6px'}

