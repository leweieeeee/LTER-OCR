import cv2

from .reocr_ensemble import crop_view

from .w10_stock_header_views import VIEWS

def marker_views(image, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    crop = image[max(0, y1 - 4):min(image.shape[0], y2 + 4), max(0, x1 - 4):min(image.shape[1], x2 + 4)]
    if not crop.size:
        return []
    result = []
    for orientation, rotation in (('ccw', cv2.ROTATE_90_COUNTERCLOCKWISE), ('cw', cv2.ROTATE_90_CLOCKWISE)):
        rotated = cv2.rotate(crop, rotation)
        for view in VIEWS:
            variant = crop_view(rotated, [0, 0, rotated.shape[1], rotated.shape[0]], view)
            if variant is not None:
                result.append((orientation, view, variant))
    return result

