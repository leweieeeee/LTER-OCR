from .placement import area, intersection

def iou(a, b):
    shared = area(intersection(a, b))
    return shared / max(1, area(a)+area(b)-shared)

