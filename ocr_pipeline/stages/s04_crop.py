import cv2

from ..common import clear_dir, load_json, page_dirs, save_json

def run(run_dir, cfg):
    lcfg = cfg["layout"]
    pad = lcfg["table_padding_px"]
    out = []
    for pdir in page_dirs(run_dir):
        img = cv2.imread(str(pdir / "page.png"))
        h, w = img.shape[:2]
        boxes = [b for b in load_json(pdir / "layout.json")["boxes"] if b["label"] in lcfg["table_labels"]]
        boxes.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        fallback = False
        if not boxes:
            boxes = [{"label": "page_fallback", "score": 0.0, "bbox": [0, 0, w, h]}]
            fallback = True
        for old in pdir.glob("table_*"):
            clear_dir(old)
            old.rmdir()
        for k, b in enumerate(boxes):
            x1, y1, x2, y2 = b["bbox"]
            x1, y1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
            x2, y2 = min(w, int(x2) + pad), min(h, int(y2) + pad)
            tdir = pdir / f"table_{k}"
            clear_dir(tdir)
            cv2.imwrite(str(tdir / "table.png"), img[y1:y2, x1:x2])
            info = {"table": k, "offset": [x1, y1], "bbox": [x1, y1, x2, y2], "layout_score": b["score"], "fallback": fallback}
            save_json(info, tdir / "crop.json")
            out.append(info)
    return out

