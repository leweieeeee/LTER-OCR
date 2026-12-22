from .. import models

from ..common import page_dirs, save_json

def run(run_dir, cfg):
    model = models.layout_model(cfg)
    out = []
    for pdir in page_dirs(run_dir):
        res = next(iter(model.predict(str(pdir / "page.png"), threshold=cfg["layout"]["threshold"])))
        res.save_to_img(save_path=str(pdir / "layout.png"))
        d = models.result_dict(res)
        boxes = [
            {"label": b["label"], "score": float(b["score"]), "bbox": [float(v) for v in b["coordinate"]]}
            for b in d["boxes"]
        ]
        save_json({"page": pdir.name, "boxes": boxes}, pdir / "layout.json")
        out.append(boxes)
    return out

