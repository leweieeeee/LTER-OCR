from .. import models

from ..common import page_dirs, save_json, table_dirs

def run(run_dir, cfg):
    model = models.cell_model(cfg)
    out = []
    for pdir in page_dirs(run_dir):
        for tdir in table_dirs(pdir):
            res = next(iter(model.predict(str(tdir / "table.png"), threshold=cfg["cells"]["threshold"], batch_size=1)))
            res.save_to_img(str(tdir / "cells.png"))
            d = models.result_dict(res)
            cells = [{"score": float(b["score"]), "bbox": [float(v) for v in b["coordinate"]]} for b in d["boxes"]]
            save_json({"n_cells": len(cells), "cells": cells}, tdir / "cells.json")
            out.append(len(cells))
    return out

