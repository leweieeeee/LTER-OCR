import json

import pandas as pd

from ..common import load_json, norm_label, page_dirs, table_dirs

from ..null_policy import is_null

from ..confidence_policy import decide

VARIANTS = {"1_baseline": "grid_baseline.json", "2_grid_v2": "grid.json", "3_arrows": "grid_arrows.json"}


META = ["_page", "_table", "_row", "_min_conf", "_filled", "_low_conf_fields", "_filled_from", "_alts", "_confs", "_raw", "_states"]


def grid_to_records(g, cfg, page, table):
    pass_rate = cfg["export"]["conf_pass_rate"]
    review = cfg["export"]["conf_review"]
    hdr = g.get("header_row", 0)
    cells = {(c["row"], c["col"]): c for c in g["cells"]}
    names, seen = [], {}
    for col in range(g["n_cols"]):
        name = norm_label(cells.get((hdr, col), {}).get("text", "")) or f"COL_{col}"
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    recs = []
    for r in range(hdr + 1, g["n_rows"]):
        rec = {"_page": page, "_table": table, "_row": r}
        confs, filled, low, filled_from, alts, cell_conf = [], [], [], {}, {}, {}
        raw, states = {}, {}
        for col, name in enumerate(names):
            c = cells.get((r, col), {})
            text = (c.get("text") or "").strip()
            conf = c.get("conf", 0.0)
            raw[name] = text
            cell_conf[name] = round(conf, 3)
            states[name] = "arrow" if c.get("filled_by") else "accepted" if text and conf >= pass_rate else "rejected" if text else "blank"
            if text and cfg['export'].get('blank_equivalent_marks',True) and is_null(text):
                states[name]='arrow_null_mark' if c.get('filled_by') else 'explicit_null_mark'
                text=''
            else:
                text, states[name], _ = decide(c,cfg['export'])
                if states[name] in ('accepted_table_fallback','accepted_table_margin'):
                    conf=float(c.get('conf_page') or 0)
                    cell_conf[name]=round(conf,3)
            rec[name] = text
            if text:
                cell_conf[name] = round(conf, 3)
                confs.append(conf)
                if conf < review:
                    low.append(name)
            if c.get("filled_by"):
                filled.append(name)
                if name not in low:low.append(name)
                filled_from[name] = c["filled_from_row"]
            else:
                hyps = {}
                for h, hc in ((c.get("text_page"), c.get("conf_page", 0.0)), (c.get("text_cell"), c.get("conf_cell", 0.0))):
                    if h and h.strip() and h.strip() != text:
                        hyps[h.strip()] = max(hyps.get(h.strip(), 0.0), round(hc, 3))
                if hyps:
                    alts[name] = sorted(([h, hc] for h, hc in hyps.items()), key=lambda x: -x[1])
        if not any(rec[n] for n in names) and not any(raw.values()):
            continue
        rec["_min_conf"] = round(min(confs), 3) if confs else 0.0
        rec["_filled"] = ",".join(filled)
        rec["_low_conf_fields"] = ",".join(low)
        rec["_filled_from"] = json.dumps(filled_from) if filled_from else ""
        rec["_alts"] = json.dumps(alts, ensure_ascii=False) if alts else ""
        rec["_confs"] = json.dumps(cell_conf)
        rec["_raw"] = json.dumps(raw, ensure_ascii=False)
        rec["_states"] = json.dumps(states)
        recs.append(rec)
    return names, recs


def build(run_dir, cfg, variant):
    fname = VARIANTS[variant]
    all_recs, header = [], []
    for pdir in page_dirs(run_dir):
        for tdir in table_dirs(pdir):
            if not (tdir / fname).exists():
                continue
            names, recs = grid_to_records(load_json(tdir / fname), cfg, pdir.name, tdir.name)
            header = header or names
            all_recs.extend(recs)
    df = pd.DataFrame(all_recs)
    cols = [c for c in header if c in df.columns] + [c for c in df.columns if c not in header and c not in META] + \
           [c for c in META if c in df.columns]
    return df[cols] if not df.empty else df

