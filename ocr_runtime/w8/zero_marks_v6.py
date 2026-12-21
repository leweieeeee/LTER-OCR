from collections import defaultdict

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import adaptive_slash, cell_ink, horizontal_mark

from .improved_v1 import column_meaning

ZERO_READS = {"0", "O", "o", "Q", "8", "6", "4", "D", "U", "Ø", "ø"}


ZERO_FIELDS = {"number", "size_count", "species_code"}


def zero_candidate(cell, image):
    if not cell.get("bbox") or cell.get("split") or cell.get("filled_by") or cell.get("unresolved_arrow"):
        return None
    raw = string_value(cell.get("text")).strip()
    if raw not in ZERO_READS:
        return None
    loop = adaptive_slash(image, cell["bbox"], True)
    plain_zero = raw == "0" and not horizontal_mark(cell_ink(image, cell["bbox"]))
    if not loop and not plain_zero:
        return None
    return {"raw": raw, "loop": loop, "plain_zero": plain_zero}


def strong_loop(evidence):
    loop = evidence.get("loop") or {}
    return loop.get("method") == "core" or (loop.get("method") == "loop" and loop.get("loop_area_ratio", 0) >= .09)


def zero_rows(grid, image):
    meanings = column_meaning(grid)
    candidates = {}
    for cell in grid["cells"]:
        row, col = cell["row"], cell["col"]
        if row <= grid["header_row"] or meanings.get(col, {}).get("meaning") not in ZERO_FIELDS:
            continue
        evidence = zero_candidate(cell, image)
        if evidence:
            candidates[row, col] = evidence
    groups = defaultdict(list)
    for row, col in sorted(candidates):
        if groups[row] and groups[row][-1][-1] == col - 1:
            groups[row][-1].append(col)
        else:
            groups[row].append([col])
    selected = {}
    for row, runs in groups.items():
        for cols in runs:
            if len(cols) < 2 or not any(candidates[row, c]["loop"] for c in cols):
                continue
            if not any(meanings[c]["meaning"] in {"number", "size_count"} for c in cols):
                continue
            for col in cols:
                selected[row, col] = {**candidates[row, col], "adjacent_columns": cols,
                                       "adjacent_fields": [meanings[c]["field"] for c in cols]}
    for col, info in meanings.items():
        if info["meaning"] not in {"number", "size_count"}:
            continue
        runs = []
        for row in sorted(r for r, c in candidates if c == col):
            if runs and runs[-1][-1] == row - 1:
                runs[-1].append(row)
            else:
                runs.append([row])
        for rows in runs:
            if (len(rows) < 3 or sum(candidates[r, col]["raw"] in {"0", "O", "o"} for r in rows) < 2 or
                    sum(strong_loop(candidates[r, col]) for r in rows) < 2):
                continue
            for row in rows:
                selected.setdefault((row, col), {**candidates[row, col], "repeated_rows": rows,
                                                 "repeated_field": info["field"]})
    return candidates, selected

