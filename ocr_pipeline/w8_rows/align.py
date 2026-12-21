import numpy as np

def _index_candidates(predictions, rows, grid):
    candidates = {}
    for prediction, crop in zip(predictions, rows):
        ordinal = str(crop["row"] - grid["header_row"])
        chars = [c for c in prediction["chars"] if not c["char"].isspace()]
        if len(chars) < len(ordinal) or "".join(c["char"] for c in chars[:len(ordinal)]) != ordinal:
            continue
        first = crop["columns"][0]
        a, b = grid["col_bounds"][first]
        limit = a + .40 * (b - a)
        prefix = chars[:len(ordinal)]
        if all(a <= c["x"] < limit for c in prefix):
            candidates[(crop["panel"], crop["row"])] = prefix
    counts = {}
    for crop in rows:
        counts[crop["panel"]] = counts.get(crop["panel"], 0) + 1
    supported = {p for p, n in counts.items() if sum(k[0] == p for k in candidates) >= max(4, .35 * n)}
    return {k: v for k, v in candidates.items() if k[0] in supported}


def _column_for(char, columns, bounds, ink, y1, y2):
    a, b, center = char["x1"], char["x2"], char["x"]
    width = max(1.0, b - a)
    choices = []
    for col in columns:
        left, right = bounds[col]
        overlap = max(0.0, min(b, right) - max(a, left)) / width
        if overlap > 0 or left <= center < right:
            lo, hi = max(0, int(max(a, left))), min(ink.shape[1], int(np.ceil(min(b, right))))
            top, bottom = max(0, int(y1) + 3), min(ink.shape[0], int(y2) - 3)
            mass = int(np.count_nonzero(ink[top:bottom, lo:hi])) if hi > lo and bottom > top else 0
            choices.append((col, overlap, mass))
    if not choices:
        return None, "outside_grid"
    total_ink = sum(c[2] for c in choices)
    ranked = sorted(((col, .65 * overlap + .35 * mass / total_ink if total_ink else overlap)
                     for col, overlap, mass in choices), key=lambda x: (-x[1], x[0]))
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < .22:
        return None, "boundary_ambiguous"
    return ranked[0][0], "aligned"


def align_rows(predictions, crops, grid, ink):
    if len(predictions) != len(crops):
        raise ValueError("Row prediction count differs from crop count")
    indices = _index_candidates(predictions, crops, grid)
    aligned, trace = {}, []
    for pred, crop in zip(predictions, crops):
        if (pred["row"], pred["panel"]) != (crop["row"], crop["panel"]):
            raise ValueError("Row prediction identity changed")
        removed = {c["time_start"] for c in indices.get((crop["panel"], crop["row"]), [])}
        by_col = {col: [] for col in crop["columns"]}
        uncertain = []
        y1, y2 = grid["row_bounds"][crop["row"]]
        for char in pred["chars"]:
            if char["time_start"] in removed:
                continue
            col, status = _column_for(char, crop["columns"], grid["col_bounds"], ink, y1, y2)
            if col is None:
                uncertain.append({**char, "reason": status})
            else:
                by_col[col].append(char)
        for col, chars in by_col.items():
            text = "".join(c["char"] for c in chars).strip()
            confs = [c["confidence"] for c in chars if not c["char"].isspace()]
            aligned[(crop["row"], col)] = {"text": text, "confidence": sum(confs) / len(confs) if confs else 0.0,
                                            "characters": chars}
        trace.append({"row": crop["row"], "panel": crop["panel"], "text": pred["text"],
                      "valid_width": pred["valid_width"], "padded_width": pred["padded_width"],
                      "time_steps": pred["time_steps"], "printed_index": sorted(removed), "unassigned": uncertain})
    return aligned, trace

