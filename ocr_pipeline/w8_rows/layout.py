from difflib import SequenceMatcher

import numpy as np

from ..common import norm_label

def panel_columns(grid):
    columns = grid["col_bounds"]
    header = [""] * len(columns)
    for cell in grid["cells"]:
        if cell["row"] == grid["header_row"]:
            header[cell["col"]] = norm_label(cell.get("text", ""))
    anchor = next((i for i, name in enumerate(header) if name), None)
    if anchor is None:
        return [list(range(len(columns)))]
    starts = [0]
    for j in range(anchor + 3, len(header)):
        if not header[j] or SequenceMatcher(None, header[anchor], header[j]).ratio() < .65:
            continue
        start = j - anchor
        if start <= starts[-1]:
            continue
        length = min(start, len(header) - start)
        pairs = [(header[i], header[start + i]) for i in range(length) if header[i] and header[start + i]]
        matches = sum(SequenceMatcher(None, a, b).ratio() >= .60 for a, b in pairs)
        if matches >= 3 and matches >= .65 * len(pairs):
            starts.append(start)
    panels = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(columns)
        if i + 1 < len(starts) and end > start + 1 and not header[end - 1]:
            widths = [b - a for a, b in columns[start:end - 1]]
            if widths and columns[end - 1][1] - columns[end - 1][0] >= 1.3 * float(np.median(widths)):
                end -= 1
        if end > start:
            panels.append(list(range(start, end)))
    return panels

