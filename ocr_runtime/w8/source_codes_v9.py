import re

from collections import Counter, defaultdict

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import cell_ink

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

from .improved_v1 import column_meaning, species_catalog

_DIGIT_LETTERS = {"0": "O", "1": "IL", "2": "Z", "3": "E", "5": "S", "6": "G", "8": "BP"}


_LETTER_CONFUSIONS = {"K": "C", "C": "K"}


_SUBSTRATE = re.compile(r"(?:INSHORE_|OFFSHORE_)?SUBSTRATE(?:_\d+)*$")


_CODE_SHAPE = re.compile(r"([A-Z0-9])([-~.])([0-9]{1,4})$")


_PREFIX_LETTERS = {**_DIGIT_LETTERS, "3": "S"}


def code_distance(raw, candidate):
    raw, candidate = raw.upper(), candidate.upper()
    if len(raw) != len(candidate) or raw == candidate:
        return None
    digits, letters = 0, 0
    for a, b in zip(raw, candidate):
        if a == b:
            continue
        if b in _DIGIT_LETTERS.get(a, ""):
            digits += 1
        elif _LETTER_CONFUSIONS.get(a) == b:
            letters += 1
        else:
            return None
    return (digits, letters) if digits <= 3 and letters <= 1 else None


def species_proposals(raw_values, catalog, vocabulary):
    valid = {str(v).upper(): str(v) for v in vocabulary if re.fullmatch(r"[A-Za-z]{2,8}", str(v))}
    for key, value in catalog.items():
        if re.fullmatch(r"[A-Za-z]{2,8}", value):
            valid[value.upper()] = value
    options, support = {}, defaultdict(set)
    for row, raw in raw_values.items():
        if not re.fullmatch(r"[A-Za-z0-9]{2,8}", raw) or raw.upper() in valid:
            continue
        matches = [key for key in valid if code_distance(raw, key) is not None]
        if len(matches) != 1:
            continue
        candidate = matches[0]
        options[row] = candidate
        support[candidate].add(raw.upper())
    return {row: (valid[candidate], sorted(support[candidate])) for row, candidate in options.items()
            if len(support[candidate]) >= 2}


def printed_index_rows(cells, col, rows, header_row):
    index_col = col + 1
    if any(string_value(cells.get((r, index_col), {}).get("text")).strip()
           for r in range(min(rows, default=header_row + 1)) if r >= header_row):
        return {}
    values = {}
    for row in sorted(rows):
        cell = cells.get((row, index_col), {})
        raw, bbox = string_value(cell.get("text")).strip(), cell.get("bbox")
        if (not bbox or not re.fullmatch(r"[1-9]\d?", raw) or float(cell.get("conf") or 0) < .80 or
                bbox[2] - bbox[0] > bbox[3] - bbox[1]):
            continue
        values[row] = int(raw)
    supported, run = {}, []
    for row, value in values.items():
        if run and (row != run[-1][0] + 1 or value != run[-1][1] + 1):
            if len(run) >= 3:
                supported.update(run)
            run = []
        run.append((row, value))
    if len(run) >= 3:
        supported.update(run)
    return supported


def index_suffix(raw, row, col, cells, boxes, indexes):
    if row not in indexes:
        return raw, None
    number = str(indexes[row])
    target, neighbor = cells.get((row, col), {}), cells.get((row, col + 1), {})
    if not raw.endswith(number) or not target.get("bbox") or not neighbor.get("bbox"):
        return raw, None
    x0, y0, x1, y1 = target["bbox"]
    n0, _, n1, _ = neighbor["bbox"]
    matching = []
    for box in boxes:
        if string_value(box.get("text")).strip().upper() != raw.upper() or not box.get("bbox"):
            continue
        a, b, c, d = box["bbox"]
        if a >= x0 - 5 and a < x1 and x1 + .25 * (n1 - n0) <= c <= n1 + 2 and y0 <= (b + d) / 2 <= y1:
            matching.append(box)
    if len(matching) != 1:
        return raw, None
    return raw[:-len(number)], {"printed_index": number, "index_col": col + 1, "box": matching[0]["bbox"]}


def substrate_proposals(raw_values, cells=None, col=None, rows=None, header_row=None, boxes=()):
    anchors = Counter()
    for raw in raw_values.values():
        match = _CODE_SHAPE.fullmatch(raw.upper())
        if match and match[1].isalpha():
            anchors[match[1]] += 1
    indexes = printed_index_rows(cells, col, rows, header_row) if cells is not None else {}
    result = {}
    for row, raw in raw_values.items():
        trimmed, index_evidence = index_suffix(raw, row, col, cells, boxes, indexes) if cells is not None else (raw, None)
        match = _CODE_SHAPE.fullmatch(trimmed.upper())
        if not match:
            continue
        if match[1].isalpha():
            if not index_evidence or anchors[match[1]] < 2:
                continue
            prefix = match[1]
        else:
            options = [letter for letter in anchors if letter in _PREFIX_LETTERS.get(match[1], "") and anchors[letter] >= 2]
            if len(options) != 1 or not index_evidence and match[2] != "-":
                continue
            prefix = options[0]
        result[row] = (f"{prefix}-{match[3]}", {"prefix_anchors": anchors[prefix], "index": index_evidence})
    return result


def apply_source_codes(frame, grids, context):
    output, trace = frame.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        meanings, counts = column_meaning(grid), Counter(names)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        for col, field in enumerate(names):
            species = meanings[col]["meaning"] == "species_code"
            substrate = bool(_SUBSTRATE.fullmatch(field))
            if not (species or substrate) or counts[field] != 1 or field not in output:
                continue
            raw_values = {}
            for row, index in rows.items():
                cell = cells.get((row, col), {})
                raw = string_value(cell.get("text")).strip()
                before = string_value(output.at[index, field]).strip()
                if (not cell.get("bbox") or cell.get("split") or cell.get("filled_by") or cell.get("unresolved_arrow") or
                        field in _links(output.loc[index]) or not raw or before != raw or
                        float(cell.get("conf") or 0) < .70 or cell_ink(image, cell["bbox"]) is None):
                    continue
                raw_values[row] = raw
            if species:
                vocab = (context.get("codebook") or {}).get("SP_CODE") or []
                proposals = species_proposals(raw_values, species_catalog(), vocab)
                if any(str(v).upper() == "NF" for v in vocab):
                    proposals.update({row: ("NF", ["unspaced_no_fish"])
                                      for row, raw in raw_values.items() if raw.upper() == "NOFISH"})
            else:
                proposals = substrate_proposals(raw_values, cells, col, rows, grid["header_row"], payload["ocr"].get("boxes", []))
            for row, (value, evidence) in proposals.items():
                index = rows[row]
                before = string_value(output.at[index, field]).strip()
                if before == value:
                    continue
                output.at[index, field] = value
                trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                              "before": before, "after": value, "rule": "supported_code_source", "evidence": evidence})
    _carry_links(frame, output, trace)
    return output, trace

