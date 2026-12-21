import re

from ..columns import _column_names

from ...w8_hard.engine import string_value

from .marks import cell_ink

from .rules import _carry_links, _characters, _code_proposal, _code_vocabulary, _links, _trusted_codes

def _code_change(before, stock, reading, vocabulary, support, trusted, image):
    if not vocabulary or not stock.get("bbox") or stock.get("filled_by") or stock.get("unresolved_arrow"):
        return None
    if reading.get("bbox") != stock["bbox"] or reading.get("filled_by") or reading.get("unresolved_arrow"):
        return None
    if cell_ink(image, stock["bbox"]) is None or not re.fullmatch(r"[A-Za-z0-9]{2,12}", before):
        return None
    if before.upper() in vocabulary and before != before.upper() and before.upper() in trusted:
        return before.upper(), {"catalog": True, "reading": before}
    if before.upper() in vocabulary:
        return None
    raw = string_value(reading.get("text")).strip()
    chars = _characters(reading, raw)
    if not chars or float(reading.get("conf") or 0) < .80:
        return None
    if raw.upper() in trusted and len(raw) == len(before) and sum(a != b for a, b in zip(raw.upper(), before.upper())) == 1:
        confidences = [float(c.get("confidence") or 0) for c in chars]
        if min(confidences) >= .65 and sum(confidences) / len(confidences) >= .88:
            return raw.upper(), {"catalog": True, "direct_reading": raw, "characters": chars}
    if raw.upper() != before.upper():
        return None
    found = _code_proposal(reading, raw, vocabulary, support, trusted)
    if found and found[0] != before.upper():
        return found[0], {"reading": raw, **found[1]}
    return None


def apply_code_rules(records, candidate, grids, context, row_grids=None):
    output, trace = candidate.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, fields = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        other = (row_grids or {}).get(key, {}).get("grid", {})
        row_cells = {(c["row"], c["col"]): c for c in other.get("cells", [])}
        if len(cells) != len(grid["cells"]) or len(row_cells) != len(other.get("cells", [])):
            continue
        rows = records[(records["_page"] == key[0]) & (records["_table"] == key[1])]
        if rows["_row"].duplicated().any():
            continue
        for col, field in enumerate(fields):
            vocabulary, trusted = _code_vocabulary(field, context), _trusted_codes(field, context)
            if field not in output or not vocabulary or not trusted:
                continue
            support = {}
            for _, row in rows.iterrows():
                cell = (row_cells if row_grids is not None else cells).get((int(row["_row"]), col), {})
                value = string_value(cell.get("text")).strip().upper()
                if value in vocabulary and not cell.get("filled_by"):
                    support[value] = support.get(value, 0) + 1
            for index, row in rows.iterrows():
                coord = int(row["_row"]), col
                if field in _links(output.loc[index]):
                    continue
                stock = cells.get(coord, {})
                reading = row_cells.get(coord, {}) if row_grids is not None else stock
                before = string_value(output.at[index, field])
                found = _code_change(before, stock, reading, vocabulary, support, trusted, image)
                if found:
                    value, evidence = found
                    output.at[index, field] = value
                    trace.append({"page": key[0], "table": key[1], "row": coord[0], "column": field,
                                  "physical_col": col, "before": before, "after": value,
                                  "rule": "code_with_catalog_and_reading", "evidence": evidence})
    _carry_links(candidate, output, trace)
    return output, trace

