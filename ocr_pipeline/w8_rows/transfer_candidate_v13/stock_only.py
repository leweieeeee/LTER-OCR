import re

from ..columns import _column_names

from ...w8_hard.engine import string_value

from .marks import adaptive_slash, cell_ink, horizontal_mark

from .rules import _LIST_ITEM, _SIZE_COUNT, _carry_links, _links, _measurement_kind, _number, apply_transfer_rules

def _stock_literal(field, cell, row, before, context, image):
    raw = string_value(cell.get("text")).strip()
    if (not raw or cell.get("filled_by") or cell.get("unresolved_arrow") or not cell.get("bbox")
            or string_value(row.get(field)).strip() != raw or float(cell.get("conf") or 0) < .97
            or cell_ink(image, cell["bbox"]) is None):
        return None
    kind = _measurement_kind(field, context)
    if not kind:
        return None
    if before == raw == "8":
        slash = adaptive_slash(image, cell["bbox"])
        alternate = string_value(cell.get("text_cell")).strip()
        if slash and alternate in {"0", "O", "o"}:
            return "0", {"raw": raw, "cell_reading": alternate, "slash": slash}
    if before not in ("", raw):
        return None
    if raw in {"O", "o"}:
        slash = adaptive_slash(image, cell["bbox"], True)
        if slash:
            return "0", {"raw": raw, "slash": slash}
    if before:
        return None
    if raw == "0" and horizontal_mark(cell_ink(image, cell["bbox"])):
        return None
    if _number(raw, kind):
        return raw, {"raw": raw, "confidence": float(cell["conf"])}
    if _SIZE_COUNT.fullmatch(field):
        separated = re.sub(r"\)(?=\d+\()", "),", raw)
        if re.fullmatch(rf"{_LIST_ITEM}(?:,{_LIST_ITEM})*", separated):
            return separated, {"raw": raw, "confidence": float(cell["conf"])}
    return None


def apply_stock_transfer_rules(records, baseline, grids, context):
    current, trace = apply_transfer_rules(records, baseline, grids, context)
    output, extra = current.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        if len(cells) != len(grid["cells"]):
            continue
        rows = records[(records["_page"] == key[0]) & (records["_table"] == key[1])]
        if rows["_row"].duplicated().any():
            continue
        for index, row in rows.iterrows():
            links = _links(row) | _links(output.loc[index])
            for col, field in enumerate(names):
                if field not in output or field in links or current.at[index, field] != baseline.at[index, field]:
                    continue
                cell = cells.get((int(row["_row"]), col), {})
                before = string_value(output.at[index, field])
                found = _stock_literal(field, cell, row, before, context, image)
                if found and found[0] != before:
                    value, evidence = found
                    output.at[index, field] = value
                    extra.append({"page": key[0], "table": key[1], "row": int(row["_row"]), "column": field,
                                  "physical_col": col, "before": before, "after": value,
                                  "rule": "preserved_stock_numeric_reading", "evidence": evidence})
    _carry_links(current, output, extra)
    return output, trace + extra

