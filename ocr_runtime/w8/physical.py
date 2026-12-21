import json

from collections import Counter

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _links

def row_key(page, table, row):
    return str(page), str(table), int(row)


def frame_rows(frame):
    if frame.empty:
        return {}
    rows = {}
    for _, record in frame.iterrows():
        key = row_key(record["_page"], record["_table"], record["_row"])
        if key in rows:
            raise ValueError(f"Duplicate W8 row {key}")
        rows[key] = record
    return rows


def stage_values(physical, frame):
    rows = frame_rows(frame)
    counts = Counter((str(c["page"]), str(c["table"]), int(c["row"]), c["field"]) for c in physical)
    coordinates = {(str(c["page"]), str(c["table"]), c.get("panel"), int(c["row"]), int(c["col"]))
                   for c in physical}
    output = []
    for cell in physical:
        page, table, row, col, field = (cell[k] for k in ("page", "table", "row", "col", "field"))
        key = row_key(page, table, row)
        record = rows.get(key)
        count = counts[(str(page), str(table), int(row), field)]
        if count != 1:
            value = {"present": False, "value": None, "state": "ambiguous_field", "source_row": None,
                     "source_col": None, "source_field": None, "source_value": None, "link_valid": False}
        elif record is None or field not in record.index:
            value = {"present": False, "value": None, "state": "missing_row" if record is None else "missing_field",
                     "source_row": None, "source_col": None, "source_field": None, "source_value": None,
                     "link_valid": False}
        else:
            text = string_value(record.get(field))
            try:
                links = _links(record)
                if not isinstance(links, dict):
                    links = {field: "invalid"}
            except (ValueError, TypeError, AttributeError):
                links = {field: "invalid"}
            source = links.get(field)
            if not cell.get("raw_present", True) and not cell.get("value_present", True) and not text and source is None:
                output.append({"present": False, "value": None, "state": "unread_ink", "source_row": None,
                               "source_col": None, "source_field": None, "source_value": None, "link_valid": False})
                continue
            source_row, source_value, valid = None, None, True
            if source is not None:
                try:
                    source_row = int(source)
                    source_record = rows.get(row_key(page, table, source_row))
                    valid = (str(page), str(table), cell.get("panel"), source_row, int(col)) in coordinates
                    valid = valid and source_record is not None and field in source_record.index and source_row != int(row)
                    source_value = string_value(source_record.get(field)) if valid else None
                except (TypeError, ValueError):
                    valid = False
            try:
                states = json.loads(string_value(record.get("_states")) or "{}")
            except (TypeError, ValueError):
                states = {}
            state = ("arrow" if valid else "unresolved_arrow") if source is not None else (
                "direct" if text else states.get(field, "blank"))
            value = {"present": True, "value": text, "state": state, "source_row": source_row,
                     "source_col": int(col) if source is not None else None,
                     "source_field": field if source is not None else None, "source_value": source_value,
                     "link_valid": bool(valid)}
        output.append(value)
    return output

