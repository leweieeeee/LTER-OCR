import json

from collections import Counter

import pandas as pd

from ..common import norm_label

from ..w8_hard.engine import string_value

from .columns import _column_names

from .transfer_candidate_v13.marks import adaptive_slash, cell_ink

from .transfer_candidate_v13.refinement import _direct

from .transfer_candidate_v13.rules import _carry_links, _links

DASHES = frozenset("-‐‑‒–—―−﹘﹣－⸺⸻")


SIDE_VALUES = {"I": "I", "IN": "I", "INSHORE": "I", "1": "I",
               "O": "O", "OFF": "O", "OFFSHORE": "O", "0": "O"}


SIDE_WORDS = {"I", "IN", "INSHORE", "O", "OFF", "OFFSHORE"}


UNAVAILABLE = {"skipped", "skip", "void", "voided", "absent", "missing", "not_applicable", "excluded",
               "unused", "stop"}


def dash_only(value):
    if not isinstance(value, str):
        return False
    text = value.strip()
    return bool(text and any(c in DASHES for c in text) and all(c in DASHES or c.isspace() for c in text))


def blank_or_dash(value):
    return isinstance(value, str) and (not value.strip() or dash_only(value))


def _header_domain(header):
    tokens = norm_label(header).split("_") if header else []
    if not tokens or "SIDE" not in tokens:
        return None
    at = tokens.index("SIDE")
    if at == 0:
        parts = tokens[1:]
    elif at in (2, 3) and all(t.isdigit() for t in tokens[at+1:]):
        parts = tokens[:at]
    else:
        return "other"
    parts = [t for t in parts if t not in {"OR", "AND"}]
    if not parts:
        return "side"
    if len(parts) > 2 and all(t.isdigit() for t in parts[2:]):
        parts = parts[:2]
    if len(parts) == 2 and all(t in SIDE_VALUES for t in parts):
        if {SIDE_VALUES[t] for t in parts} == {"I", "O"}:
            return "io"
    return "other"


def _vocabulary(context, fields):
    values = set()
    for field in fields:
        profile = (context.get("profiles") or {}).get(field, {})
        for vocab in (profile.get("vocab") or {},
                      (context.get("codebook") or {}).get(field) or {},
                      (context.get("field_vocab") or {}).get(field) or {},
                      (context.get("allowed_values") or {}).get(field) or {}):
            values.update(str(v).strip().upper() for v in vocab if str(v).strip())
    return {v for v in values if not blank_or_dash(v)}


def _schema_header(headers, col, context):
    schema = context.get("schema_header") or []
    if not isinstance(schema, (list, tuple)):
        return None
    actual = headers.get(col) or ""
    if _header_domain(actual) in {"side", "io", "other"}:
        sides = [i for i, h in headers.items() if _header_domain(h) is not None]
        candidates = [h for h in schema if _header_domain(h) is not None]
        if len(sides) == len(candidates) == 1:
            return candidates[0]
    if len(schema) != len(headers) or col >= len(schema):
        return None
    if actual and not norm_label(actual).startswith("COL_"):
        return None
    anchors = [(norm_label(headers.get(i) or ""), norm_label(schema[i])) for i in range(len(schema)) if i != col]
    if sum(bool(a and a == b) for a, b in anchors) < 2 or any(a and a != b for a, b in anchors):
        return None
    return schema[col]


def _is_io_column(headers, names, col, context):
    header, field = headers.get(col) or "", names[col]
    physical = _header_domain(header)
    schema = _header_domain(_schema_header(headers, col, context))
    if physical == "other" or schema == "other" or (physical is None and schema not in {"side", "io"}):
        return False
    side_count = sum(_header_domain(h) is not None for h in headers.values())
    fields = set()
    if physical == "io" and sum(norm_label(h) == norm_label(header) for h in headers.values()) == 1:
        fields.add(norm_label(header))
    if side_count <= 1:
        fields.update({field, norm_label(header), "SIDE"} - {""})
    vocab = _vocabulary(context, fields)
    if any(v not in SIDE_WORDS | {"0", "1"} for v in vocab):
        return False
    words = vocab & SIDE_WORDS
    paired = {SIDE_VALUES[v] for v in words} == {"I", "O"}
    return physical == "io" or schema == "io" or paired


def _available(row, field, side=False):
    if pd.isna(row.get(field)) or any(str(row.get(k, "")).strip().lower() in UNAVAILABLE
                                      for k in ("_row_state", "_state")):
        return False
    if "_raw" not in row and "_states" not in row:
        return True
    try:
        raw = json.loads(string_value(row.get("_raw")) or "{}")
        states = json.loads(string_value(row.get("_states")) or "{}")
        state = str(states.get(field, "")).strip().lower() if isinstance(states, dict) else ""
        return (isinstance(raw, dict) and isinstance(states, dict) and (field in raw or field in states)
                and state not in UNAVAILABLE and (not side or state not in
                    {"blank", "explicit_null_mark", "arrow_null_mark", "unresolved_arrow"}))
    except (TypeError, ValueError):
        return False


def _side_value(cell, before, image):
    raw = string_value(cell.get("text")).strip()
    value = SIDE_VALUES.get(raw.upper())
    if not value or not _direct(cell):
        return None
    if before and SIDE_VALUES.get(before.upper()) != value:
        return None
    for reader in ("page", "cell"):
        alternative = string_value(cell.get("text_" + reader)).strip().upper()
        if (float(cell.get("conf_" + reader) or 0) >= .75 and alternative in SIDE_VALUES
                and SIDE_VALUES[alternative] != value):
            return None
    if image is None or cell_ink(image, cell.get("bbox")) is None:
        return None
    if value == "O" and adaptive_slash(image, cell.get("bbox")):
        return None
    return value


def apply_candidate_v15(records, candidate, grids, context):
    if not records.index.equals(candidate.index) or not candidate.index.is_unique:
        raise ValueError("Candidate and records must share unique row indices")
    for field in ("_page", "_table", "_row"):
        if list(candidate.columns).count(field) != 1 or list(records.columns).count(field) != 1:
            raise ValueError("Row identity columns must be unique")
        if not records[field].astype(str).equals(candidate[field].astype(str)):
            raise ValueError("Candidate row identity differs from records")
    output, trace = candidate.copy(), []
    column_counts = Counter(candidate.columns)
    for key, payload in grids.items():
        grid = payload["grid"]
        headers, names = _column_names(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        if len(cells) != len(grid["cells"]):
            continue
        rows = candidate[(candidate["_page"] == key[0]) & (candidate["_table"] == key[1])]
        if rows["_row"].astype(int).duplicated().any():
            continue
        name_counts = Counter(names)
        side_columns = {col for col in range(len(names)) if _is_io_column(headers, names, col, context)}
        for index, row in rows.iterrows():
            number = int(row["_row"])
            links = _links(row)
            for col, field in enumerate(names):
                cell = cells.get((number, col))
                if column_counts[field] != 1 or name_counts[field] != 1 or not cell or not _available(row, field):
                    continue
                before = string_value(row[field]).strip()
                value, rule = None, None
                if dash_only(before):
                    value, rule = "", "standalone_dash_to_blank"
                elif col in side_columns and field not in links and _available(row, field, side=True):
                    value = _side_value(cell, before, payload.get("table_image"))
                    rule = "side_inshore_offshore"
                if value is not None and value != before:
                    output.at[index, field] = value
                    trace.append({"page": key[0], "table": key[1], "row": number, "column": field,
                                  "physical_col": col, "before": before, "after": value, "rule": rule})
    unique_fields = [field for field, count in column_counts.items() if count == 1]
    safe_output = output[unique_fields].copy()
    _carry_links(candidate[unique_fields], safe_output, trace)
    for field in {event["column"] for event in trace if event["rule"] == "updated_link_source"}:
        output[field] = safe_output[field]
    return output, trace

