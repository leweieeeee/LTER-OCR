import json

import re

from collections import Counter

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links

from . import guard_v1 as guard

def identity(cell):
    return (cell["page"], cell["table"], cell.get("panel"), int(cell["row"]), int(cell["col"]),
            cell.get("field"), tuple(cell.get("page_bbox") or ()))


def position(cell):
    return cell["page"], cell["table"], cell.get("panel"), int(cell["row"]), int(cell["col"])


def unique(values, key):
    counts = Counter(key(v) for v in values)
    return {key(v): v for v in values if counts[key(v)] == 1}


def written_number(cell, field, context, gray, stage):
    if not cell or cell.get("split") or cell.get("frame_only_blank") or not stage:
        return None
    if stage.get("state") != "direct" or stage.get("source_row") is not None:
        return None
    value = guard._value(stage.get("value"), field, context, numeric=True)
    if value is None:
        return None
    observations = guard._observations(cell, field, context, numeric=True)
    read = guard._agreed(observations)
    if not read and len(observations) == 1 and observations[0]["confidence"] >= .95:
        obs = observations[0]
        read = {"value": obs["value"], "confidence": obs["confidence"], "observations": observations}
    if not read:
        read = guard._circled_agreement(cell, gray, field)
    if not read or read["value"] != value:
        return None
    ink = guard._ink(cell, gray)
    if not ink or ink["height"] >= .78 * ink["cell_height"] and ink["width"] <= .30 * ink["cell_height"]:
        return None
    return {"reading": read, "ink": ink, "shape": guard._digit_shape(gray, cell)}


def boundaries(gray, cells, col, source, target):
    result = []
    for row in range(min(source, target), max(source, target)):
        boundary = guard._boundary(gray, cells.get((row, col), {}), cells.get((row + 1, col), {}))
        if boundary is None:
            return None
        result.append({"above_row": row, **boundary})
    return result


def restore_field(output, index, baseline, baseline_index, field):
    output.at[index, field] = baseline.at[baseline_index, field]
    for name in ("_raw", "_states", "_confs", "_filled_from"):
        if name not in output or name not in baseline:
            continue
        old = guard._mapping(output.at[index, name])
        original = guard._mapping(baseline.at[baseline_index, name])
        if old is None or original is None:
            raise ValueError((index, field, name, "invalid field mapping"))
        if field in original:
            old[field] = original[field]
        else:
            old.pop(field, None)
        output.at[index, name] = json.dumps(old, ensure_ascii=False, sort_keys=True)
    if "_filled" in output:
        links = guard._mapping(output.at[index, "_filled_from"]) or {}
        output.at[index, "_filled"] = ",".join(str(c) for c in output.columns if c in links)


def apply(frame, physical, baseline, baseline_physical, get_table, context):
    output, trace = frame.copy(deep=True), []
    previous = unique(baseline_physical, identity)
    positions = unique(physical, position)
    indices, baseline_indices = guard._indices(output), guard._indices(baseline)
    for cell in physical:
        stage = cell.get("stages", {}).get("improved", {})
        source = stage.get("source_row")
        field = cell.get("field")
        if source is None or not field or stage.get("source_col") != cell["col"] or stage.get("source_field") != field:
            continue
        old = previous.get(identity(cell))
        if not old:
            continue
        old_stage = old.get("stages", {}).get("improved", {})
        if old_stage.get("source_row") == source or old_stage.get("source_row") is not None:
            continue
        if not guard._numeric(field, context) and not re.fullmatch(r"COL_\d+", field.upper()):
            continue
        page, table, panel, row, col = position(cell)
        index, original_index = indices.get((page, table, row)), baseline_indices.get((page, table, row))
        if index is None or original_index is None or field not in output or field not in baseline:
            continue
        if str(guard._mapping(output.at[index, "_filled_from"]).get(field)) != str(source):
            raise ValueError((page, table, row, field, "candidate link differs from physical stage"))
        gray, cells = get_table((page, table))
        if gray is None or not guard._numeric_column(field, context, cells, col):
            continue
        chain = boundaries(gray, cells, col, int(source), row)
        if not chain or all(b["crosses"] for b in chain):
            continue
        proof = written_number(cells.get((row, col)), field, context, gray, old_stage)
        rule, barrier = "written_number_without_bridge", None
        if not proof:
            for middle in range(min(row, int(source)) + 1, max(row, int(source))):
                member = positions.get((page, table, panel, middle, col), {})
                if member.get("field") != field:
                    continue
                member_stage = member.get("stages", {}).get("improved", {})
                proof = written_number(cells.get((middle, col)), field, context, gray, member_stage)
                if proof:
                    rule, barrier = "written_number_in_path", middle
                    break
        if not proof:
            continue
        if old_stage.get("state") not in ("direct", "blank", "unread_ink", "accepted", "empty"):
            continue
        before = string_value(output.at[index, field]).strip()
        restore_field(output, index, baseline, original_index, field)
        trace.append({"page": page, "table": table, "row": row, "column": field, "physical_col": col,
                      "rule": rule, "before": before, "after": string_value(output.at[index, field]).strip(),
                      "source_row": int(source), "evidence": {"written": proof, "barrier_row": barrier,
                                                                "boundaries": chain}})
    if trace:
        _carry_links(frame, output, trace)
    return output, trace

