import json

from collections import Counter

from ocr_pipeline.w8_hard.engine import string_value

from ocr_pipeline.w8_rows.columns import _column_names

from ocr_pipeline.w8_rows.transfer_candidate_v13.marks import adaptive_slash

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links, _links

from ocr_pipeline.w8_rows.transfer_candidate_v13.tilted_arrows import _bridge, _tilted_segment

from .improved_v1 import column_meaning

from .improved_v3 import stroke_path_v3

from .improved_v4 import apply_improved_v4

def side_guard_evidence(cell, previous, following, image):
    if not (cell.get("filled_by") or cell.get("unresolved_arrow")):
        return None
    original = string_value(cell.get("text_before_arrow")).strip()
    if original not in {"1", "I", "l", "|"}:
        return None
    readings = {source: float(cell.get(f"conf_{source}") or 0) for source in ("page", "cell", "row")
                if string_value(cell.get(f"text_{source}")).strip() == original}
    if not readings or max(readings.values()) < .85:
        return None
    if not previous or not previous.get("bbox"):
        return None
    incoming = _tilted_segment(image, previous["bbox"])
    local = _tilted_segment(image, cell["bbox"])
    if (not incoming or incoming["kind"] != "head" or not local or local["kind"] != "shaft" or
            abs(local["top_x"] - local["bottom_x"]) > .20 * local["height"] or any(local.get("arms") or [])):
        return None
    bridge = _bridge(image, incoming, local, previous["bbox"], cell["bbox"])
    if bridge:
        return None
    next_segment = _tilted_segment(image, following["bbox"]) if following and following.get("bbox") else None
    outgoing = _bridge(image, local, next_segment, cell["bbox"], following["bbox"]) if next_segment else None
    if outgoing:
        return None
    return {"original": original, "reader_confidence": readings, "previous_head": incoming,
            "local": local, "incoming_bridge": bridge, "outgoing_bridge": outgoing}


def write_link(frame, index, field, source, value):
    links = _links(frame.loc[index])
    if source is None:
        links.pop(field, None)
    else:
        links[field] = source
    frame.at[index, field] = value
    frame.at[index, "_filled_from"] = json.dumps(links, ensure_ascii=False, sort_keys=True)
    if "_filled" in frame:
        frame.at[index, "_filled"] = ",".join(k for k in frame if k in links)


def repeat_cells(cells, image):
    result = {}
    for coord, cell in cells.items():
        if cell.get("filled_by"):
            result[coord] = {**cell, "text": cell.get("text_before_arrow", "")}
            continue
        text = string_value(cell.get("text")).strip()
        confidences = [float(cell.get(f"conf_{source}") or 0) for source in ("page", "cell", "row")]
        segment = _tilted_segment(image, cell.get("bbox")) if text and max(confidences) < .60 else None
        result[coord] = {**cell, "text": ""} if segment and segment["kind"] == "head" else cell
    return result


def apply_side_guard(frame, grids):
    output, trace = frame.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        counts, meanings = Counter(names), column_meaning(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        for col, info in meanings.items():
            field = info["field"]
            if info["meaning"] != "side_io" or field not in output or counts[field] != 1:
                continue
            restored = {}
            for row, index in sorted(rows.items()):
                cell = cells.get((row, col), {})
                evidence = side_guard_evidence(cell, cells.get((row - 1, col)), cells.get((row + 1, col)), image)
                if not evidence:
                    continue
                links = _links(output.loc[index])
                old_source = links.get(field)
                if old_source is None:
                    continue
                before = string_value(output.at[index, field])
                write_link(output, index, field, None, "I")
                restored[row] = old_source
                trace.append({"page": key[0], "table": key[1], "row": row, "column": field, "physical_col": col,
                              "before": before, "after": "I", "previous_source": old_source,
                              "rule": "direct_upright_side_after_arrow_head", "evidence": evidence})
            if not restored:
                continue
            unfilled = repeat_cells(cells, image)
            for source, old_source in sorted(restored.items()):
                path, bridges = stroke_path_v3(source, col, rows, unfilled, image)
                allowed = {str(old_source), str(source)}
                for segment in path:
                    row = segment["row"]
                    index = rows[row]
                    old_link = _links(output.loc[index]).get(field)
                    if old_link is not None and str(old_link) not in allowed:
                        break
                    before = string_value(output.at[index, field])
                    if before != "I" or str(old_link) != str(source):
                        write_link(output, index, field, source, "I")
                        trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                      "physical_col": col, "before": before, "after": "I", "source_row": source,
                                      "rule": "repeat_from_restored_side", "evidence": {"path": path, "bridges": bridges}})
                    allowed.add(str(row))
    return output, trace


def zero_guard_evidence(cell, image):
    raw = string_value(cell.get("text")).strip()
    if cell.get("filled_by") or cell.get("unresolved_arrow") or raw not in {"", "D", "U", "O", "o", "8", "6"}:
        return None
    readers = {source: float(cell.get(f"conf_{source}") or 0) for source in ("page", "cell", "row")
               if string_value(cell.get(f"text_{source}")).strip() == "0"}
    if any(confidence >= .75 for confidence in readers.values()):
        return None
    core = adaptive_slash(image, cell.get("bbox"))
    height = float(cell["bbox"][3]) - float(cell["bbox"][1])
    minimum = max(16, round(.008 * height * height))
    if core and float(core.get("component_area") or 0) >= minimum:
        return None
    return {"raw": raw, "zero_readers": readers, "core": core, "minimum_component_area": minimum}


def apply_zero_guard(frame, grids):
    output, trace = frame.copy(), []
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        counts, meanings = Counter(names), column_meaning(grid)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        for index, row in table.iterrows():
            for col, info in meanings.items():
                field = info["field"]
                if (info["meaning"] not in {"number", "size_count"} or field not in output or counts[field] != 1 or
                        field in _links(row) or string_value(output.at[index, field]).strip() != "0"):
                    continue
                cell = cells.get((int(row["_row"]), col), {})
                if not cell.get("bbox"):
                    continue
                evidence = zero_guard_evidence(cell, image)
                if evidence:
                    output.at[index, field] = ""
                    trace.append({"page": key[0], "table": key[1], "row": int(row["_row"]), "column": field,
                                  "physical_col": col, "before": "0", "after": "", "rule": "unsupported_zero_abstain",
                                  "evidence": evidence})
    _carry_links(frame, output, trace)
    return output, trace


def apply_improved_v5(records, current, grids, context):
    output, trace = apply_improved_v4(records, current, grids, context)
    output, side_trace = apply_side_guard(output, grids)
    output, zero_trace = apply_zero_guard(output, grids)
    return output, trace + side_trace + zero_trace

