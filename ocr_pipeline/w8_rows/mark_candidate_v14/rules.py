import json

import re

from collections import Counter

from ...w8_hard.engine import string_value

from ..columns import _column_names

from ..transfer_candidate_v13.refinement import _direct

from ..transfer_candidate_v13.rules import _carry_links, _characters, _links

from ..transfer_candidate_v13.zero_rules import _eligible

from ..transfer_candidate_v13.tilted_arrows import _tilted_path

from .marks import dash_text, decimal_supported, line_evidence, upright_one_evidence

def _one_reading(cell):
    raw = string_value(cell.get("text")).strip()
    chars = _characters(cell, raw)
    if len(chars) != 1 or raw not in {"1", "I", "l", "D", "0", "O"}:
        return None
    char = chars[0]
    if raw == "1" and float(char.get("confidence") or 0) >= .80:
        return char
    alternatives = {str(a.get("char")): float(a.get("score", a.get("confidence", 0)))
                    for a in char.get("top5", []) if isinstance(a, dict)}
    return char if alternatives.get("1", 0) >= .10 else None


def _write_link(frame, index, field, source, value):
    links = _links(frame.loc[index])
    links[field] = source
    frame.at[index, field] = value
    frame.at[index, "_filled_from"] = json.dumps(links, ensure_ascii=False, sort_keys=True)
    if "_filled" in frame:
        frame.at[index, "_filled"] = ",".join(k for k in frame if k in links)


def apply_marks(records, candidate, grids, context, previous_trace=()):
    output, trace = candidate.copy(), []
    decimal_events = {(e["page"], e["table"], e["row"], e["physical_col"]): e for e in previous_trace
                      if e.get("rule") == "decimal_point_from_registered_glyph" and "physical_col" in e}
    for key, payload in grids.items():
        grid, image = payload["grid"], payload["table_image"]
        _, names = _column_names(grid)
        multiplicity = Counter(names)
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        table = output[(output["_page"] == key[0]) & (output["_table"] == key[1])]
        if len(cells) != len(grid["cells"]) or table["_row"].astype(int).duplicated().any():
            continue
        rows = {int(row["_row"]): index for index, row in table.iterrows()}
        for col, field in enumerate(names):
            if multiplicity[field] != 1 or field not in output:
                continue
            sources = {}
            for row, index in sorted(rows.items()):
                cell = cells.get((row, col), {})
                if not _direct(cell) or field in _links(output.loc[index]):
                    continue
                before = string_value(output.at[index, field]).strip()
                event = decimal_events.get((*key, row, col))
                if (event and before == event["after"] and re.fullmatch(r"\d+\.\d+", before)
                        and event["before"] == before.replace(".", "")
                        and not decimal_supported(event.get("evidence", {}).get("dots"))):
                    output.at[index, field] = event["before"]
                    trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                  "physical_col": col, "before": before, "after": event["before"],
                                  "rule": "decimal_without_baseline_dot", "evidence": event["evidence"]})
                    before = event["before"]
                raw = string_value(cell.get("text")).strip()
                if dash_text(raw) and (not before or dash_text(before) or before in {"0", "1", "I", "|"}):
                    evidence = line_evidence(image, cell.get("bbox"))
                    if evidence and float(cell.get("conf") or 0) >= .65:
                        sources[row] = evidence
                        if before:
                            output.at[index, field] = ""
                            trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                          "physical_col": col, "before": before, "after": "",
                                          "rule": "standalone_dash", "evidence": evidence})
                    continue
                if before != "0" or not _eligible(field, context):
                    continue
                char = _one_reading(cell)
                evidence = upright_one_evidence(image, cell.get("bbox"), char) if char else None
                if evidence:
                    output.at[index, field] = "1"
                    trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                  "physical_col": col, "before": before, "after": "1",
                                  "rule": "upright_one_over_zero", "evidence": evidence,
                                  "character": char})
            for source, evidence in sources.items():
                path, bridges = _tilted_path(source, col, rows, cells, image)
                for segment in path:
                    row = segment["row"]
                    index = rows[row]
                    links = _links(output.loc[index])
                    if field in links and str(links[field]) != str(source):
                        break
                    before = string_value(output.at[index, field]).strip()
                    if before and not dash_text(before) and before not in {"1", "I", "l", "L", "|", "/", "\\", "V", "v", "*", "↓"}:
                        break
                    if before == "" and str(links.get(field)) == str(source):
                        continue
                    _write_link(output, index, field, source, "")
                    trace.append({"page": key[0], "table": key[1], "row": row, "column": field,
                                  "physical_col": col, "before": before, "after": "", "source_row": source,
                                  "rule": "dash_with_continuous_repeat", "evidence": {"source": evidence,
                                  "path": path, "bridges": bridges}})
    _carry_links(candidate, output, trace)
    return output, trace

