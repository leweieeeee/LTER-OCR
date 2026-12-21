import json

from collections import defaultdict

STAGE_KEYS = {"state", "source_row", "source_col", "source_panel", "source_field", "source_value", "link_valid"}


EVIDENCE_TYPES = {"saved_ocr", "ocr_and_shape", "shape_only", "linked_source"}


def cell_key(cell):
    return cell["page"], cell["table"], cell.get("panel"), int(cell["row"]), int(cell["col"])


def stage_link(cell, stage):
    if stage.get("source_row") is None or stage.get("source_col") is None:
        return None
    return (cell["page"], cell["table"], stage.get("source_panel", cell.get("panel")),
            int(stage["source_row"]), int(stage["source_col"]))


def stage_for(proposal):
    extra = proposal.get("stage") or {}
    if not isinstance(extra, dict) or set(extra) - STAGE_KEYS:
        raise ValueError("Invalid proposed stage")
    value = proposal.get("value")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Proposals need a nonempty value")
    return {"present": True, "value": value, "state": "direct", "source_row": None, "source_col": None,
            "source_field": None, "source_value": None, "link_valid": True, **extra}


def visible_ink(cell):
    image = (cell.get("read_evidence") or {}).get("image") or {}
    return image.get("usable") is True and image.get("blank") is False


def empty_target(cell):
    stage = cell["stages"]["improved"]
    return (not str(stage.get("value") or "").strip() and stage.get("source_row") is None and
            stage.get("source_col") is None and visible_ink(cell))


def valid_link(cells, lookup, index, stage):
    cell = cells[index]
    try:
        source_key = stage_link(cell, stage)
    except (TypeError, ValueError):
        return False
    if source_key is None or source_key == cell_key(cell) or source_key not in lookup:
        return False
    source = cells[lookup[source_key]]
    source_stage = source["stages"]["improved"]
    return (stage.get("link_valid") is True and source_key[2] == cell.get("panel") and
            source_key[4] == int(cell["col"]) and stage.get("source_field") == source["field"] and
            source_stage.get("present") is True and source_stage.get("state") == "direct" and
            source_stage.get("source_row") is None and bool(str(source_stage.get("value") or "").strip()) and
            stage.get("source_value") == source_stage["value"] == stage.get("value"))


def apply_proposals(cells, tagged, conservative=False, corrections=False):
    lookup = {cell_key(c): i for i, c in enumerate(cells)}
    if len(lookup) != len(cells):
        raise ValueError("Duplicate physical cells")
    initial = [c["stages"]["improved"] for c in cells]
    decisions, groups = [], defaultdict(list)
    for family, proposal in tagged:
        index = proposal.get("index")
        risk, reason = proposal.get("risk"), proposal.get("reason")
        if (type(index) is not int or not 0 <= index < len(cells) or risk not in {"conservative", "risky"} or
                not isinstance(reason, str) or not reason.strip()):
            raise ValueError(f"Invalid {family} proposal: {proposal}")
        evidence_type = proposal.get("evidence_type")
        if evidence_type not in EVIDENCE_TYPES or evidence_type == "shape_only" and risk != "risky":
            raise ValueError(f"Invalid evidence type for {family}: {proposal}")
        stage = stage_for(proposal)
        decision = {"index": index, "family": family, "reason": reason, "risk": risk,
                    "evidence_type": evidence_type, "proposed": stage, "accepted": False}
        if "proof" in proposal:
            decision["proof"] = proposal["proof"]
        if "support_index" in proposal:
            decision["support_index"] = proposal["support_index"]
        decisions.append(decision)
        if conservative and risk != "conservative":
            decision["rejection"] = "risk_excluded"
        else:
            groups[index].append(decision)
    selected = []
    for index, options in groups.items():
        if len({json.dumps(d["proposed"], sort_keys=True) for d in options}) != 1:
            for decision in options:
                decision["rejection"] = "conflicting_proposals"
            continue
        best = min(options, key=lambda d: (d["risk"] != "conservative", d["family"]))
        for decision in options:
            if decision is not best:
                decision["rejection"] = "duplicate_proposal"
        selected.append(best)
    selected.sort(key=lambda d: (d["proposed"].get("state") == "arrow", d["index"]))
    corrected = []
    for decision in selected:
        index, stage = decision["index"], decision["proposed"]
        cell = cells[index]
        current = cell["stages"]["improved"]
        support = decision.get("support_index")
        refreshing = (current.get("state") == "arrow" and current.get("link_valid") is True and
                      not str(current.get("value") or "").strip() and stage.get("state") == "arrow" and
                      stage_link(cell, current) == stage_link(cell, stage))
        correcting = not empty_target(cell) and not refreshing
        if correcting:
            allowed = (corrections and decision["family"] == "source" and decision["risk"] == "risky" and
                       type(support) is int and 0 <= support < len(cells) and empty_target(cells[support]) and
                       current.get("present") is True and current.get("state") == "direct" and
                       current.get("source_row") is None and bool(str(current.get("value") or "").strip()) and
                       stage.get("state") == "direct" and visible_ink(cell))
            if not allowed:
                decision["rejection"] = "protected_existing_or_blank"
                continue
            supporting = [d for d in selected if d["index"] == support and d["family"] == "source" and
                          d["proposed"].get("state") == "arrow" and
                          stage_link(cells[support], d["proposed"]) == cell_key(cell) and
                          d["proposed"].get("value") == stage["value"]]
            if not supporting:
                decision["rejection"] = "no_matching_missing_repeat"
                continue
        elif stage.get("state") not in {"direct", "arrow"}:
            decision["rejection"] = "invalid_state"
            continue
        if stage.get("state") == "arrow" and not valid_link(cells, lookup, index, stage):
            decision["rejection"] = "invalid_source_link"
            continue
        if stage.get("state") == "direct" and (stage.get("source_row") is not None or stage.get("source_col") is not None):
            decision["rejection"] = "unexpected_source_link"
            continue
        cell["stages"]["improved"] = stage
        decision["accepted"] = True
        if correcting:
            corrected.append((index, support, current, decision))
    for index, support, old, decision in corrected:
        source_key = cell_key(cells[index])
        source_stage = cells[index]["stages"]["improved"]
        if stage_link(cells[support], cells[support]["stages"]["improved"]) != source_key:
            raise ValueError("Corroborated source correction did not produce its supporting repeat")
        for other_index, other in enumerate(cells):
            stage = other["stages"]["improved"]
            if other_index == support or stage_link(other, stage) != source_key or stage.get("state") != "arrow":
                continue
            updated = {**stage, "source_value": source_stage["value"]}
            if stage.get("value") == old.get("value"):
                updated["value"] = source_stage["value"]
            if updated != stage:
                other["stages"]["improved"] = updated
                decisions.append({"index": other_index, "family": "source", "risk": "risky", "accepted": True,
                                  "evidence_type": "linked_source",
                                  "reason": "Updated existing copied repeat after corroborated source correction",
                                  "proposed": updated})
    for index, cell in enumerate(cells):
        old = initial[index]
        if (cell["stages"]["improved"] != old or old.get("state") != "arrow" or old.get("link_valid") is not True or
                str(old.get("value") or "").strip() or str(old.get("source_value") or "").strip()):
            continue
        source_index = lookup.get(stage_link(cell, old))
        if source_index is None or str(initial[source_index].get("value") or "").strip():
            continue
        source = cells[source_index]["stages"]["improved"]
        value = source.get("value")
        if not isinstance(value, str) or not value.strip():
            continue
        updated = {**old, "value": value, "source_value": value}
        if not valid_link(cells, lookup, index, updated):
            continue
        source_decision = next((d for d in decisions if d["index"] == source_index and d["accepted"]), None)
        if source_decision is None:
            continue
        cell["stages"]["improved"] = updated
        decisions.append({"index": index, "family": source_decision["family"], "risk": source_decision["risk"],
                          "accepted": True, "evidence_type": "linked_source",
                          "reason": "Refreshed existing repeat after restoring its direct source",
                          "proposed": updated, "support_index": source_index})
    return decisions

