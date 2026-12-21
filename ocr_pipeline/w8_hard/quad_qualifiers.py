import re

from collections import defaultdict

from collections.abc import Mapping

_NUMBERS = ("0", "8", "16", "24", "32", "40")


_QUALIFIERS = {"ON", "OFF"}


_DIRECT_STATES = {"accepted", "written"}


_DASHES = {"-", "–", "—", "−"}


_CANONICAL_TOKEN = re.compile(r"^(0|8|16|24|32|40) (ON|OFF)$")


_NUMERIC_TOKEN = re.compile(r"^(0|8|16|24|32|40)$")


_CANONICAL_VALUE = re.compile(r"^(?:0|8|16|24|32|40) (?:ON|OFF)(?:, (?:0|8|16|24|32|40) (?:ON|OFF))*$")


def _text(value):
    return "" if value is None else str(value).strip()


def _normalized_survey(value):
    survey = _text(value).upper()
    if survey == "SBS_DETRITUS" or survey.startswith("SBS_DETRITUS_"):
        return "DETRITUS"
    return survey


def _normalized_field(value):
    return re.sub(r"[^A-Z0-9]+", "_", _text(value).upper()).strip("_")


def _normalized_header(value):
    return re.sub(r"[^A-Z0-9]+", " ", _text(value).upper()).strip()


def _canonical_tokens(value):
    text = _text(value)
    if not text or any(char in text for char in "-–—−;/\\"):
        return None
    entries = text.split(",")
    if any(not entry.strip() for entry in entries):
        return None
    parsed = []
    for entry in entries:
        token = entry.strip()
        match = _CANONICAL_TOKEN.fullmatch(token)
        if not match:
            return None
        parsed.append((match.group(1), match.group(2)))
    return parsed


def _parse_explicit_compact_token(token):
    token = _text(token).upper()
    if not token or not re.fullmatch(r"[A-Z0-9]+", token):
        return None
    candidates = set()
    for number in _NUMBERS:
        if not token.startswith(number):
            continue
        suffix = token[len(number):]
        if suffix in _QUALIFIERS:
            candidates.add((number, suffix))
    return next(iter(candidates)) if len(candidates) == 1 else None


def _parse_substitution_compact_token(token):
    token = _text(token).upper()
    if not token or not re.fullmatch(r"[A-Z0-9]+", token):
        return None
    candidates = set()
    for number in _NUMBERS:
        if not token.startswith(number):
            continue
        suffix = token[len(number):]
        if suffix == "0N":
            candidates.add((number, "ON"))
        elif suffix == "0FF":
            candidates.add((number, "OFF"))
    return next(iter(candidates)) if len(candidates) == 1 else None


def _parse_qualified_token(token, *, allow_substitutions=True):
    token = _text(token)
    match = re.fullmatch(r"(0|8|16|24|32|40)\s+(ON|OFF)", token, re.I)
    if match:
        return (match.group(1), match.group(2).upper()), False
    explicit = _parse_explicit_compact_token(token)
    if explicit is not None:
        return explicit, False
    if allow_substitutions:
        substituted = _parse_substitution_compact_token(token)
        if substituted is not None:
            return substituted, True
    return None


def _parse_qualified_value_details(value, *, allow_substitutions=True):
    text = _text(value)
    if not text or any(char in text for char in "-–—−;/\\"):
        return None
    entries = text.split(",")
    if any(not entry.strip() for entry in entries):
        return None
    parsed = []
    substitutions = []
    for entry in entries:
        token = entry.strip()
        result = _parse_qualified_token(token, allow_substitutions=allow_substitutions)
        if result is None:
            return None
        pair, substituted = result
        parsed.append(pair)
        if substituted:
            substitutions.append(pair)
    if not parsed:
        return None
    return parsed, substitutions


def _parse_qualified_value(value):
    result = _parse_qualified_value_details(value)
    return None if result is None else result[0]


def _parse_explicit_qualified_value(value):
    result = _parse_qualified_value_details(value, allow_substitutions=False)
    return None if result is None else result[0]


def _canonical_value(pairs):
    return ", ".join(f"{number} {qualifier}" for number, qualifier in pairs)


def _numeric_only_quad(value):
    text = _text(value)
    if not text:
        return False
    if any(char in text for char in "-–—−"):
        pieces = re.split(r"[-–—−]", text)
        return len(pieces) == 2 and all(_NUMERIC_TOKEN.fullmatch(piece.strip()) for piece in pieces)
    pieces = text.split(",")
    return all(_NUMERIC_TOKEN.fullmatch(piece.strip()) for piece in pieces)


def is_valid_qualified_quad(value, *, survey="DETRITUS", field="QUAD"):
    if _normalized_survey(survey) != "DETRITUS" or _normalized_field(field) != "QUAD":
        return False
    return bool(_CANONICAL_VALUE.fullmatch(_text(value)))


def _alternative(value):
    if isinstance(value, Mapping):
        text = value.get("text", value.get("value", ""))
        confidence = value.get("confidence", value.get("conf", 1.0))
    elif isinstance(value, (list, tuple)) and value:
        text = value[0]
        confidence = value[1] if len(value) > 1 else 1.0
    else:
        text, confidence = value, 1.0
    try:
        confidence = float(confidence)
    except (TypeError, ValueError, OverflowError):
        confidence = 0.0
    return _text(text), confidence


def _alternative_conflicts(alternatives, candidate, minimum_confidence):
    conflicts = []
    matches = []
    for alternative in alternatives or ():
        text, confidence = _alternative(alternative)
        if not text or confidence < minimum_confidence:
            continue
        parsed = _parse_qualified_value(text)
        if parsed is not None:
            canonical = _canonical_value(parsed)
            if canonical == candidate:
                matches.append({"text": text, "confidence": confidence, "candidate": canonical})
            else:
                conflicts.append({"text": text, "confidence": confidence, "candidate": canonical})
            continue
        if _numeric_only_quad(text):
            conflicts.append({"text": text, "confidence": confidence, "candidate": text})
    return matches, conflicts


def _same_table_support(examples, *, candidate_pairs, row_id):
    support = defaultdict(dict)
    for example in examples or ():
        if not isinstance(example, Mapping):
            continue
        example_row = _text(example.get("row_id", example.get("row")))
        if not example_row or example_row == _text(row_id):
            continue
        if _normalized_survey(example.get("survey", "DETRITUS")) != "DETRITUS":
            continue
        if _normalized_field(example.get("field", "QUAD")) != "QUAD":
            continue
        if _normalized_header(example.get("physical_header")) != "QUAD":
            continue
        if example.get("geometry_valid") is not True or example.get("direct") is not True:
            continue
        if example.get("arrow_linked") is True:
            continue
        if _text(example.get("mark_state")).casefold() not in _DIRECT_STATES:
            continue
        value = _text(example.get("value"))
        cell_text = _text(example.get("cell_text"))
        if not value or not cell_text or re.sub(r"\s+", " ", value) != re.sub(r"\s+", " ", cell_text):
            continue
        parsed = _parse_explicit_qualified_value(value)
        if parsed is None:
            continue
        alt_matches, alt_conflicts = _alternative_conflicts(
            example.get("alternatives", ()), _canonical_value(parsed), .25)
        if alt_conflicts:
            continue
        for pair in set(parsed):
            support[pair][example_row] = {
                "row_id": example_row,
                "value": value,
                "candidate": _canonical_value([pair]),
                "same_cell_alternative_match_count": len(alt_matches),
            }
    missing = []
    evidence = {}
    for pair in set(candidate_pairs):
        key = _canonical_value([pair])
        rows = support.get(pair, {})
        evidence[key] = list(rows.values())
        if not rows:
            missing.append(key)
    return not missing, evidence, missing


def correct_quad_qualifier(raw, *, survey="DETRITUS", field="QUAD", physical_header="Quad",
                           cell_text="", same_cell_alternatives=(), same_table_examples=(),
                           geometry_valid=False, mark_state="", arrow_linked=False, row_id=None,
                           minimum_alternative_confidence=.25):
    raw_text = _text(raw)
    decision = {
        "raw": raw_text,
        "corrected": raw_text,
        "action": "keep",
        "reason": "not_applicable",
        "rule": "detritus_quad_qualifier_v1",
        "evidence": {},
    }
    survey_ok = _normalized_survey(survey) == "DETRITUS"
    field_ok = _normalized_field(field) == "QUAD"
    header_ok = _normalized_header(physical_header) == "QUAD"
    decision["evidence"] = {"survey_valid": survey_ok, "field_valid": field_ok,
                            "physical_header_valid": header_ok, "physical_header": _text(physical_header),
                            "row_id": _text(row_id)}
    if not survey_ok or not field_ok or not header_ok:
        decision["reason"] = "survey_field_or_header_guard"
        return decision
    if not raw_text or raw_text in _DASHES:
        decision["reason"] = "blank_or_dash_preserved"
        return decision
    if arrow_linked or _text(mark_state).casefold() in {"arrow", "arrow_overwrite"}:
        decision["reason"] = "arrow_or_propagated_cell_preserved"
        return decision
    if is_valid_qualified_quad(raw_text, survey=survey, field=field):
        decision["reason"] = "qualified_value_already_valid"
        decision["evidence"]["canonical_pairs"] = _canonical_tokens(raw_text)
        return decision
    if _numeric_only_quad(raw_text):
        decision["reason"] = "numeric_only_value_left_for_existing_grammar"
        return decision
    if geometry_valid is not True:
        decision.update({"action": "abstain", "reason": "cell_geometry_not_verified"})
        return decision
    if _text(mark_state).casefold() not in _DIRECT_STATES:
        decision.update({"action": "abstain", "reason": "cell_is_not_direct_written_text"})
        return decision
    normalized_cell_text = re.sub(r"\s+", " ", _text(cell_text))
    normalized_raw = re.sub(r"\s+", " ", raw_text)
    if not normalized_cell_text or normalized_cell_text != normalized_raw:
        decision.update({"action": "abstain", "reason": "same_cell_ocr_disagrees_with_raw",
                         "evidence": {**decision["evidence"], "cell_text": _text(cell_text)}})
        return decision
    parsed_details = _parse_qualified_value_details(raw_text)
    if parsed_details is None:
        decision.update({"action": "abstain", "reason": "no_unique_supported_qualifier_parse",
                         "evidence": {**decision["evidence"], "cell_text": _text(cell_text)}})
        return decision
    parsed, substituted_pairs = parsed_details
    candidate = _canonical_value(parsed)
    alt_matches, alt_conflicts = _alternative_conflicts(
        same_cell_alternatives, candidate, minimum_alternative_confidence)
    evidence = {
        **decision["evidence"],
        "cell_text": _text(cell_text),
        "candidate": candidate,
        "same_cell_alternative_matches": alt_matches,
        "conflicting_valid_alternatives": alt_conflicts,
        "candidate_pairs": [{"number": number, "qualifier": qualifier} for number, qualifier in parsed],
        "zero_to_letter_repairs": [{"number": number, "qualifier": qualifier}
                                   for number, qualifier in substituted_pairs],
    }
    if alt_conflicts:
        decision.update({"action": "abstain", "reason": "conflicting_valid_same_cell_alternative",
                         "evidence": evidence})
        return decision
    if not substituted_pairs:
        decision.update({"corrected": candidate, "action": "correct",
                         "reason": "explicit_qualified_pair_format_normalization",
                         "evidence": evidence})
        return decision
    if not _text(row_id):
        decision.update({"action": "abstain", "reason": "current_row_identity_missing",
                         "evidence": evidence})
        return decision
    support_ok, support, missing_support = _same_table_support(
        same_table_examples, candidate_pairs=substituted_pairs, row_id=row_id)
    evidence["same_table_support"] = support
    evidence["missing_same_table_pair_support"] = missing_support
    if not support_ok:
        decision.update({"action": "abstain", "reason": "no_independent_same_table_pair_support",
                         "evidence": evidence})
        return decision
    decision.update({"corrected": candidate, "action": "correct", "reason": "unique_schema_and_same_table_supported_split",
                     "evidence": evidence})
    return decision

