import re

from .rules import _code_vocabulary, _measurement_kind, _number, _valid_date

_NUMERIC_ID = re.compile(r"(?:TRANSECT|SECTION|QUAD|PLOT|STATION)(?:_\d+)?")


_MEASURE_SUFFIX = re.compile(r"(?:^|_)(COUNT|SIZE)(?:_\d+)?$")


def _value_type(field, context):
    kind = _measurement_kind(field, context)
    if kind:
        return kind
    suffix = _MEASURE_SUFFIX.search(field)
    if suffix:
        return "int" if suffix[1] == "COUNT" else "decimal"
    if _NUMERIC_ID.fullmatch(field):
        return "int"
    if field == "DATE" or (context.get("field_roles") or {}).get(field) == "date":
        return "date"
    if _code_vocabulary(field, context):
        return "code"
    return None


def _valid(value, kind, field, context):
    if not value or not kind:
        return False
    if kind == "date":
        return _valid_date(value)
    if kind == "code":
        return value.upper() in _code_vocabulary(field, context)
    return _number(value, kind)

