import json

from numbers import Real

import pandas as pd

def as_dict(raw):
    try:
        value = json.loads(raw or '{}')
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def field_text(value):
    if value is None or pd.isna(value):
        return ''
    if isinstance(value, Real) and float(value).is_integer():
        return str(int(value))
    return str(value)

