import re

from .recognition_policies import strict_date

_EXPLICIT_DATE = re.compile(
    r"^\s*(\d{1,2})\s*([/.,-])\s*(\d{1,2})\s*\2\s*(\d{2}|\d{4})\s*$"
)


def parse_explicit_date(raw):
    text = "" if raw is None else str(raw)
    match = _EXPLICIT_DATE.fullmatch(text)
    if not match:
        return {
            "raw": text,
            "display": None,
            "calendar_key": None,
            "status": "unresolved",
            "reason": "unsupported_or_compact_date_text",
        }

    month, separator, day, year = match.groups()
    display = f"{month}/{day}/{year}"
    parsed = strict_date(display)
    if parsed is None:
        return {
            "raw": text,
            "display": None,
            "calendar_key": None,
            "status": "invalid_calendar_date",
            "reason": "invalid_calendar_date",
        }

    return {
        "raw": text,
        "display": display,
        "calendar_key": parsed.isoformat(),
        "status": "valid",
        "reason": "explicit_separator_normalized" if separator != "/" or display != text.strip() else "explicit_slash_date",
    }

