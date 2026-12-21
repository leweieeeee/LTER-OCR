def site_code(value,vocabulary):
    """Closed-authority V/U repair; never invent a site absent from prior data."""
    allowed={str(v).upper() for v in vocabulary}
    raw=str(value).strip();up=raw.upper()
    if up in allowed:return up
    candidate=up.replace('V','U')
    return candidate if candidate in allowed else raw

