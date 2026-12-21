NULL_MARKS = frozenset(('', '-', '.', ',', '–', '—', '−'))


def key(value):
    text = str(value if value is not None else '').strip()
    return '' if text in NULL_MARKS else text.casefold()
