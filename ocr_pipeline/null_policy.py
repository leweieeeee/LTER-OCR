NULL_MARKS=frozenset(('', '-', '.', ',', '\u2013', '\u2014', '\u2212'))


def is_null(value):return str(value if value is not None else '').strip() in NULL_MARKS


def key(value):
    text=str(value if value is not None else '').strip()
    return '' if is_null(text) else text.casefold()

