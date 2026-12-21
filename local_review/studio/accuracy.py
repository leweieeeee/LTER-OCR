import re


def accuracy_fields(doc, page_count):
    rows = doc.get('rows', [])
    row_pages = doc.get('rowPages', [])
    row_sources = doc.get('rowSources', [])
    pages = []
    for row in range(len(rows)):
        page = row_pages[row] if row < len(row_pages) else None
        if type(page) is not int or not 0 <= page < page_count:
            source = row_sources[row] if row < len(row_sources) else None
            page = source.get('page') if isinstance(source, dict) else None
        pages.append(page if type(page) is int and 0 <= page < page_count else None)
    truth = doc.get('groundTruth', {})
    truth_rows = doc.get('groundTruthRows', {})
    worksheet_pages = set()
    for key, reference in truth.items():
        match = re.fullmatch(r'(0|[1-9][0-9]*):(0|[1-9][0-9]*)', key)
        if not match or not isinstance(reference, dict) or 'value' not in reference or reference.get('kind') == 'administrative':
            continue
        row, col = map(int, match.groups())
        if row >= len(rows) or col >= len(doc.get('headers', [])) or str(row) in truth_rows:
            continue
        if pages[row] is not None:
            worksheet_pages.add(pages[row])
    source_truth, cells, links = {}, {}, {}
    for identifier, reference in doc.get('sourceTruth', {}).items():
        cell = doc.get('cells', {}).get(identifier)
        if (not isinstance(reference, dict) or not reference.get('valueField') or 'value' not in reference
                or reference.get('kind') == 'administrative'
                or not isinstance(cell, dict)):
            continue
        page = cell.get('page')
        if type(page) is not int or not 0 <= page < page_count or page in worksheet_pages:
            continue
        source_truth[identifier] = {key: reference[key] for key in ('value', 'valueField')}
        cells[identifier] = {key: cell[key] for key in ('page', 'currentText', 'text', 'targets', 'sharedHeader')
                             if key in cell}
        for target in cell.get('targets', []):
            primary = doc.get('links', {}).get(target, [])
            if primary:
                links[target] = [primary[0]]
    return {
        'headers': doc.get('headers', []),
        'rows': rows,
        'rowPages': pages,
        'groundTruth': {key: {field: reference[field] for field in ('value', 'kind') if field in reference}
                        for key, reference in truth.items()
                        if isinstance(reference, dict)},
        'groundTruthRows': {key: {'kind': reference.get('kind')}
                            for key, reference in truth_rows.items()
                            if isinstance(reference, dict)},
        'groundTruthMissing': [{'page': reference.get('page')}
                              for reference in doc.get('groundTruthMissing', [])
                              if isinstance(reference, dict)],
        'sourceTruth': source_truth,
        'cells': cells,
        'links': links
    }
