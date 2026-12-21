from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from .null_policy import key as null_key

from .sheets import normalized_name

DASHES = frozenset('-‐‑‒–—―−﹘﹣－⸺⸻')


def clean(value):
    text = str(value if value is not None else '').strip()
    return '' if not text or all(char in DASHES or char.isspace() for char in text) else text.casefold()


def valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(x, (int, float)) and math.isfinite(x) for x in box)
            and box[2] > box[0] and box[3] > box[1])


def axis_overlap(a, b, axis):
    start, end = axis, axis + 2
    small, large = sorted((a[end] - a[start], b[end] - b[start]))
    overlap = max(0, min(a[end], b[end]) - max(a[start], b[start]))
    return overlap / small, small / large


def close_boxes(a, b, x=.65, y=.72):
    if not valid_box(a) or not valid_box(b):
        return False
    ox, rx = axis_overlap(a, b, 0)
    oy, ry = axis_overlap(a, b, 1)
    return ox >= x and oy >= y and rx >= .5 and ry >= .55


def same_image(before, after, page):
    if not isinstance(page, int) or page < 0 or page >= min(len(before['pages']), len(after['pages'])):
        return False
    a, b = before['pages'][page], after['pages'][page]
    return bool(a.get('imageDigest') and a.get('imageDigest') == b.get('imageDigest')
                and a.get('width') == b.get('width') and a.get('height') == b.get('height'))


def anchor(doc, row):
    sources = doc.get('rowSources', [])
    pages = doc.get('rowPages', [])
    if row >= len(sources) or row >= len(pages) or not valid_box((sources[row] or {}).get('box')):
        return None
    return {**sources[row], 'page': pages[row]} if isinstance(pages[row], int) else None


def nearby(a, b):
    if a['page'] != b['page'] or not close_boxes(a['box'], b['box']):
        return False
    if valid_box(a.get('panel')) and valid_box(b.get('panel')):
        return close_boxes(a['panel'], b['panel'])
    return True


def literal(expansion):
    value = expansion.get('literal') or expansion.get('source') or ''
    field = expansion.get('field') or ''
    if value.startswith(field + '='):
        value = value[len(field) + 1:]
    return clean(value)


def compatible(a, b):
    if not nearby(a, b):
        return False
    if bool(a.get('panel')) != bool(b.get('panel')):
        return False
    ae, be = a.get('expansion'), b.get('expansion')
    if bool(ae) != bool(be):
        return False
    if ae and (ae.get('field') != be.get('field') or clean(ae.get('value')) != clean(be.get('value'))):
        return False
    if ae and literal(ae) and literal(be) and literal(ae) != literal(be):
        return False
    if ae and 'index' in ae and 'index' in be and ae['index'] != be['index']:
        return False
    return True


def separate(a, b):
    if a['page'] != b['page']:
        return True
    ox, _ = axis_overlap(a['box'], b['box'], 0)
    oy, _ = axis_overlap(a['box'], b['box'], 1)
    if ox < .2 or oy < .2:
        return True
    if valid_box(a.get('panel')) and valid_box(b.get('panel')):
        px, _ = axis_overlap(a['panel'], b['panel'], 0)
        py, _ = axis_overlap(a['panel'], b['panel'], 1)
        if px < .2 or py < .2:
            return True
    ae, be = a.get('expansion'), b.get('expansion')
    return bool(ae and be and ae.get('field') == be.get('field')
                and literal(ae) and literal(ae) == literal(be)
                and clean(ae.get('value')) != clean(be.get('value')))


def fields(before, after):
    left, right = before['headers'], after['headers']
    if left == right:
        return [(i, i, name) for i, name in enumerate(left)]
    a, b = defaultdict(list), defaultdict(list)
    for i, name in enumerate(left):
        a[normalized_name(name)].append(i)
    for i, name in enumerate(right):
        b[normalized_name(name)].append(i)
    return [(indices[0], b[name][0], left[indices[0]]) for name, indices in a.items()
            if name and len(indices) == 1 and len(b.get(name, [])) == 1]


def primary_source(doc, key):
    ids = doc.get('links', {}).get(key, [])
    if not ids:
        return None
    cell = doc.get('cells', {}).get(ids[0], {})
    if cell.get('sharedHeader') or not valid_box(cell.get('box')) or not isinstance(cell.get('page'), int):
        return None
    return {'page': cell['page'], 'box': cell['box']}


def value_info(doc, row, col):
    key = f'{row}:{col}'
    pages = doc.get('rowPages', [])
    return {'key': key, 'row': row, 'page': pages[row] if row < len(pages) else None,
            'value': str(doc['rows'][row][col] or ''), 'source': primary_source(doc, key)}


def row_info(doc, row):
    values = doc['rows'][row]
    col = next((i for i in range(len(doc['headers'])) if primary_source(doc, f'{row}:{i}')), 0)
    info = value_info(doc, row, col) if doc['headers'] else {'key': None, 'row': row, 'page': None}
    info['preview'] = ' · '.join(f'{doc["headers"][i]}={value}' for i, value in
                                list(enumerate(values)) if str(value or '').strip())
    info['preview'] = ' · '.join(info['preview'].split(' · ')[:4])
    return info


def reference_usage(doc):
    usage = Counter()
    for key, refs in doc.get('references', {}).items():
        try:
            _, col = map(int, key.split(':'))
            field = normalized_name(doc['headers'][col])
        except (ValueError, IndexError):
            continue
        for ref in refs:
            if ref.get('sourceRow') is not None:
                usage[ref['sourceRow'], field] += 1
    return usage


def reference_score(before, after, old, new, usage):
    refs = before.get('references', {}).get(old['key'], [])
    if len(refs) != 1 or not old['source'] or not new['source']:
        return None
    field = normalized_name(before['headers'][int(old['key'].split(':')[1])])
    if usage[refs[0].get('sourceRow'), field] != 1:
        return None
    a, b = old['source'], new['source']
    if a['page'] != b['page'] or not same_image(before, after, a['page']) or not close_boxes(a['box'], b['box']):
        return None
    other = after.get('references', {}).get(new['key'], [])
    if other and (len(other) != 1 or other[0].get('sourceRow') != refs[0].get('sourceRow')
                  or clean(other[0].get('value')) != clean(refs[0].get('value'))):
        return None
    def transition(key):
        expected = key(refs[0].get('value'))
        old_ok, new_ok = key(old['value']) == expected, key(new['value']) == expected
        return ('correct' if old_ok else 'wrong') + 'To' + ('Correct' if new_ok else 'Wrong')

    return {'result': transition(null_key), 'strictResult': transition(clean),
            'value': refs[0].get('value'), 'sourceRow': refs[0].get('sourceRow')}


def compare_documents(before, after):
    old_anchors = [anchor(before, i) for i in range(len(before['rows']))]
    new_anchors = [anchor(after, i) for i in range(len(after['rows']))]
    old_pages, new_pages = defaultdict(list), defaultdict(list)
    for i, a in enumerate(old_anchors):
        if a:
            old_pages[a['page']].append(i)
    for i, a in enumerate(new_anchors):
        if a:
            new_pages[a['page']].append(i)
    candidates, reverse = defaultdict(list), defaultdict(list)
    for page, old_rows in old_pages.items():
        if not same_image(before, after, page):
            continue
        for i in old_rows:
            for j in new_pages[page]:
                a, b = old_anchors[i], new_anchors[j]
                if not compatible(a, b):
                    continue
                if not a.get('panel') and (
                    any(old_anchors[k].get('panel') and nearby(a, old_anchors[k]) for k in old_rows)
                    or any(new_anchors[k].get('panel') and nearby(b, new_anchors[k]) for k in new_pages[page])
                ):
                    continue
                candidates[i].append(j)
                reverse[j].append(i)
    pairs = [(i, js[0]) for i, js in candidates.items() if len(js) == 1 and len(reverse[js[0]]) == 1]
    paired_old, paired_new = {i for i, _ in pairs}, {j for _, j in pairs}
    mapping = fields(before, after)
    usage = reference_usage(before)
    counts, scores, strict_scores, unpaired_sides, items = Counter(), Counter(), Counter(), Counter(), []
    for i, j in sorted(pairs):
        for c, d, field in mapping:
            old, new = value_info(before, i, c), value_info(after, j, d)
            a, b = null_key(old['value']), null_key(new['value'])
            status = ('unchanged' if old['value'] == new['value'] else 'filled' if not a and b
                      else 'cleared' if a and not b else 'changed')
            reference = reference_score(before, after, old, new, usage)
            if reference:
                scores[reference['result']] += 1
                strict_scores[reference['strictResult']] += 1
            counts[status] += 1
            items.append({'status': status, 'field': field, 'before': old, 'after': new,
                          'equivalent': a == b, 'reference': reference})
    for side, doc, anchors, opposite, other_anchors, other_pages, paired, choices in (
        ('before', before, old_anchors, after, new_anchors, new_pages, paired_old, candidates),
        ('after', after, new_anchors, before, old_anchors, old_pages, paired_new, reverse),
    ):
        missing_pages = {doc_page for i, a in enumerate(other_anchors) if a is None
                         for doc_page in [opposite.get('rowPages', [None] * len(other_anchors))[i]]}
        for i, a in enumerate(anchors):
            if i in paired:
                continue
            page = a['page'] if a else None
            uncertain = (not a or not same_image(before, after, page) or bool(choices.get(i))
                         or None in missing_pages or page in missing_pages)
            if not uncertain:
                uncertain = any(not separate(a, other_anchors[j]) for j in other_pages[page])
            status = 'unpaired' if uncertain else ('removed' if side == 'before' else 'added')
            counts[status] += 1
            if status == 'unpaired':
                unpaired_sides[side] += 1
            items.append({'status': status, 'field': None, 'side': side,
                          'before': row_info(doc, i) if side == 'before' else None,
                          'after': row_info(doc, i) if side == 'after' else None})
    summary = {'previousRows': len(before['rows']), 'latestRows': len(after['rows']), 'pairedRows': len(pairs),
               'comparableFields': len(pairs) * len(mapping), 'fieldsPerRow': len(mapping),
               'unpairedPrevious': unpaired_sides['before'], 'unpairedLatest': unpaired_sides['after'],
               **{name: counts[name] for name in ('unchanged', 'filled', 'cleared', 'changed', 'added', 'removed', 'unpaired')}}
    transitions = ('correctToCorrect', 'correctToWrong', 'wrongToCorrect', 'wrongToWrong')
    reference_summary = {'scored': sum(scores.values()), **{name: scores[name] for name in transitions},
                         'strictDashOnly': {name: strict_scores[name] for name in transitions}}
    return {'previousId': before['id'], 'latestId': after['id'], 'summary': summary,
            'referenceSummary': reference_summary, 'fields': [name for _, _, name in mapping], 'items': items}


def save_examples(destination):
    from .intake import examples
    from .server import document_payload

    destination = Path(destination)
    catalog = examples()
    names = ['summary.json', *(identifier + '.json' for identifier in catalog)]
    if any((destination / name).exists() for name in names):
        raise FileExistsError('Comparison output already exists. Choose a new directory.')
    results, summary = {}, []
    for identifier, item in catalog.items():
        before, after = document_payload(item['baseline_id']), document_payload(identifier)
        comparison = compare_documents(before, after)
        comparison['document'] = item['name']
        comparison['pipelineVersion'] = item['pipeline_version']
        results[identifier + '.json'] = comparison
        summary.append({key: comparison[key] for key in ('document', 'pipelineVersion', 'previousId',
                                                         'latestId', 'summary', 'referenceSummary')})
    manifest = {'basis': 'Saved results before manual edits. Rows are paired by unique physical source '
                'positions on identical page images. Reference transitions cover only uniquely hand-linked '
                'fields with the same source position. Primary scoring treats standalone dash, dot and comma '
                'as blank and ignores case. strictDashOnly preserves dots and commas.',
                'documents': summary}
    destination.mkdir(parents=True, exist_ok=True)
    for name, value in {**results, 'summary.json': manifest}.items():
        with (destination / name).open('x', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, separators=(',', ':'))
            handle.write('\n')
    return manifest


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    manifest = save_examples(args.output)
    for document in manifest['documents']:
        print(document['document'], document['summary'], document['referenceSummary'])
