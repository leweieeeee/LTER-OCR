from .null_policy import key, is_null

DEFAULTS = dict(table_min=.35, cell_min=.65, agreement_min=.25,
                agreement_one_min=.55, cell_one_min=.75)


def decide(cell, export):
    text=str(cell.get('text') or '').strip()
    score=float(cell.get('conf') or 0)
    legacy=float(export.get('conf_pass_rate',.5))
    if is_null(text):return '', 'explicit_null_mark' if text else 'blank', 0.
    options=export.get('source_confidence_policy',{})
    if not options.get('enabled',False):
        return (text,'accepted',legacy) if score>=legacy else ('','rejected',legacy)
    limits={**DEFAULTS,**options}
    # Arrow descendants inherit source provenance; do not interpret their empty
    # underlying crops as independent blank evidence.
    if cell.get('filled_by'):
        return (text,'arrow',legacy) if score>=legacy else ('','rejected_arrow',legacy)
    if cell.get('frame_only_blank'):
        return '', 'rejected_frame_only', 1.
    table=str(cell.get('text_page') or '').strip()
    crop=str(cell.get('text_cell') or '').strip()
    agreement=bool(key(table) and key(table)==key(crop)==key(text))
    margin=float(options.get('source_conflict_margin',0))
    if margin and key(table) and key(crop) and key(table)!=key(crop) and key(text)==key(crop):
        tc=float(cell.get('conf_page') or 0);cc=float(cell.get('conf_cell') or 0)
        if tc>=limits['table_min'] and cc-tc<margin:
            return table,'accepted_table_margin',limits['table_min']
    if agreement:
        threshold=limits['agreement_one_min'] if key(text)=='1' else limits['agreement_min']
        reason='agreement'
    elif cell.get('source')=='page_ocr' and key(table)==key(text):
        threshold=limits['table_min'];reason='table'
    elif key(crop)==key(text):
        threshold=limits['cell_one_min'] if key(text)=='1' else limits['cell_min'];reason='cell'
    else:
        threshold=legacy;reason='unknown_source'
    if score>=threshold:return text,'accepted_'+reason,threshold
    # A rejected crop reading must not hide an already observed table token.
    # Keep singleton-one fallback at the original threshold to limit frame noise.
    if reason=='cell' and key(table):
        table_limit=max(legacy,limits['table_min']) if key(table)=='1' else limits['table_min']
        if float(cell.get('conf_page') or 0)>=table_limit:
            return table,'accepted_table_fallback',table_limit
    return '','rejected_'+reason,threshold

