import json

import re

from .common import norm_label

from .confidence_policy import decide as confidence_decide

def _header_context(value):
    text=str(value or '').strip()
    remainder=re.sub(r'\bTRANSECT\b',' ',text,flags=re.I)
    remainder=re.sub(r'\s+',' ',remainder).strip(' :;,.')
    if not remainder:
        return {'SITE':'','TRANSECT':'','status':'missing_site_and_transect'}
    match=re.fullmatch(r'([A-Za-z]{3,8})\s*(\d*)',remainder)
    reserved={'SITE','TRANSECT','COUNT','SIZE','SPECIES','SPCODE'}
    if match and norm_label(match[1]) not in reserved:
        return {'SITE':match[1].upper(),'TRANSECT':match[2],
                'status':'literal_site_header' if match[2] else 'literal_site_without_transect'}
    if re.fullmatch(r'\d+',remainder):
        return {'SITE':'','TRANSECT':remainder,'status':'numeric_transect_without_site'}
    return {'SITE':'','TRANSECT':'','status':'unrecognized_panel_header'}


def _count_value(value):
    text=str(value or '').strip()
    if re.fullmatch(r'\d+(?:\.\d+)?',text):
        return text
    match=re.fullmatch(r'\(\s*(\d+(?:\.\d+)?)\s*\)',text)
    return match[1] if match else None


def _ink(cell):
    try:
        return float(cell.get('ink') or 0)
    except (TypeError, ValueError):
        return 0.0


def _blocks(info):
    grid=info['grid'];names=info['names'];cells=info['cells'];header_row=int(grid.get('header_row',0) or 0)
    size_columns=[column for column in range(grid.get('n_cols',0))
                  if norm_label(cells.get((header_row,column),{}).get('text',''))=='SIZE']
    blocks=[]
    for index,size_column in enumerate(size_columns):
        end=size_columns[index+1] if index+1<len(size_columns) else grid.get('n_cols',0)
        species_headers=[]
        for row in range(header_row):
            for column in range(size_column,end):
                text=str(cells.get((row,column),{}).get('text') or '').strip()
                match=re.fullmatch(r'SP[_\s]*CODE\s*:\s*([A-Za-z0-9]{2,8})',text,re.I)
                if match:
                    species_headers.append({'row':row,'column':column,'text':text,
                                            'species':match[1].upper()})
        unique_species={item['species'] for item in species_headers}
        species_header=species_headers[0] if len(unique_species)==1 and species_headers else None
        panel_columns=[]
        for column in range(size_column+1,end):
            heading=str(cells.get((header_row,column),{}).get('text') or '').strip()
            if heading:
                panel_columns.append({'column':column,'name':names.get(column,f'COL_{column}'),
                                      'heading':heading,'context':_header_context(heading)})
        blocks.append({'size_column':size_column,'size_name':names.get(size_column,f'COL_{size_column}'),
                       'end_column':end,'species_header':species_header,
                       'species_header_candidates':species_headers,'species':species_header['species'] if species_header else '',
                       'panel_columns':panel_columns})
    return blocks


def _panel_source_text(cell):
    return str(cell.get('text') or cell.get('text_page') or cell.get('text_cell') or '').strip()


def _entry_decision(cell, original_export_policy):
    if original_export_policy is None:
        selected=_panel_source_text(cell)
        status='policy_not_provided' if selected else 'blank'
        threshold=None
    else:
        selected,status,threshold=confidence_decide(cell,original_export_policy)
        selected=str(selected or '').strip()
    if selected:
        return selected,status,threshold,True
    if status in {'explicit_null_mark','blank'}:
        return '',status,threshold,False
    raw=_panel_source_text(cell)
    if raw and _ink(cell)>0:
        return raw,status,threshold,False
    return '',status,threshold,False


def interpret_urchin_row(base,info,page_metadata,original_export_policy):
    grid=info['grid'];names=info['names'];cells=info['cells']
    page=str(base.get('_page') or getattr(info.get('page_dir'),'name',''))
    table=str(base.get('_table') or getattr(info.get('table_dir'),'name',''))
    try:
        row=int(base.get('_row',-1))
    except (TypeError,ValueError):
        return [],{},[{'page':page,'table':table,'issue':'non_observation_urchin_row',
                       'reason':'missing_or_invalid_source_row','source_row':base.get('_row')}]
    observations=[];routes={};audit=[]
    blocks=_blocks(info)
    if not blocks:
        audit.append({'page':page,'table':table,'row':row,'issue':'non_observation_urchin_row',
                      'reason':'no_literal_size_block_header'})
        return observations,routes,audit
    for field,value in (page_metadata or {}).items():
        if norm_label(field) in {'SITE','TRANSECT'}:
            continue
        if not str(base.get(field) or '').strip() and str(value or '').strip():
            base[field]=value
    page_site = str((page_metadata or {}).get('SITE') or '').strip().upper()
    contexts = [panel['context'] for block in blocks for panel in block['panel_columns']]
    numeric_transects = {context['TRANSECT'] for context in contexts if context['TRANSECT']}
    explicit_sites = {context['SITE'] for context in contexts if context['SITE']}
    if (re.fullmatch(r'[A-Z]{2,8}', page_site) and len(numeric_transects) == 1 and
            explicit_sites <= {page_site}):
        for context in contexts:
            if context['status'] == 'numeric_transect_without_site':
                context.update(SITE=page_site, status='numeric_transect_with_unambiguous_page_site')
    panel_headers=[]
    for block_index,block in enumerate(blocks,1):
        for panel in block['panel_columns']:
            panel_headers.append({'block':block_index,'column':panel['name'],
                                  'header':panel['heading'],'SITE':panel['context']['SITE'],
                                  'TRANSECT':panel['context']['TRANSECT'],
                                  'status':panel['context']['status']})
    if panel_headers:
        audit.append({'page':page,'table':table,'row':row,'issue':'urchin_panel_context_scoped',
                      'suppress_page_metadata_fields':['SITE','TRANSECT'],
                      'panel_headers':panel_headers})
    any_entry=False
    for block_index,block in enumerate(blocks,1):
        size_column=block['size_column'];size_name=block['size_name']
        size_cell=dict(cells.get((row,size_column),{}))
        raw_size_text=_panel_source_text(size_cell)
        size_text,status,size_threshold,size_accepted=_entry_decision(size_cell,original_export_policy)
        size_supported = (size_accepted and bool(re.fullmatch(r'\d+(?:\.\d+)?', size_text))
                          and not size_cell.get('filled_by') and not size_cell.get('frame_only_blank'))
        if size_accepted and size_text and not size_supported:
            audit.append({'page':page,'table':table,'row':row,'issue':'unresolved_urchin_size_value',
                          'block':block_index,'column':size_name,'value':size_text,
                          'source_fill_method':str(size_cell.get('filled_by') or ''),
                          'frame_only_blank':bool(size_cell.get('frame_only_blank')),
                          'policy_state':status,'policy_threshold':size_threshold})
        elif not size_accepted and _panel_source_text(size_cell):
            audit.append({'page':page,'table':table,'row':row,'issue':'urchin_size_rejected_by_original_confidence_policy',
                          'block':block_index,'column':size_name,'value':_panel_source_text(size_cell),
                          'policy_state':status,'policy_threshold':size_threshold,'ink':_ink(size_cell)})
        if block['species_header'] is None:
            audit.append({'page':page,'table':table,'row':row,'issue':'unresolved_urchin_species_header',
                          'block':block_index,'species_header_candidates':block['species_header_candidates']})
        for panel in block['panel_columns']:
            column=panel['column'];panel_name=panel['name'];heading=panel['heading']
            routes[f'{page}/{table}/{panel_name}']='COUNT'
            routes[f'{page}/{table}/{size_name}']='SIZE'
            panel_cell=dict(cells.get((row,column),{}))
            entry,policy_state,policy_threshold,confidence_supported=_entry_decision(
                panel_cell,original_export_policy)
            if not entry:
                audit.append({'page':page,'table':table,'row':row,
                              'issue':'non_observation_urchin_panel_entry',
                              'reason':'unreadable_positive_ink' if _ink(panel_cell)>0 else 'blank_or_rejected_entry',
                              'block':block_index,'column':panel_name,
                              'raw_value':_panel_source_text(panel_cell),'ink':_ink(panel_cell),
                              'policy_state':policy_state,'policy_threshold':policy_threshold})
                continue
            if not size_supported:
                audit.append({'page':page,'table':table,'row':row,
                              'issue':'non_observation_urchin_panel_entry',
                              'reason':'no_source_supported_numeric_size_on_same_row_in_block',
                              'block':block_index,'column':panel_name,'size_column':size_name,
                              'raw_value':_panel_source_text(panel_cell),'raw_size_value':raw_size_text,
                              'entry_policy_state':policy_state,'entry_policy_threshold':policy_threshold,
                              'size_policy_state':status,'size_policy_threshold':size_threshold})
                continue
            any_entry=True
            parsed=_count_value(entry) if confidence_supported else None
            context=panel['context']
            species_header=block['species_header']
            site_from_page = context['status'] == 'numeric_transect_with_unambiguous_page_site'
            field_sources={
                'SP_CODE':{'source_column':names.get(species_header['column'],'') if species_header else '',
                           'grid_column':species_header['column'] if species_header else None,
                           'source':'species_block_header','source_row':species_header['row'] if species_header else None,
                           'source_text':species_header['text'] if species_header else ''},
                'SITE':{'source_column':panel_name,'grid_column':column,'source':'panel_header',
                        'source_row':grid.get('header_row',0),'source_text':heading},
                'TRANSECT':{'source_column':panel_name,'grid_column':column,'source':'panel_header',
                            'source_row':grid.get('header_row',0),'source_text':heading},
                'COUNT':{'source_column':panel_name,'grid_column':column,'source':'panel_entry'},
                'SIZE':{'source_column':size_name,'grid_column':size_column,'source':'size_block_entry'},
                'SOURCE_ENTRY':{'source_column':panel_name,'grid_column':column,'source':'panel_entry'},
                'SOURCE_SIZE_ENTRY':{'source_column':size_name,'grid_column':size_column,
                                     'source':'size_block_entry'},
            }
            if site_from_page:
                field_sources['SITE'] = {'source': 'page_metadata', 'field': 'SITE', 'value': page_site,
                                         'supporting_numeric_panel_transect': context['TRANSECT']}
            item=base.copy()
            item.update({'SP_CODE':block['species'],'SITE':context['SITE'],'TRANSECT':context['TRANSECT'],
                         'SIZE':size_text,'COUNT':parsed or '', 'SOURCE_ENTRY':entry,
                         'SOURCE_SIZE_ENTRY':raw_size_text,
                         '_source_columns':json.dumps([panel_name,size_name],ensure_ascii=False),
                         '_authoritative_fields':json.dumps(
                             ['SP_CODE','SITE','TRANSECT','SIZE','COUNT','SOURCE_ENTRY','SOURCE_SIZE_ENTRY']),
                         '_field_source_columns':json.dumps(field_sources,ensure_ascii=False),
                         '_suppress_page_metadata':json.dumps(['SITE','TRANSECT']),
                         '_panel_column':panel_name,'_size_column':size_name,
                         '_urchin_source_cell_routes':json.dumps({
                             'SP_CODE':species_header,
                             'SITE':{'row':grid.get('header_row',0),'column':column,'header':heading,
                                     'value':context['SITE'],'status':context['status'],
                                     **({'source': 'page_metadata'} if site_from_page else {})},
                             'TRANSECT':{'row':grid.get('header_row',0),'column':column,'header':heading,
                                         'value':context['TRANSECT'],'status':context['status']},
                             'COUNT':{'row':row,'column':column,'header':panel_name,'text':entry},
                             'SIZE':{'row':row,'column':size_column,'header':size_name,
                                     'text':raw_size_text,'value':size_text},
                         },ensure_ascii=False),
                         '_interpretation_status':('parsed_urchin_count' if parsed else
                                                   'unparsed_urchin_count' if confidence_supported else
                                                   'low_confidence_urchin_entry_preserved_for_review')})
            observations.append(item)
            if context['status'] in {'unrecognized_panel_header','missing_site_and_transect'}:
                audit.append({'page':page,'table':table,'row':row,'issue':'unresolved_urchin_panel_header',
                              'block':block_index,'column':panel_name,'header':heading,
                              'site':context['SITE'],'transect':context['TRANSECT'],
                              'status':context['status']})
            if not parsed:
                audit.append({'page':page,'table':table,'row':row,'issue':'unparsed_urchin_count',
                              'block':block_index,'column':panel_name,'value':entry,
                              'policy_state':policy_state,'policy_threshold':policy_threshold,
                              'confidence_supported':confidence_supported})
    if not any_entry:
        audit.append({'page':page,'table':table,'row':row,'issue':'non_observation_urchin_row',
                      'reason':'no_entry_with_supported_numeric_size_in_the_same_block',
                      'size_values':[str(cells.get((row,block['size_column']),{}).get('text') or '')
                                     for block in blocks]})
    return observations,routes,audit

