from .common import norm_label

def field_role(field,profile):
    n=norm_label(field)
    if n=='DATE':return 'date'
    if n in ('PLANT','PLANT_TAG','TAG','OLD_TAG','NEW_TAG'):return 'identifier'
    if n in ('SITE','SIDE','SP_CODE','C_P_T','DIR1','DIR2'):return 'code'
    if n=='COUNT' or n.endswith('_COUNT'):return 'int'
    if n=='SIZE' or n.endswith('_SIZE'):return 'decimal'
    typ=(profile or {}).get('type','text')
    return typ if typ in ('int','decimal','code','date') else 'text'

