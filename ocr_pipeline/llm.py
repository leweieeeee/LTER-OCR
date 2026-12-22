def validate_response(value,schema):
    """Validate the JSON-schema subset used by these local calls without extra dependencies."""
    typ=schema.get('type')
    checks={'object':lambda v:isinstance(v,dict),'array':lambda v:isinstance(v,list),
            'string':lambda v:isinstance(v,str),'integer':lambda v:isinstance(v,int) and not isinstance(v,bool),
            'number':lambda v:isinstance(v,(int,float)) and not isinstance(v,bool),'boolean':lambda v:isinstance(v,bool),
            'null':lambda v:v is None}
    if typ in checks and not checks[typ](value):raise ValueError(f'LLM response type differs from {typ}')
    if 'enum' in schema and value not in schema['enum']:raise ValueError('LLM response is outside schema enum')
    if isinstance(value,str) and len(value)>schema.get('maxLength',float('inf')):raise ValueError('LLM response string exceeds schema limit')
    if isinstance(value,list):
        if len(value)>schema.get('maxItems',float('inf')):raise ValueError('LLM response array exceeds schema limit')
        for item in value:validate_response(item,schema.get('items',{}))
    if isinstance(value,dict):
        if not set(schema.get('required',[]))<=set(value):raise ValueError('LLM response lacks required fields')
        props=schema.get('properties',{})
        if schema.get('additionalProperties') is False and set(value)-set(props):raise ValueError('Unexpected LLM response fields')
        for k,v in value.items():
            if k in props:validate_response(v,props[k])
    return value

