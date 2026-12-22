from .header_sources_v10 import apply_header_sources

from .improved_v9 import apply_improved_v9

def apply_improved_v10(records, current, grids, context):
    output, trace = apply_improved_v9(records, current, grids, context)
    output, headers = apply_header_sources(output, grids)
    return output, trace + headers

