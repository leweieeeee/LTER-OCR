from .improved_v8 import apply_improved_v8

from .literal_count_v9 import apply_literal_counts

from .source_codes_v9 import apply_source_codes

from .stroke_sources_v9 import apply_connected_sources

def apply_improved_v9(records, current, grids, context):
    output, trace = apply_improved_v8(records, current, grids, context)
    output, counts = apply_literal_counts(output, grids)
    output, codes = apply_source_codes(output, grids, context)
    output, strokes = apply_connected_sources(output, grids, context)
    return output, trace + counts + codes + strokes

