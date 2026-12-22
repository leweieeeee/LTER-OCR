from .improved_v7 import apply_improved_v7

from .zero_recovery_v8 import recover_supported_zeros

def apply_improved_v8(records, current, grids, context):
    output, trace = apply_improved_v7(records, current, grids, context)
    output, recovered = recover_supported_zeros(output, grids, trace)
    return output, trace + recovered

