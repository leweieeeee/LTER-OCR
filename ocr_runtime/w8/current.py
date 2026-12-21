from ocr_pipeline.w8_hard import api

from ocr_pipeline.w8_rows.arrows import apply_row_arrows

from ocr_pipeline.w8_rows.columns import apply_row_column_rules

from ocr_pipeline.w8_rows.field_fixes_v15 import apply_candidate_v15

from ocr_pipeline.w8_rows.field_rules import apply_field_rules

from ocr_pipeline.w8_rows.mark_candidate_v14 import apply_marks

from ocr_pipeline.w8_rows.transfer_candidate_v13 import apply_code_rules, apply_circled_count_rules, apply_printed_index_rules, apply_refined, apply_stock_transfer_rules, apply_structure_rules, apply_tilted_repeats, apply_zero_rules

from ocr_pipeline.w8_rows.transfer_candidate_v13.rules import _carry_links

from ocr_pipeline.w8_rows.weight_rules import apply_weight_rules

def apply_current(records, grids, arrows, context):
    hard = api.process(records, grid_inputs=grids, arrow_inputs=arrows, context=context, mode="hard")
    frame = hard["candidate"]
    traces = {"hard": [entry for entry in hard["trace"]
                       if entry["raw"] != entry["candidate"] or entry["arrow_link"]["candidate_effective"]
                       or entry.get("w8_review")]}
    frame, traces["row_columns"] = apply_row_column_rules(records, frame, grids, context)
    frame, traces["row_arrows"] = apply_row_arrows(records, frame, grids, context)
    arrows = frame
    frame, traces["weights"] = apply_weight_rules(records, frame, grids, context)
    frame, traces["fields"] = apply_field_rules(records, frame, grids, context)
    traces["links"] = []
    _carry_links(arrows, frame, traces["links"])
    stages = (
        ("v13_stock", apply_stock_transfer_rules),
        ("v13_structure", apply_structure_rules),
        ("v13_zero", apply_zero_rules),
        ("v13_counts", apply_circled_count_rules),
        ("v13_index", apply_printed_index_rules),
        ("v13_codes", apply_code_rules),
        ("v13_refined", apply_refined),
        ("v13_tilted_repeats", apply_tilted_repeats),
    )
    for name, function in stages:
        frame, traces[name] = function(records, frame, grids, context)
    frame, traces["v14_marks"] = apply_marks(records, frame, grids, context, traces["v13_refined"])
    frame, traces["v15_fields"] = apply_candidate_v15(records, frame, grids, context)
    return frame, traces

