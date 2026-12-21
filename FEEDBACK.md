# Working with returned reviews

Each feedback ZIP represents one survey, one result version and one tester's saved work. The tester downloads it locally and decides where to send it. Treat the contents as survey data. Notes, historical edits and cropped images may include information beyond the final workbook.

## Identify the survey

Start with `manifest.json`. The format is versioned with `schemaVersion`. The random `testerId` identifies a local workspace. Two people using the same copy will share an ID.

Use `document.binding.pdfSha256` to match a PDF by its contents even if someone renames it. Also compare `pipelineVersion`, `worksheetSha256` and `sourceGeometrySha256` inside the binding before applying row or column coordinates to another result. Different runs can place the same writing at different worksheet positions.

The manifest lists saved revision numbers, counts and a SHA-256 digest and byte length for each payload file. Check these before processing a returned copy. Keep the original ZIP. If the same tester sends an updated review, compare the revision numbers and avoid counting an unchanged correction twice.

## Read the records

JSONL files use UTF-8 and hold one JSON object per line. An empty file means there were no matching records. Page, grid and worksheet indices start at zero. The first data row is Excel row 2. For example, worksheet key `0:5` means cell **F2** before row exclusions. Source boxes use pixel coordinates on the oriented scan, in left, top, right, bottom order.

| Path in the ZIP | Contents |
| --- | --- |
| `review/state.json` | Tags attached to selected worksheet cells, scan cells, text boxes or regions. The progress object records the page, selection and navigation position. |
| `review/tags.jsonl` | Tagged selections and the links from each selection to worksheet values and source images. |
| `review/flags.jsonl` | Automatic field checks. Each entry keeps the original reading, rule, explanation, source location and any linked worksheet values. An empty link list means the source has no worksheet target. |
| `review/difficult-cases.jsonl` | Active bookmarks with source locations and the reviewer's notes. |
| `review/difficult-history.jsonl` | Bookmark changes, including removal. |
| `review/crops/` | Source images for tagged selections, bookmarks and field flags with usable coordinates. Large regions can have an omission reason instead. |
| `review/corrections.jsonl` | Current replacements, clears and excluded rows. Check the status of edits in excluded rows. |
| `review/correction-history.jsonl` | Changes by revision, including earlier values, reversions and restored rows. |
| `candidates/candidates.jsonl` | Groups of corrected targets with OCR evidence and eligibility reasons. Read each group's `target_cells`. |
| `candidates/images/` and `candidates/cells/` | Row and cell PNGs when a crop could be verified. Use the image paths and digests in the candidate record. |

The feedback file is a record of the review. Resume a session from the original local workspace. Keep the reviewed workbook separately if you also need the complete observations.

## Decide what can be used for handwriting recognition

All v1 feedback starts with training disabled. A reviewer can fix a spreadsheet correctly without transcribing the handwriting. For example, a scan may say `0.48g` while the weight column needs `0.48`. Training a reader on the shorter text would teach it to drop the visible letter.

1. Set aside the five supplied examples for evaluation. Match source documents against your protected evaluation and development sets before assigning any split. Keep repeated pages, versions and crops of the same source together.
2. Use the latest effective edits for a particular review. Resolve disagreements between testers against the image. A tag or difficult mark alone does not supply a label.
3. Inspect the `role`, `reasons`, OCR alternatives, source links and crop for each target. Keep `output_only` changes for worksheet evaluation. Arrow copies, inferred metadata, blanks, ambiguous links and formatting-only edits cannot establish literal text.
4. A `literal_candidate` still needs human verification. Check every visible character and make sure no neighboring writing has entered the crop. An edited cell gives no transcript for the rest of its row. Use a whole-row crop only after verifying the complete visible row or preparing an independently verified span.
5. Record the approved transcript separately with its source identifiers, image digest and split. Preserve the submitted review unchanged.

The application neither trains a model nor sends examples automatically.

[Reviewing a survey](REVIEWING.md) · [Setup](README.md)
