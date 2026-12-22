# Reviewing a survey

Use the **Original scan** to decide what was written. The **Reconstructed table** shows how the program placed the readings. **Excel output** shows what will appear in the workbook. Selecting a linked value highlights its source across the views.

## Try one correction

1. Choose any of the five examples in **Document**. Select **Latest**, then **Next uncertain** to visit a reading that needs attention. Use **Next error** to inspect differences from the linked reference.
2. Open **Inspector**. Check the original reading against the scan. An amber **!** gives a reason to review the field. The OCR can be confident that it read the characters correctly even when the letters violate a numeric field's format.
3. Select the linked worksheet cell and enter the correct value in the edit bar. For example, if a scan says `0.48g` and the column takes a number, enter `0.48` and choose **Apply**. The original OCR stays available.
4. Select a source you want another reviewer to check. Choose **Mark difficult** in the inspector and add a short note about what you see. Choose **Tag selection**, select the intended target, enter tags such as `units` or `unclear digit` and choose **Save tags**. Use **Tagged items** to find them again. A bookmark or a tag leaves the value and its score alone.
5. On a multi-page survey, move to the second page and select a cell. Wait for saving to finish. Close the viewer, reopen the same installation and check that you can continue from the saved selection.

## What deserves a second look

| What you see | What to do |
| --- | --- |
| An amber **!** | Check the field rule in the inspector. Failed number, date, site and side checks keep the original reading visible. |
| Low OCR confidence | Zoom in on the writing. Use the reading selector to compare earlier readings when available. |
| Several worksheet entries linked to one source | Check the original once, then check which rows should inherit it. A repeated value may come from an arrow. |
| A blank or a standalone dash | Leave an empty field empty. Confirm that a nearby stroke belongs to this row before filling it in. Preserve written zeros and signs. |
| A row that should be absent | Use **Exclude row**. Check the selection before exporting. Excluded rows are omitted from the reviewed workbook. |
| Writing you cannot resolve | Keep the reading, flag the source and describe the ambiguity. A guess can later look like a confirmed correction. |

**Next uncertain** visits low-confidence readings and field checks, including high-confidence ones. It groups repeated uses of the same writing. **Next error** relies on linked reference answers. A dash in **Accuracy** means there are no verified comparisons for that scope. A new PDF alone cannot establish an accuracy score. **Compare versions** needs a previous result for the same survey.

## Save, resume and return your work

Use one extracted copy per tester. Keep the application folder in a writable location. Reopen that copy to resume. A new extraction starts with a new workspace. Use the document selector to switch between saved surveys.

Applied corrections, row exclusions, difficult cases, tags and the last review position are stored locally under `local_review/studio/data/`. To make a private backup, stop the server and copy the entire data folder together with the matching application version. It can include full PDFs and page images.

If two browser windows change the same survey, check the save warning before continuing. Keep one editing window open, verify which values were saved and resolve any conflict before downloading feedback.

### Which file should I send?

- **Export Excel** produces a workbook with the current values in survey column order. Use it for checking the final observations.
- **Download feedback ZIP** opens a summary. Choose **Save ZIP** to download the feedback for the open survey. This is the file the project maintainer needs for studying corrections. Download a fresh copy after further edits. Repeat for each survey you reviewed.

Send the ZIP privately through the channel agreed with the maintainer. The feedback can contain survey names, numbers, notes, tags and small images of handwriting, including neighboring cells in a row. Check that you have permission to share that material. The viewer leaves sending the file to you. Keep the workspace if you want to resume later.

[Back to setup](README.md)
