# LTER OCR v1

Turn a handwritten ecological survey PDF into a reviewable Excel sheet. Select an output cell to see the writing on the scan, the reconstructed table and the OCR readings behind it. Correct a value, flag a difficult case or add tags, then pick up where you left off.

[Download v1](https://github.com/leweieeeee/LTER-OCR/archive/refs/tags/v1.zip) · [Review a survey](REVIEWING.md) · [Read returned feedback](FEEDBACK.md)

![Frond Density page 1. The source scan, reconstructed table, inspector and worksheet highlight the same circled 11 in K5.](local_review/studio/examples/preview.png)

## Try the visualizer

Extract the ZIP to a short, writable folder such as `LTER-v1` under your home folder. Use a separate copy for each tester. On Windows, install 64-bit Python 3.11 with the Python launcher. Open PowerShell in the folder containing this README.

```powershell
.\setup.cmd demo
.\start.cmd
```

The first command creates a local Python environment and installs the viewer dependencies. Leave the terminal open while using the app at [127.0.0.1:8791](http://127.0.0.1:8791/). Press **Ctrl+C** in the terminal to stop it. On subsequent visits, double-click **start.cmd** in the same folder.

If Python 3.11 is already active in a terminal but the Windows launcher cannot find it, first run `python -m venv .venv` in that folder. The setup commands will use the environment you created.

Five saved surveys are ready to review without installing the OCR models. Choose one from **Document**. **Latest** and **Previous** show two sets of readings for the same scan. **Compare versions** shows where they differ. Each tester starts with a clean review history.

| Survey | Collection month | Pages | Worksheet rows in Latest |
| --- | --- | ---: | ---: |
| Detritus | February 2025 | 1 | 45 |
| Frond Density | April 2025 | 6 | 54 |
| Quad | February 2025 | 5 | 189 |
| Fish | May 2025 | 4 | 20 |
| Frond Loss | December 2025 | 3 | 25 |

Try **Frond Density**, page 1, cell **K5**. The circled 11 was read as `(11).`. The amber **!** explains why this did not pass a numeric field check. Verify it against the scan, enter `11` in the edit bar and choose **Apply**. Use **Next uncertain** to move to another reading.

**Accuracy** shows checked cells on each page and across files. Only cells with linked answers contribute to the score. The five examples demonstrate the review process and do not establish accuracy on new surveys.

## Process your own PDF

Stop the viewer if it is running. Install and start [Ollama](https://ollama.com/download). Run the following commands in the same folder. The full setup uses the CPU version of PaddlePaddle and includes the viewer. Initial setup downloads the stock models and the local text model. The fine-tuned handwriting reader is included in the ZIP.

```powershell
.\setup.cmd
.\.venv\Scripts\python.exe -m prepare_models --download
ollama pull qwen2.5:7b
.\.venv\Scripts\python.exe -m prepare_models --check --check-ollama
.\start.cmd
```

Choose **Upload PDF**. Use one type of survey per PDF, with visible titles and table headings. The app accepts up to 50 pages and 100 MB per PDF. Unlock password-protected PDFs first. Keep the server running until the survey is ready. After setup the OCR worker reads your PDF locally and sends header text boxes to Ollama on this computer.

The catalog covers 18 survey families, including seasonal and benthic fish, cryptic fish, quadrats, kelp, swath and UPC forms, plus detritus, frond density, frond loss, urchin, invertebrate brushes and BCE community surveys. Detection depends on the printed headings and layout. A recognized form can still contain missing rows, incorrect arrows or misread digits. Review the result before using it for analysis.

## Save and send a review

1. Inspect the highlighted scan when changing a worksheet value. Use **Mark difficult** for a bookmark and note, or **Tag selection** for searchable labels.
2. Wait for the save indicator before closing. The app keeps your survey, changes, bookmarks, tags and review position in `local_review/studio/data/`. Reopen the same copy to resume.
3. Choose **Export Excel** for the reviewed workbook. Choose **Download feedback ZIP** and then **Save ZIP** for the file to return to the project maintainer. Repeat for each reviewed document.

**Share the ZIP privately.** It can include notes, past edits and images of handwriting. The app sends nothing to the maintainer automatically. Keep your local data folder private. It contains more information than the feedback ZIP, including the PDFs you uploaded.

## How v1 reads a survey

The app straightens each page, reads the whole page with PaddleOCR, reconstructs the table grid and checks arrows. It rereads uncertain cells and uses the bundled [epoch 3 handwriting model](models/row-reader-v3/) for selected unresolved rows and panels. Field checks keep suspect written readings visible and explain the reason in the inspector. Standalone dashes export as blanks.

The local Qwen 2.5 7B text model locates survey headings and values in OCR text. The app then assigns metadata, assembles records in survey order and links them back to the page. The [survey profiles](local_review/studio/profiles/) provide column layouts and vocabulary. Only the five examples come with linked reference answers and a previous result. Keep those examples separate from new training data.

For a PDF used to build a survey profile, v1 uses its schema and the species list and skips the aggregated field vocabulary. For PDFs represented in site history, it uses sites supported by independent sources. This prevents a survey from supplying its own answers. Some automatic suggestions for these older PDFs can differ from the research workspace.

Each feedback download preserves original and reviewed values separately. It also records the scan locations and includes verified crops when available. The [feedback guide](FEEDBACK.md) explains which corrections may be useful for handwriting recognition and how to keep inferred values, copied text and protected examples out of training.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| The browser does not open | Keep the terminal open and visit [the local viewer](http://127.0.0.1:8791/). For a different port, run `.\.venv\Scripts\python.exe -m local_review.studio.server --port 8792 --open`. |
| An upload reports a missing model | Complete the full setup in the same environment. Run `ollama list` and check for `qwen2.5:7b`. The Ollama service must be running on this computer. |
| The bundled reader is missing or changed | Extract a fresh copy of v1 to a different folder. Preserve your existing data folder. |
| A survey cannot be identified | Check the scan orientation, visible title and column labels. Separate mixed survey types into different PDFs. |
| A save fails or conflicts | Keep the page open. Check write access, free disk space and other open tabs. Resolve the conflict and wait for saving to finish before downloading feedback. |
