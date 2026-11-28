# Bengali OCR pilot

The eight checked Jugantar exports contain 50,148 text regions. Of these, 41,731 link to a nonempty text field, including 41,114 fields with a Bengali letter. The training issues account for 30,152 nonempty fields, including 29,669 with a Bengali letter. These are candidate region–text pairs. The structural audit did not compare the text with the scanned print. Of the 41,731 fields, 24,955 already contain multiple lines. A field without line breaks can also refer to several printed lines. The `manual` export tag appears on 12,415 fields and the tag alone says little about who independently checked the text.

The earlier Cycle 1 human spot check found exact matches for 8 of 18 assessable crops. The corresponding counts were 6 of 9 in the manual-reference collection and 2 of 9 in the model-assisted collection. The sample is too small to estimate accuracy across the corpus. The 8,065 retained Cycle 1 pairs and the group field counts come from different checks and can overlap. [Human spot check](https://github.com/Sritama401/bengali-newspaper-ocr/blob/53e5c332a0c27effe542aad0fa472450fe59d14e/audit_inspection/human_transcription_audit_report.md)

## First experiment

1. Start with headings and subheadings. Select crops from the existing training issues and inspect the actual printed lines. Split multi-line crops at the printed line boundaries, align text with each line and correct it from the scan. Save each line image and its transcription together, with the source issue, page, region ID and review status in a local manifest. Keep historical spellings and keep unclear crops for a separate review queue.
2. Build a small baseline set of about 200–300 independently transcribed lines across the held-out issues, with a mix of clear and faded print. Have a Bengali reader work from the images without seeing the draft text, and have a second reader check uncertain cases and a sample. Keep validation and test issues separate from training. Use validation to choose settings and reserve the test for the final comparison.
3. Score the released Tesseract `tessdata_best` Bengali model first. Fine-tune its `ben` LSTM using `tesstrain` on the confirmed training lines. Start with a few hundred verified training lines to check the workflow before scaling. The `tesstrain` format uses one PNG or TIFF line image and a matching `.gt.txt` file. Keep an issue-based split outside the default random line split. [Bengali weights](https://github.com/tesseract-ocr/tessdata_best/blob/main/ben.traineddata) · [Tesseract training workflow](https://github.com/tesseract-ocr/tesstrain#provide-ground-truth-data)
4. Evaluate the original and adapted models on the same fixed test crops. Apply the same Unicode NFC and whitespace rules to predictions and references. Report corpus CER and WER, using total edit distance divided by total reference characters or words, and a paired confidence interval on the change by resampling issues. A negative change in CER or WER means fewer errors. Break out results by region role only where sample sizes support it. Test full pages separately to measure the effect of region detection and reading order.

## Reproduce the structural check

```powershell
python scripts/profile-jugantar-ocr.py --source source-exports --manifest data/split-manifest.csv --output results/ocr-field-profile.json
```

The profile stores counts only. The OCR recognition baseline and training remain future experiments.
