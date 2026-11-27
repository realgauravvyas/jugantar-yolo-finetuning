# Jugantar layout fine-tuning

## Objective

Measure whether fine-tuning improves five-class layout agreement over the original IndicDLP YOLOv10x checkpoint. Identify whether any change comes with better localisation, fewer missed captions or subheadings, or a different inference cost. The overnight comparison uses corrected or model-assisted Label Studio exports, so it is a provisional engineering comparison. Independent human reference annotations are required for a claim about layout accuracy.

## Data and split

The eight source JSON exports and their original scan images are saved here. The latest audit found 51,056 rectangles in 799 of 800 scans. Dataset preparation kept the original scans, excluded the one unannotated page and removed 14 exact duplicate label rows. No issue date occurs in more than one split. The frozen split uses 599 training pages from 84 issues, 92 validation pages from 14 issues and 108 test pages from 14 issues. The test references contain 63 captions and 110 image regions. The conflict-screened training subset contains 383 pages. It excludes training pages with any cross-label pair at IoU ≥ 0.80 and the individually flagged advertisement page if it falls within training. The screened recipe changes the training corpus size and composition.

## Comparison

| Run | Initialisation | Training input | Question |
|---|---|---|---|
| Reference | Original IndicDLP YOLOv10x | Evaluation only | How closely does the released detector agree with the current five-class exports? |
| 01 | IndicDLP YOLOv10x | 599 pages, 1024 px | Does domain-specific adaptation on the full training set improve the checkpoint? |
| 02 | IndicDLP YOLOv10x | 383 conflict-screened pages, 1024 px | Is agreement stronger with fewer cross-label conflicts despite fewer training pages? |
| 03 | YOLO26m released detection weights | Same 599 pages, 1024 px | How does a newer general-purpose detector compare when tuned on the same documents? Initialisation and architecture both differ. |
| 04 | IndicDLP YOLOv10x | Same 599 pages, 1280 px | Does training with more image detail help captions, subheadings or localisation? |
| 05 | YOLO26x released detection weights | Same 599 pages, 1024 px | Does scaling from YOLO26m to YOLO26x improve document accuracy enough to justify its inference cost? |

Runs have a 30-epoch budget, validation-based checkpoint selection, SGD and fixed seed 42. Mixed precision is enabled. The normal batch size is two, with a batch-size-one retry for GPU memory failures. The comparison evaluates every checkpoint at 1024 px using the same score threshold and prediction cap. The original model uses a recorded mapping from relevant IndicDLP classes to the five target classes. Advertisements, page furniture, tables and formulae are excluded from that mapping. This differs from the older Batch 06 benchmark.

Run 05 waits for the main queue to release the GPU and starts only if at least 75 minutes remain before 09:55 IST. The checkpoint is verified against the vendor's release checksum. At 640 px, Ultralytics reports 56.9 versus 52.5 COCO end-to-end mAP for YOLO26x and YOLO26m, with 194.4 versus 68.4 GFLOPs. Those figures describe the vendor's test and measure a different domain. The Jugantar comparison measures both accuracy against the shared reference and GPU latency. [Ultralytics model benchmarks](https://docs.ultralytics.com/models/yolo26/)

Primary outcome is mAP50–95. Secondary outcomes are mAP50, mAP75, per-class AP, recall at confidence 0.25 and the median GPU inference time. The paired bootstrap resamples the 14 test issues to estimate a 95% confidence interval for each change against the original checkpoint. This interval reflects the observed sample and its labels. It does not quantify label uncertainty or variation across training seeds. Advertisement-specific false-positive rates need separately drawn advertisement regions on the test set.

## Results and files

- `logs/queue-status.json` records the current stage, attempts, checkpoints and exit status.
- `logs/yolo26x-status.json` records the optional fifth run and its retry or deferral status.
- `runs/<experiment>/results.csv` records training and validation by epoch. `weights/best.pt` is selected on validation.
- `runs/<experiment>/evaluation/metrics.json` records comparable validation and test scores, with per-page detections saved separately.
- `reports/overnight-result-summary.md` and `.csv` are generated after the queue and original-checkpoint evaluation finish.
- `data/split-manifest.csv` identifies every train, validation and test scan. `data/test.txt` lists the scans for independent reannotation. To create fresh test references, annotators can start from the images with existing labels and detector outputs hidden, resolve disagreements, and freeze the result before scoring again.
