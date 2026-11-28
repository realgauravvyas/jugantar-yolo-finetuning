# Fine-tuning YOLO for Jugantar newspaper layout

**Gaurav Vyas · IDEAS-TIH Autumn Internship 2026**

I worked on separating headings, subheadings, body text, pictures and captions on scanned Bengali newspaper pages. This repository contains my work on preparing the group's annotations for YOLO fine-tuning and comparing the resulting detectors. The aim is to improve the layout stage of a future offline Bengali newspaper reader.

## What I worked on

- Annotated 100 Jugantar scans in Batch 05. The checked export contains 6,575 boxes.
- Built the five-class YOLO training set from the group's Label Studio exports. I checked image hashes and box coordinates, kept issue dates together when splitting the data, and removed 14 exact duplicate box rows.
- Set up a reproducible comparison against the released IndicDLP model, with the same test pages and scoring rules for all checkpoints.

The eight interns contributed the source annotations. Shreyosee Sen led an earlier annotation quality review. Rajdip Dhar's Batch 06 pilot provided a starting point for the layout comparison. This repository covers my follow-up fine-tuning and evaluation work. [Rajdip's layout studio and pilot](https://github.com/RajdipDhar2007/IndicDLP-Live-Layout-Studio)

## Data and experiment

The group exports contain **51,056 boxes on 799 annotated scans**. One of the 800 scans had no boxes and was excluded. I split by issue date, since different pages of one issue can look very similar. The screened training subset leaves out pages flagged for near-identical boxes with conflicting labels. The comparison captures both the effect of screening those labels and the effect of using fewer training pages.

| Split | Pages | Issue dates |
|---|---:|---:|
| Training | 599 | 84 |
| Validation | 92 | 14 |
| Test | 108 | 14 |
| Screened training subset | 383 | 74 |

The reference is the released IndicDLP YOLOv10x checkpoint. The runs compare fine-tuning at 1024 px, screening the training pages, training at 1280 px, and adapting YOLO26m and YOLO26x. Each checkpoint uses the same evaluation resolution of 1024 px. The primary metric is **mAP50–95**. I also record AP75, class-level AP, recall at a fixed confidence threshold and inference time. The uncertainty interval resamples whole newspaper issues. [Experiment protocol](docs/experiment-protocol.md) · [Split counts](docs/split-summary.json) · [IndicDLP checkpoint release](https://zenodo.org/records/15881917)

## Results for the viva

[Viva slides (PowerPoint)](presentations/Jugantar-YOLO-Viva.pptx) · [Completed results](results/README.md) · [Run times](results/overnight-timings.csv)

The results include all five training runs and the released baseline. The test exports include model-assisted boxes. A score on them measures how well the model agrees with those boxes. An independent accuracy check needs boxes drawn from the original scans without showing the annotator the model predictions.

The [viva notes](docs/viva-notes.md) explain the choices behind the split, model comparison and reported metrics.

## Bengali OCR pilot

I compared released and adapted versions of GLM-OCR and PaddleOCR-VL 1.6 on the same 48 Jugantar crops from separate validation issues. PaddleOCR-VL 1.6 had the lowest error against the saved transcriptions. The next measurement uses independently transcribed Bengali references. [Design and results](docs/bengali-ocr-pilot.md) · [Aggregate metrics](results/bengali-ocr-pilot-metrics.json) · [OCR field profile](results/ocr-field-profile.json)

## Reproduce a run

The original runs use Python 3.11, PyTorch 2.11.0 with CUDA 12.8, and an RTX 3060 with 12 GB VRAM. Install a suitable CUDA build of PyTorch for your machine, then install the other dependencies. The raw scans, Label Studio exports and model weights are kept outside Git.

```powershell
python -m pip install -r requirements.txt
```

Put authorized copies of the eight exports in `source-exports/`, using the filenames listed in [the audit script](scripts/audit-jugantar.py). Keep any separately stored originals for Batch 03 in `data/remote-scans/`, named by date and page. The audit reads those scans from local files. Put the released checkpoint in `weights/md2_PT_indicdlp_FT.pt` and check it against the [recorded checksum](docs/checkpoint-provenance.json).

```powershell
python scripts/audit-jugantar.py
python scripts/prepare-jugantar-training.py
python scripts/train-jugantar.py --weights md2_PT_indicdlp_FT.pt --data full --name 01-yolov10x-full-1024 --imgsz 1024 --batch 2 --epochs 30
python scripts/evaluate-jugantar.py --name 00-indicdlp-original-1024 --weights weights/md2_PT_indicdlp_FT.pt --imgsz 1024
python scripts/evaluate-jugantar.py --name 01-yolov10x-full-1024 --weights runs/01-yolov10x-full-1024/weights/best.pt --imgsz 1024
python scripts/summarize-jugantar.py
```

The prepared split is in `data/split-manifest.csv`. The training log and checkpoint are saved under `runs/`. The final comparison table is generated under `reports/`. The two queue scripts support sequential overnight experiments on Windows. To refresh the small results snapshot from an existing run folder, use `python scripts/export-viva-results.py --source "C:\path\to\training-folder"`.

## Data sources and terms

The newspaper scans come from the [CSSSC Jugantar collection at NDLI](https://www.ndl.iitkgp.ac.in/nw_document/csssc_jugantar/jugantar/1946). The public repository contains the training and evaluation scripts, aggregate results and a viva deck with schematic examples. The raw scans, Label Studio exports, OCR transcripts and training checkpoints stay outside Git. For scan use and reproduction, see the [NDLI terms](https://www.ndl.iitkgp.ac.in/terms) and the source organisation's conditions.

The released YOLOv10x baseline is credited to Nath, Kukkala, Khapra and Sarvadevabhatla. The [IndicDLP checkpoint record](https://doi.org/10.5281/zenodo.15881917) lists CC BY 4.0. Consult the [Ultralytics terms](https://www.ultralytics.com/license) for YOLO26, the Ultralytics training stack and any deployment or redistribution. The OCR pilots refer to the [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) and [PaddleOCR-VL 1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) model cards for model-specific terms.
