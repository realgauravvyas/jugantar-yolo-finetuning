# Bengali OCR pilot

The eight Jugantar exports contain 41,114 linked text fields with a Bengali letter. An earlier spot check found exact agreement between the crop and saved text on 8 of 18 assessable examples. This pilot uses the saved annotations as provisional labels. [Field profile](../results/ocr-field-profile.json) · [Human spot check](https://github.com/Sritama401/bengali-newspaper-ocr/blob/53e5c332a0c27effe542aad0fa472450fe59d14e/audit_inspection/human_transcription_audit_report.md)

## Data and design

I sampled 320 short heading and subheading crops from 51 training issues and selected 48 crops from eight different validation issues. The training selection contains 273 fields tagged `manual` and 47 tagged `prediction-changed`. These tags are export metadata. Every selected crop was readable as an image, each split had unique image hashes, and no exact image hash or issue date crossed the two splits. The layout test issues were held back.

I compared the released GLM-OCR checkpoint, its rank-8 LoRA, and the released and adapted PaddleOCR-VL 1.6 checkpoints. The adapters cover language-model query and value projections. Each training run used 320 crops for one pass, with batch size one and gradient accumulation over four crops. GLM-OCR used a learning rate of `1e-4`. The Paddle run used `2e-5` to test a smaller adjustment to the stronger baseline. Runs used BF16 on a 12 GB RTX 3060. [GLM-OCR training guide](https://github.com/zai-org/GLM-OCR/blob/main/examples/finetune/README.md) · [PaddleOCR-VL 1.6 model card](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6)

For every model, I decoded up to 192 new tokens per crop. Character and word error rates are corpus totals divided by reference character and word counts, after Unicode NFC and whitespace normalization. Insertions can push either rate above 100%. The validation sample measures agreement with stored text. An accuracy claim needs an independently transcribed reference set.

## Results on 48 validation crops

| Model | CER | WER | Exact matches | Training time |
|---|---:|---:|---:|---:|
| GLM-OCR, released | 75.5% | 109.1% | 0/48 | — |
| GLM-OCR, LoRA | 116.1% | 128.7% | 0/48 | 61.6 s |
| PaddleOCR-VL 1.6, released | 27.5% | 63.6% | 1/48 | — |
| PaddleOCR-VL 1.6, LoRA | 25.0% | 60.8% | 2/48 | 64.8 s |

PaddleOCR-VL 1.6 LoRA changed CER by -2.5 points against the released checkpoint. The results apply to these saved annotations and are a guide for the next human-reviewed experiment. [Issue-level counts and intervals](../results/bengali-ocr-pilot-metrics.json)

## Run it locally

The commands use Python 3.11, CUDA PyTorch 2.11, Transformers 5.3, PEFT, and Pillow. From the repository, set `$project` to the Jugantar working folder containing `github-repo`, `data`, `source-exports`, and `weights`. Store the released Hugging Face checkpoints locally under `weights/GLM-OCR` and `weights/PaddleOCR-VL-1.6`. The experiment used GLM-OCR revision `2e85a62840ccac27daa451df36c736c4636b8628` and PaddleOCR-VL revision `132c45f52c0a26ed5a6b2f6bd8e3985794cc27dd`.

```powershell
$pilotData = Join-Path $project 'ocr/weak-short-regions-v1'
python scripts/prepare-glm-ocr-pilot.py $project $pilotData
python scripts/train-ocr-pilot.py "$project/weights/GLM-OCR" $pilotData "$project/ocr/glm-ocr-lora-v1"
python scripts/benchmark-paddle-ocr-pilot.py "$project/weights/PaddleOCR-VL-1.6" $pilotData "$project/ocr/paddle-ocr-vl-1-6-metrics.json"
python scripts/train-ocr-pilot.py "$project/weights/PaddleOCR-VL-1.6" $pilotData "$project/ocr/paddle-ocr-vl-1-6-lora" --paddle-baseline "$project/ocr/paddle-ocr-vl-1-6-metrics.json" --learning-rate 0.00002
```

## Independent evaluation

The next comparison should use crops independently transcribed by Bengali readers, with uncertain cases checked by a second reader. Keep all crops from an issue together. Score the released and adapted models on the same inputs and report paired issue-level confidence intervals on CER and WER changes. Test page-level OCR and reading order separately after the crop-level comparison.
