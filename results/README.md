# Results snapshot

Saved on 28 November 2026, 09:44 India Standard Time.

Training scores below use the 92 validation pages. The best epoch in this table is the one with the highest validation mAP50–95 recorded in that completed run.

| Run | Completed epochs | Best observed epoch | Best validation mAP50–95 | Log |
|---|---:|---:|---:|---|
| `01-yolov10x-full-1024` | 26 | 14 | 43.36 | [Epoch metrics](01-yolov10x-full-1024-epochs.csv) |
| `02-yolov10x-screened-1024` | 22 | 10 | 40.42 | [Epoch metrics](02-yolov10x-screened-1024-epochs.csv) |
| `03-yolo26m-full-1024` | 30 | 30 | 38.11 | [Epoch metrics](03-yolo26m-full-1024-epochs.csv) |
| `04-yolov10x-full-1280` | 25 | 13 | 43.51 | [Epoch metrics](04-yolov10x-full-1280-epochs.csv) |
| `05-yolo26x-full-1024` | 30 | 27 | 40.62 | [Epoch metrics](05-yolo26x-full-1024-epochs.csv) |

![Validation mAP during the first fine-tuning run](validation-progress.png)

## Held-out results

The [held-out metrics](held-out-metrics.json) measure agreement with the existing annotations on the issue-separated test set.

[Paired comparison and intervals by issue](experiment-comparison.csv).

YOLO26x scored 3.04 points above YOLO26m on the same test issues. The paired 95% interval was 0.85 to 4.71 points. [Direct comparison](yolo26x-versus-yolo26m.json)

The separate [YOLO26 compatibility check](yolo26-compatibility-check.json) confirms that both released checkpoints ran locally and could be configured with five output classes.

## Wall time

[Recorded queue timings](overnight-timings.csv) include 3 h 50 m 29 s of training across five runs and 3 h 53 m 50 s from queue launch to the final summary. Training times include per-epoch validation and checkpoint writes. Each separate held-out evaluation ran after training. The original checkpoint had an evaluation only.
