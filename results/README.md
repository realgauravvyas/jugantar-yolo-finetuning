# Results snapshot

Saved on 28 November 2026, 01:41 India Standard Time.

Training scores below use the 92 validation pages. The best epoch in this table is the one with the highest validation mAP50–95 recorded so far.

| Run | Completed epochs | Best observed epoch | Best validation mAP50–95 | Log |
|---|---:|---:|---:|---|
| `01-yolov10x-full-1024` | 18 | 14 | 43.36 | [Epoch metrics](01-yolov10x-full-1024-epochs.csv) |

![Validation mAP during the first fine-tuning run](validation-progress.png)

## Held-out results

Held-out evaluation is pending. The validation scores above cannot be used to claim an improvement over the original checkpoint.

The separate [YOLO26 compatibility check](yolo26-compatibility-check.json) confirms that both released checkpoints ran locally and could be configured with five output classes.
