# Viva notes

## What problem did you work on?

One newspaper page can hold several unrelated articles, pictures and advertisements. The layout detector finds the parts of the page so an OCR engine can read separate regions. Connecting regions into complete articles is still a separate step.

## What was your part?

I annotated Batch 05 and worked on preparing the group exports for YOLO fine-tuning. I checked the geometry, kept pages from the same issue in one split, trained from the IndicDLP weights, and set up a comparison with newer YOLO variants. The other interns contributed the data and earlier experiments, which are credited in the project README.

## What issues did you find in the data?

Every box used one of the five allowed labels. The full audit also flagged 722 pairs where two boxes with different labels overlapped by at least 0.80 IoU. Five hundred of those were heading–subheading pairs. On one inspected scan, a cigarette advertisement had a heading label. These findings explain why a training set can be structurally valid and still need label review.

## How would you show a genuine improvement?

I would use the same independently annotated test pages for the original and fine-tuned detectors. The result would be the difference in mAP50–95, in percentage points, with a paired confidence interval that resamples issue dates. AP75 gives a stricter check of box placement, and class-level AP shows whether captions and subheadings improved. The current test labels are partly model assisted, so the initial comparison measures agreement with the exports.

## Why try YOLO26x as well as YOLO26m?

A local check ran both models on one Jugantar scan and confirmed both support a five-class detection head. YOLO26x has higher published COCO accuracy and a higher compute cost. A useful answer for an offline tool needs both newspaper accuracy and inference time on the intended hardware. [Ultralytics benchmark](https://docs.ultralytics.com/models/yolo26/)
