# StudyReady test evaluation

Checkpoint: validation-selected YOLO26n `best.pt` from `MyDrive/StudyReady`.
Evaluation ran once on the held-out test split after model selection, with
Ultralytics 8.4.225, image size 640, CPU device, and default validation settings.

| Split result | Images used | Instances | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| Test overall | 113 | 74 | 0.625 | 0.491 | 0.566 | 0.368 |

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| ballpen | 17 | 26 | 0.580 | 0.423 | 0.462 | 0.291 |
| notebook | 17 | 20 | 0.784 | 0.550 | 0.735 | 0.496 |
| eraser | 27 | 28 | 0.511 | 0.500 | 0.503 | 0.317 |

The public split contains 114 test images. Ultralytics rejected one image whose
label file mixes segmentation polygons and detection boxes; test evaluation
therefore used 113 images. Other mixed annotation rows were also reported and
segmentation rows were discarded for detection. Metrics are detection metrics,
not the app's checklist exact-match rate. The raw result is saved in
`docs/test-metrics.json` and `MyDrive/StudyReady/test_metrics.json`.
