# StudyReady checklist exact-match evaluation

The confidence threshold was selected on the validation split by maximizing the
share of images where all three checklist states are correct, with one required
item per class. Candidate confidence thresholds were evaluated from 0.05 to
0.95 in 0.05 increments. A tie was resolved in favor of the higher threshold.

| Split | Images | Exact matches | Exact-match rate | Threshold |
|---|---:|---:|---:|---:|
| Validation (selection) | 175 | 118 | 67.4% | 0.80 |
| Test (held out) | 113 of 114 | 71 | 62.8% | 0.80 |

The project target is 85%, so the current result does not meet it. One test
image was excluded because its annotation file mixes segmentation polygons
and detection boxes. For this checklist metric, each class is considered
present when its ground-truth count is at least one; segmentation rows are
ignored, matching the detection app. The threshold was chosen using validation
only, and the held-out test result was measured once. Full threshold sweep and
metadata are in [`checklist-metrics.json`](checklist-metrics.json).
