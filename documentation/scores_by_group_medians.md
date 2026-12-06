# Median raw test score by group

Clips on `retrain/test_list.txt`; subgroups overlap.

| Model | Seed | healthy | cardiac | heart_failure | af_flutter | valve | cardiomyopathy | none of the four | MI |
|---|---|---|---|---|---|---|---|---|---|
| original | 42 | 0.154 | 0.577 | 0.738 | 0.799 | 0.726 | 0.738 | 0.374 | 0.925 |
| original | 123 | 0.198 | 0.481 | 0.708 | 0.663 | 0.656 | 0.654 | 0.376 | 0.774 |
| original | 2026 | 0.273 | 0.620 | 0.825 | 0.801 | 0.794 | 0.807 | 0.520 | 0.814 |
| retrained | 42 | 0.452 | 0.288 | 0.341 | 0.331 | 0.347 | 0.493 | 0.247 | 0.721 |
| retrained | 123 | 0.436 | 0.320 | 0.426 | 0.394 | 0.342 | 0.505 | 0.284 | 0.685 |
| retrained | 2026 | 0.431 | 0.321 | 0.374 | 0.373 | 0.363 | 0.498 | 0.264 | 0.649 |
