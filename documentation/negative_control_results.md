# Negative control: MI vs cardiac non-MI (pre-specified analyses)

Plan: `paper2/negative_control_plan.md`. Scores: `negative_control/eval/predictions_test_nc_seeded*.csv` (produced by `negative_control_score.py`). All arms restricted to clips EchoPrime calls A4C. 95% CIs: patient-level cluster bootstrap, 2000 resamples.

Cardiac non-MI sample: the first 150 drawn patients with an A4C clip (136 main set + 14 spares replacing main-set patients without one). ED diagnoses checked: 0 drawn patients excluded for an MI coded in the ED.

| Group | Clips | Patients |
|---|---|---|
| MI | 344 | 110 |
| healthy | 56 | 30 |
| cardiac | 585 | 150 |

## 1. Specificity (fraction of non-MI clips scored below the threshold)

| Seed | Threshold | Healthy (reference) | Cardiac non-MI |
|---|---|---|---|
| 42 | 0.5 | 0.714 [0.559, 0.848] | 0.462 [0.406, 0.518] |
| 42 | 0.4137 (val Youden) | 0.696 [0.537, 0.837] | 0.436 [0.381, 0.494] |
| 123 | 0.5 | 0.857 [0.750, 0.943] | 0.508 [0.447, 0.568] |
| 123 | 0.3081 (val Youden) | 0.643 [0.460, 0.807] | 0.349 [0.293, 0.409] |
| 2026 | 0.5 | 0.768 [0.633, 0.892] | 0.395 [0.336, 0.456] |
| 2026 | 0.4105 (val Youden) | 0.679 [0.538, 0.815] | 0.340 [0.283, 0.400] |

## 2. AUROC

| Seed | MI vs healthy | MI vs cardiac non-MI |
|---|---|---|
| 42 | 0.873 [0.810, 0.928] | 0.718 [0.654, 0.778] |
| 123 | 0.862 [0.790, 0.924] | 0.673 [0.602, 0.740] |
| 2026 | 0.844 [0.763, 0.914] | 0.645 [0.572, 0.715] |
| mean ± SD | 0.860 ± 0.014 | 0.679 ± 0.037 |

## 3. Score distributions (seed 42, raw score)

| Group | Clips | Patients | Median [IQR] | Spec. at 0.4137 | Spec. at 0.5 |
|---|---|---|---|---|---|
| MI | 344 | 110 | 0.925 [0.626, 0.980] | 0.177 | 0.201 |
| healthy | 56 | 30 | 0.154 [0.076, 0.558] | 0.696 | 0.714 |
| cardiac | 585 | 150 | 0.577 [0.132, 0.897] | 0.436 | 0.462 |
| cardiac: heart_failure | 172 | 45 | 0.738 [0.349, 0.952] | 0.308 | 0.343 |
| cardiac: af_flutter | 162 | 42 | 0.799 [0.387, 0.944] | 0.272 | 0.327 |
| cardiac: valve | 138 | 33 | 0.726 [0.223, 0.931] | 0.406 | 0.428 |
| cardiac: cardiomyopathy | 60 | 16 | 0.738 [0.511, 0.953] | 0.233 | 0.250 |
| cardiac: none of the four (post hoc) | 285 | 73 | 0.374 [0.076, 0.853] | 0.523 | 0.537 |

Specificity for the MI row is the fraction of MI clips below the threshold (1 − sensitivity).
