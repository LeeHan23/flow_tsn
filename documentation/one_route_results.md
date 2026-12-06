# One-route model: pre-specified results

Plan: `paper2/one_route_plan.md` (fixed 2026-11-13, before download). Scripts: `build_one_route_cohort.py`, `negative_control_views.py`, `extract_one_route.py`, `build_one_route_lists.py`, `one_route/run_campaign.sh`, `one_route/dump_val_preds.sh`, `one_route_analysis.py`. 95% CIs: patient-level cluster bootstrap, 2,000 resamples, every group resampled.

Test set: 272 MI clips (59 patients), 255 non-MI clips (58 patients). No seed collapsed (failed-run rule not triggered). Seed 2026 was paused at epoch 90 and resumed from its checkpoint (user request; the early-stop counter restarts on resume).

## 1. Primary: test AUROC, MI vs non-MI (clip level)

| Comparison | Patients (MI / non-MI) | Seed 42 | Seed 123 | Seed 2026 | Seed mean ± SD [95% CI] |
|---|---|---|---|---|---|
| MI vs non-MI | 59 / 58 | 0.658 [0.597, 0.720] | 0.670 [0.604, 0.732] | 0.684 [0.620, 0.748] | 0.671 ± 0.013 [0.612, 0.730] |

## 2. MI vs each non-MI subgroup (overlapping)

| Comparison | Patients (MI / non-MI) | Seed 42 | Seed 123 | Seed 2026 | Seed mean ± SD [95% CI] |
|---|---|---|---|---|---|
| heart_failure | 59 / 22 | 0.618 [0.527, 0.699] | 0.636 [0.538, 0.718] | 0.653 [0.531, 0.755] | 0.636 ± 0.018 [0.541, 0.718] |
| af_flutter | 59 / 17 | 0.621 [0.547, 0.702] | 0.616 [0.529, 0.692] | 0.636 [0.553, 0.717] | 0.624 ± 0.010 [0.561, 0.692] |
| valve | 59 / 11 | 0.582 [0.456, 0.691] | 0.589 [0.468, 0.697] | 0.641 [0.498, 0.749] | 0.604 ± 0.032 [0.484, 0.705] |
| cardiomyopathy | 59 / 6 | 0.572 [0.298, 0.716] | 0.529 [0.251, 0.698] | 0.688 [0.301, 0.871] | 0.596 ± 0.082 [0.295, 0.758] |
| ischaemic_non_mi | 59 / 24 | 0.612 [0.527, 0.690] | 0.604 [0.510, 0.688] | 0.639 [0.533, 0.739] | 0.618 ± 0.018 [0.532, 0.698] |
| circulatory, none of the above | 59 / 19 | 0.732 [0.623, 0.830] | 0.742 [0.641, 0.833] | 0.747 [0.642, 0.833] | 0.740 ± 0.008 [0.644, 0.828] |
| no circulatory code | 59 / 2 | fewer than 5 patients | | | |

## 3. Curation check (descriptive): MI in / not in the original curated cohort vs all non-MI

| Comparison | Patients (MI / non-MI) | Seed 42 | Seed 123 | Seed 2026 | Seed mean ± SD [95% CI] |
|---|---|---|---|---|---|
| MI in original cohort | 46 / 58 | 0.647 [0.577, 0.715] | 0.666 [0.597, 0.732] | 0.680 [0.612, 0.745] | 0.664 ± 0.017 [0.600, 0.726] |
| MI not in original cohort | 13 / 58 | 0.711 [0.621, 0.787] | 0.690 [0.598, 0.767] | 0.704 [0.597, 0.805] | 0.702 ± 0.011 [0.609, 0.778] |

## 4. Patient-level AUROC (one mean score per patient)

| Comparison | Patients (MI / non-MI) | Seed 42 | Seed 123 | Seed 2026 | Seed mean ± SD [95% CI] |
|---|---|---|---|---|---|
| MI vs non-MI, patient level | 59 / 58 | 0.718 [0.623, 0.809] | 0.727 [0.629, 0.815] | 0.726 [0.630, 0.817] | 0.724 ± 0.005 [0.632, 0.812] |

## 5. Calibration and operating points

Platt scaling fitted on all validation clips (MI = 1), applied to test. Calibration slope and intercept: logistic regression of the test label on logit(calibrated probability) (ideal 1 and 0; the intercept here is fitted jointly with the slope).

| Seed | Platt intercept | Platt coef | Test calibration slope | Test calibration intercept | Brier raw | Brier calibrated |
|---|---|---|---|---|---|---|
| 42 | -0.8546 | 1.9321 | 3.744 | -0.628 | 0.2326 | 0.2402 |
| 123 | -1.0399 | 2.3758 | 3.355 | -0.602 | 0.2308 | 0.2378 |
| 2026 | -0.6705 | 1.5739 | 8.190 | -1.405 | 0.2337 | 0.2431 |

| Seed | Threshold | Sensitivity [95% CI] | Specificity [95% CI] |
|---|---|---|---|
| 42 | 0.5 | 0.849 [0.795, 0.900] | 0.353 [0.281, 0.427] |
| 42 | 0.5442 (val Youden) | 0.721 [0.639, 0.800] | 0.541 [0.462, 0.625] |
| 123 | 0.5 | 0.838 [0.779, 0.896] | 0.416 [0.338, 0.502] |
| 123 | 0.5137 (val Youden) | 0.776 [0.701, 0.843] | 0.482 [0.402, 0.567] |
| 2026 | 0.5 | 0.890 [0.840, 0.938] | 0.337 [0.253, 0.421] |
| 2026 | 0.5298 (val Youden) | 0.824 [0.766, 0.884] | 0.443 [0.359, 0.533] |

## 6. AUROC by scanner model (scanners with at least 10 clips in each class)

| Scanner | MI clips | non-MI clips |
|---|---|---|
| Vivid S70 | 220 | 201 |
| Vivid E95 | 52 | 54 |

| Comparison | Patients (MI / non-MI) | Seed 42 | Seed 123 | Seed 2026 | Seed mean ± SD [95% CI] |
|---|---|---|---|---|---|
| Vivid S70 | 43 / 43 | 0.654 [0.584, 0.718] | 0.673 [0.595, 0.739] | 0.680 [0.603, 0.748] | 0.669 ± 0.013 [0.599, 0.728] |
| Vivid E95 | 16 / 15 | 0.693 [0.542, 0.830] | 0.675 [0.521, 0.815] | 0.710 [0.550, 0.854] | 0.693 ± 0.018 [0.543, 0.825] |

## Interpretation (rule fixed before download)

Primary seed-mean AUROC 0.671 [0.612, 0.730]. The CI excludes 0.5: the model is reported to discriminate acute MI from other hospital inpatients with an echocardiogram in MIMIC-IV-ECHO at this AUROC, which becomes the paper's primary MIMIC estimate of MI vs non-MI discrimination. No claim beyond analysis 2 that it detects infarction specifically.
