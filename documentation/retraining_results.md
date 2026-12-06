# Retraining with cardiac non-MI controls: pre-specified results

Plan: `paper2/retraining_plan.md`. Scores: `retrain/main/predictions_test_rt_main_seed*.csv` (new), `negative_control/eval/predictions_test_nc_seeded*.csv` (old, same clips), `retrain/ablation/predictions_test_rt_ablation_seed42.csv`. 95% CIs: patient-level cluster bootstrap, 2000 resamples; paired differences resample the same patients for both models.

| Test group | Clips | Patients |
|---|---|---|
| MI | 344 | 110 |
| healthy | 56 | 30 |
| cardiac | 585 | 150 |

Deviations: seed 123 is the rerun after run 1 collapsed (failed-run rule); the ablation used 1 seed (42), not 3 (decided 2026-11-04); runs were paused and resumed from checkpoints (the early-stop counter restarts on resume).

## 1-2. Test AUROC, old vs new model (paired by seed)

### MI vs cardiac non-MI

| Seed | Old | New | New − old |
|---|---|---|---|
| 42 | 0.718 [0.653, 0.776] | 0.822 [0.770, 0.865] | 0.104 [0.055, 0.156] |
| 123 | 0.673 [0.602, 0.739] | 0.816 [0.763, 0.858] | 0.144 [0.089, 0.196] |
| 2026 | 0.645 [0.571, 0.716] | 0.805 [0.753, 0.847] | 0.160 [0.100, 0.220] |
| mean ± SD | 0.679 ± 0.037 | 0.815 ± 0.008 | 0.136 [0.085, 0.187] |

### MI vs healthy

| Seed | Old | New | New − old |
|---|---|---|---|
| 42 | 0.873 [0.807, 0.929] | 0.797 [0.719, 0.869] | -0.076 [-0.143, -0.005] |
| 123 | 0.862 [0.789, 0.923] | 0.801 [0.723, 0.878] | -0.061 [-0.133, 0.022] |
| 2026 | 0.844 [0.769, 0.912] | 0.806 [0.729, 0.873] | -0.039 [-0.107, 0.037] |
| mean ± SD | 0.860 ± 0.014 | 0.801 ± 0.004 | -0.059 [-0.120, 0.012] |

### MI vs all non-MI

| Seed | Old | New | New − old |
|---|---|---|---|
| 42 | 0.732 [0.668, 0.789] | 0.820 [0.772, 0.864] | 0.088 [0.039, 0.140] |
| 123 | 0.689 [0.616, 0.754] | 0.815 [0.768, 0.856] | 0.126 [0.074, 0.180] |
| 2026 | 0.663 [0.585, 0.732] | 0.805 [0.758, 0.847] | 0.143 [0.086, 0.202] |
| mean ± SD | 0.694 ± 0.035 | 0.813 ± 0.007 | 0.119 [0.072, 0.171] |

**Interpretation rule (pre-specified):** seed-mean MI-vs-cardiac difference 0.136 [0.085, 0.187]; the CI excludes 0, so the new model is better at the clinical question.

## 3. Sensitivity and specificity (new model)

Sensitivity = MI clips at or above the threshold; specificity = non-MI clips below it. Cardiac subgroups overlap (a patient can be in several); 'none of the four' is post hoc.

### Seed 42

| | Patients | at 0.5 | at 0.4858 (val Youden) |
|---|---|---|---|
| sensitivity (MI) | 110 | 0.797 [0.723, 0.859] | 0.817 [0.744, 0.877] |
| specificity: healthy | 30 | 0.589 [0.453, 0.736] | 0.571 [0.429, 0.727] |
| specificity: cardiac non-MI | 150 | 0.685 [0.631, 0.741] | 0.677 [0.622, 0.733] |
|   cardiac: heart_failure | 45 | 0.605 [0.497, 0.705] | 0.599 [0.491, 0.699] |
|   cardiac: af_flutter | 42 | 0.605 [0.491, 0.711] | 0.599 [0.487, 0.704] |
|   cardiac: valve | 33 | 0.667 [0.556, 0.764] | 0.659 [0.547, 0.758] |
|   cardiac: cardiomyopathy | 16 | 0.500 [0.328, 0.658] | 0.500 [0.328, 0.658] |
|   cardiac: none of the four | 73 | 0.751 [0.677, 0.816] | 0.744 [0.670, 0.809] |

### Seed 123

| | Patients | at 0.5 | at 0.4765 (val Youden) |
|---|---|---|---|
| sensitivity (MI) | 110 | 0.791 [0.697, 0.865] | 0.820 [0.735, 0.890] |
| specificity: healthy | 30 | 0.661 [0.517, 0.814] | 0.589 [0.433, 0.764] |
| specificity: cardiac non-MI | 150 | 0.679 [0.620, 0.730] | 0.658 [0.602, 0.710] |
|   cardiac: heart_failure | 45 | 0.587 [0.480, 0.690] | 0.558 [0.458, 0.655] |
|   cardiac: af_flutter | 42 | 0.593 [0.481, 0.697] | 0.586 [0.477, 0.687] |
|   cardiac: valve | 33 | 0.623 [0.532, 0.713] | 0.601 [0.514, 0.688] |
|   cardiac: cardiomyopathy | 16 | 0.483 [0.323, 0.623] | 0.467 [0.309, 0.603] |
|   cardiac: none of the four | 73 | 0.737 [0.666, 0.804] | 0.716 [0.643, 0.785] |

### Seed 2026

| | Patients | at 0.5 | at 0.4651 (val Youden) |
|---|---|---|---|
| sensitivity (MI) | 110 | 0.747 [0.658, 0.820] | 0.785 [0.713, 0.845] |
| specificity: healthy | 30 | 0.750 [0.596, 0.893] | 0.661 [0.490, 0.812] |
| specificity: cardiac non-MI | 150 | 0.730 [0.673, 0.780] | 0.696 [0.640, 0.745] |
|   cardiac: heart_failure | 45 | 0.622 [0.521, 0.714] | 0.599 [0.503, 0.693] |
|   cardiac: af_flutter | 42 | 0.605 [0.493, 0.713] | 0.593 [0.484, 0.702] |
|   cardiac: valve | 33 | 0.674 [0.595, 0.752] | 0.630 [0.544, 0.713] |
|   cardiac: cardiomyopathy | 16 | 0.500 [0.347, 0.635] | 0.467 [0.310, 0.606] |
|   cardiac: none of the four | 73 | 0.825 [0.756, 0.889] | 0.779 [0.710, 0.844] |

## 4. Ablation (MI vs healthy, EchoPrime-A4C; seed 42) vs main seed 42

| Comparison | Ablation | Main | Main − ablation |
|---|---|---|---|
| MI vs cardiac non-MI | 0.636 [0.567, 0.703] | 0.822 [0.770, 0.865] | 0.187 [0.124, 0.246] |
| MI vs healthy | 0.823 [0.743, 0.893] | 0.797 [0.719, 0.869] | -0.025 [-0.106, 0.058] |
| MI vs all non-MI | 0.652 [0.580, 0.717] | 0.820 [0.772, 0.864] | 0.168 [0.109, 0.228] |

## 5. Platt scaling refit on the new validation predictions

Fit on `retrain/main/predictions_val_rt_main_seed*.csv` (all val clips, MI = 1), applied to all test clips.

| Seed | Intercept | Coef | Test Brier raw | Test Brier calibrated |
|---|---|---|---|---|
| 42 | -2.9489 | 5.1511 | 0.1778 | 0.1676 |
| 123 | -2.9005 | 5.2496 | 0.1775 | 0.1707 |
| 2026 | -3.0007 | 5.5428 | 0.1778 | 0.1722 |
