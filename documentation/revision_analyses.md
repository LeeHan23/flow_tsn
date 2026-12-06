# Revision analyses (Stage 4, post hoc, descriptive)

Script: `revision_analyses.py`. Same test clips and scores as `retraining_results.md`; 95% CIs are patient-level cluster bootstraps (2,000 resamples).

## RM-2. Patient-level AUROC (mean raw score per patient)

Patients: MI 110, healthy 30, cardiac non-MI 150.

### MI vs cardiac non-MI

| Seed | Original | Retrained | Retrained − original |
|---|---|---|---|
| 42 | 0.736 [0.672, 0.796] | 0.852 [0.800, 0.898] | 0.116 [0.057, 0.176] |
| 123 | 0.717 [0.652, 0.780] | 0.860 [0.812, 0.903] | 0.143 [0.078, 0.204] |
| 2026 | 0.685 [0.618, 0.750] | 0.841 [0.788, 0.886] | 0.156 [0.093, 0.218] |
| mean ± SD | 0.713 ± 0.026 | 0.851 ± 0.010 | 0.139 [0.081, 0.194] |

### MI vs healthy

| Seed | Original | Retrained | Retrained − original |
|---|---|---|---|
| 42 | 0.869 [0.806, 0.926] | 0.805 [0.726, 0.877] | -0.064 [-0.142, 0.014] |
| 123 | 0.895 [0.835, 0.943] | 0.835 [0.762, 0.901] | -0.060 [-0.132, 0.018] |
| 2026 | 0.876 [0.809, 0.932] | 0.810 [0.733, 0.881] | -0.066 [-0.138, 0.004] |
| mean ± SD | 0.880 ± 0.013 | 0.817 ± 0.016 | -0.063 [-0.128, 0.005] |

### MI vs all non-MI

| Seed | Original | Retrained | Retrained − original |
|---|---|---|---|
| 42 | 0.758 [0.697, 0.813] | 0.844 [0.793, 0.889] | 0.086 [0.029, 0.145] |
| 123 | 0.747 [0.683, 0.803] | 0.856 [0.814, 0.895] | 0.109 [0.052, 0.167] |
| 2026 | 0.717 [0.655, 0.775] | 0.836 [0.787, 0.879] | 0.119 [0.061, 0.177] |
| mean ± SD | 0.741 ± 0.021 | 0.845 ± 0.010 | 0.105 [0.052, 0.160] |

## RM-4. MI type (test MI patients)

Acute code (I21, I22, 410): 83 of 110 patients; I23 / I25.2 only: 27. AUROC against cardiac non-MI (clip level).

| Model | Seed | Acute MI | I23 / I25.2 only |
|---|---|---|---|
| original | 42 | 0.717 [0.641, 0.788] | 0.721 [0.619, 0.807] |
| original | 123 | 0.665 [0.582, 0.741] | 0.699 [0.588, 0.803] |
| original | 2026 | 0.627 [0.541, 0.710] | 0.707 [0.608, 0.801] |
| original | mean | 0.670 | 0.709 |
| retrained | 42 | 0.817 [0.763, 0.865] | 0.839 [0.769, 0.892] |
| retrained | 123 | 0.813 [0.758, 0.862] | 0.826 [0.758, 0.881] |
| retrained | 2026 | 0.802 [0.748, 0.851] | 0.817 [0.747, 0.872] |
| retrained | mean | 0.811 | 0.827 |

Clips: acute 264, I23 / I25.2 only 80.

## RM-8. Retrained model, MI vs all non-MI: AUPRC, PPV, NPV (clip level)

Test MI share 0.349 (no-skill AUPRC).

| Seed | AUPRC | PPV at 0.5 | NPV at 0.5 | Youden | PPV at Youden | NPV at Youden |
|---|---|---|---|---|---|---|
| 42 | 0.686 [0.594, 0.766] | 0.570 [0.505, 0.626] | 0.861 [0.810, 0.903] | 0.4858 | 0.569 [0.504, 0.626] | 0.872 [0.821, 0.913] |
| 123 | 0.664 [0.580, 0.743] | 0.568 [0.503, 0.625] | 0.858 [0.797, 0.907] | 0.4765 | 0.558 [0.496, 0.612] | 0.871 [0.810, 0.920] |
| 2026 | 0.643 [0.556, 0.730] | 0.599 [0.528, 0.661] | 0.844 [0.789, 0.889] | 0.4651 | 0.578 [0.510, 0.635] | 0.857 [0.813, 0.894] |
