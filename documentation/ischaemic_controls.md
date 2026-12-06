# Ischaemic codes among the cardiac non-MI controls (post hoc)

Patients used (with an EchoPrime A4C clip); hospital + ED ICD codes. MI codes (I21-I23, I252, 410, 412) were already excluded at eligibility.

| Code group | Train | Val | Test |
|---|---|---|---|
| patients | 377 | 90 | 150 |
| angina (I20, 413) | 9 (2%) | 2 (2%) | 2 (1%) |
| other acute IHD (I24, 411) | 10 (3%) | 1 (1%) | 7 (5%) |
| chronic IHD excl. old MI (I25 not I252, 414) | 100 (27%) | 30 (33%) | 40 (27%) |
|   of which coronary atherosclerosis (I251, 4140) | 96 (25%) | 27 (30%) | 39 (26%) |
|   of which ischaemic cardiomyopathy or other (I255, 4148) | 12 (3%) | 3 (3%) | 8 (5%) |
| **any ischaemic code** | 106 (28%) | 30 (33%) | 42 (28%) |

## Test AUROC: MI vs controls with / without an ischaemic code (42 / 108 patients)

| Model | MI vs ischaemic controls | MI vs other controls |
|---|---|---|
| old model, seed 42 | 0.660 [0.575, 0.738] | 0.739 [0.675, 0.801] |
| new model, seed 42 | 0.767 [0.686, 0.834] | 0.842 [0.793, 0.887] |
| new model, seed 2026 | 0.755 [0.676, 0.825] | 0.824 [0.773, 0.870] |
| new model, seed 123 (rerun) | 0.754 [0.674, 0.820] | 0.839 [0.791, 0.883] |
| ablation, seed 42 | 0.545 [0.461, 0.633] | 0.668 [0.596, 0.735] |

Post hoc and descriptive: the subsets were not pre-specified, and codes are not timed relative to the echo.
