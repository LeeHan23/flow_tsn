# Analyses for draft v0.8 (post hoc)

Script: `paper2_v08_analyses.py`. Requested by the round-2 review (`paper2/stage3/review_round2_v06.md`, RM2-2, RM2-4, RM2-8, RM2-10). All analyses were added after every test result below them was known; they are descriptive. CIs: patient-level cluster bootstrap, 2,000 resamples, every group resampled.

## 1. Patient characteristics

One row per patient, from the earliest study among the patient's clips. Inpatient / ICU: the echo datetime lies within a hospital admission (admissions) / an ICU stay (icustays). Scanner from the DICOM header.

| Characteristic | Original MI | Original controls without cardiac codes | Cardiac non-MI, negative-control test | Cardiac non-MI, retraining draw | Same-route MI | Same-route without cardiac codes | One-route MI | One-route non-MI |
|---|---|---|---|---|---|---|---|---|
| Patients | 779 | 205 | 150 | 467 | 150 | 39 | 384 | 372 |
| Clips | 2461 | 448 | 585 | 1809 | 654 | 138 | 1703 | 1522 |
| Clips per patient, median [IQR] | 2 [1–4] | 2 [1–3] | 4 [3–5] | 3 [2–5] | 4 [2–6] | 3 [2–4] | 4 [3–6] | 4 [3–5] |
| Age at echo, years, median [IQR] | 75 [65–83] | 62 [55–69] | 71 [63–79] | 71 [61–79] | 76 [67–84] | 61 [52–73] | 75 [65–84] | 71 [61–80] |
| Female, n (%) | 330 (42%) | 125 (61%) | 82 (55%) | 267 (57%) | 57 (38%) | 29 (74%) | 182 (47%) | 218 (59%) |
| Echo during a hospital admission, n (%) | 491 (63%) | 12 (6%) | 59 (39%) | 205 (44%) | 108 (72%) | 2 (5%) | 384 (100%) | 372 (100%) |
| Echo during an ICU stay, n (%) | 109 (14%) | 1 (0%) | 11 (7%) | 47 (10%) | 35 (23%) | 1 (3%) | 129 (34%) | 92 (25%) |
| Clips from Vivid E95 / S70 / other, % | 56 / 41 / 2 | 86 / 10 / 5 | 66 / 31 / 2 | 68 / 30 / 2 | 47 / 53 / 1 | 91 / 7 / 2 | 32 / 68 / 0 | 39 / 61 / 0 |
| Missing age or sex, n | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |

### One-route cohort by set

| Characteristic | One-route MI, train | One-route non-MI, train | One-route MI, val | One-route non-MI, val | One-route MI, test | One-route non-MI, test |
|---|---|---|---|---|---|---|
| Patients | 268 | 256 | 57 | 58 | 59 | 58 |
| Clips | 1169 | 1045 | 262 | 222 | 272 | 255 |
| Clips per patient, median [IQR] | 4 [3–5] | 4 [3–5] | 4 [3–6] | 4 [3–5] | 4 [3–6] | 4 [3–6] |
| Age at echo, years, median [IQR] | 75 [66–83] | 72 [63–80] | 78 [65–85] | 68 [59–76] | 79 [63–86] | 68 [58–77] |
| Female, n (%) | 127 (47%) | 149 (58%) | 25 (44%) | 32 (55%) | 30 (51%) | 37 (64%) |
| Echo during a hospital admission, n (%) | 268 (100%) | 256 (100%) | 57 (100%) | 58 (100%) | 59 (100%) | 58 (100%) |
| Echo during an ICU stay, n (%) | 91 (34%) | 67 (26%) | 19 (33%) | 16 (28%) | 19 (32%) | 9 (16%) |
| Clips from Vivid E95 / S70 / other, % | 34 / 66 / 0 | 42 / 58 / 0 | 34 / 66 / 0 | 44 / 56 / 0 | 19 / 81 / 0 | 21 / 79 / 0 |
| Missing age or sex, n | 0 | 0 | 0 | 0 | 0 | 0 |

## 2. Acuity check, one-route test set

Days from admission to echo: index admission of the cohort (`hadm_id`). Median over test patients 0.8 days (split point for 'early' / 'late'). ICU: echo during an ICU stay.

| Group | MI | non-MI |
|---|---|---|
| Patients | 59 | 58 |
| Echo during an ICU stay, n (%) | 19 (32%) | 9 (16%) |
| Days from admission to echo, median [IQR] | 0.8 [0.6–1.5] | 0.8 [0.6–2.8] |

**Confounder alone (patient level): AUROC for MI vs non-MI**

| Predictor | Patients (MI / non-MI) | AUROC [95% CI] |
|---|---|---|
| ICU at scan (1/0) | 59 / 58 | 0.583 [0.507, 0.660] |
| Days from admission (fewer = MI) | 59 / 58 | 0.542 [0.435, 0.650] |

**Model within strata (clip level, seed mean ± SD [95% CI])**

| Stratum | Patients (MI / non-MI) | Seed-mean AUROC |
|---|---|---|
| All (primary, for reference) | 59 / 58 | 0.671 ± 0.013 [0.612, 0.730] |
| Echo during an ICU stay | 19 / 9 | 0.632 ± 0.039 [0.477, 0.754] |
| Echo outside the ICU | 40 / 49 | 0.685 ± 0.007 [0.615, 0.748] |
| Echo <= 0.8 days from admission | 29 / 30 | 0.691 ± 0.005 [0.598, 0.769] |
| Echo > 0.8 days from admission | 30 / 28 | 0.654 ± 0.028 [0.565, 0.736] |

## 3. One-route model by sex and age (test set, clip level)

| Stratum | Patients (MI / non-MI) | Seed-mean AUROC |
|---|---|---|
| Female | 30 / 37 | 0.688 ± 0.013 [0.608, 0.764] |
| Male | 29 / 21 | 0.647 ± 0.026 [0.550, 0.725] |
| Age < 65 | 17 / 24 | 0.720 ± 0.032 [0.620, 0.797] |
| Age >= 65 | 42 / 34 | 0.640 ± 0.013 [0.556, 0.719] |

## 4. Troponin check of MI labels

Troponin I (51002, 52642) or T (51003) in MIMIC-IV hosp labevents, from 1 day before admission to discharge. Positive: flagged abnormal or above the upper reference limit. One-route: the index admission. Original and same-route MI: any admission with an acute MI code (I21, I22, 410); patients whose only MI code is I23 or I25.2 have no such admission and count as not measured.

| Group | Patients | Positive | Negative | Not measured |
|---|---|---|---|---|
| Original MI | 779 | 554 (71%) | 15 (2%) | 210 (27%) |
| Same-route MI | 150 | 103 (69%) | 3 (2%) | 44 (29%) |
| One-route MI | 384 | 361 (94%) | 11 (3%) | 12 (3%) |
| One-route non-MI | 372 | 62 (17%) | 211 (57%) | 99 (27%) |

**One-route model, test set, by MI troponin status (clip level)**

| Comparison | Patients (MI / non-MI) | Seed-mean AUROC |
|---|---|---|
| All MI vs all non-MI (primary, for reference) | 59 / 58 | 0.671 ± 0.013 [0.612, 0.730] |
| Troponin-positive MI vs all non-MI | 54 / 58 | 0.667 ± 0.011 [0.606, 0.726] |
| MI without a positive troponin vs all non-MI | 5 / 58 | 0.702 ± 0.056 [0.510, 0.809] |
| Troponin-positive MI vs non-MI without a positive troponin | 54 / 48 | 0.688 ± 0.010 [0.621, 0.745] |

## 5. Original model, internal test set: seed-mean AUROC with patient-level CI

| Comparison | Patients (MI / non-MI) | Seed-mean AUROC |
|---|---|---|
| Clip level (as in Table 4 of the draft) | 118 / 32 | 0.868 ± 0.009 [0.811, 0.920] |
| Patient level (one mean score per patient) | 118 / 32 | 0.892 ± 0.017 [0.841, 0.939] |

## 6. Patient characteristics alone as predictors of the class (patient level)

AUROC of one characteristic, no model. 0.5 = the classes do not differ on it.

| Design | Patients (MI / non-MI) | Age (older = MI) | Male sex | Echo during an admission | Echo during an ICU stay | Share of clips from Vivid S70 |
|---|---|---|---|---|---|---|
| Original internal test: MI vs controls without cardiac codes | 117 / 32 | 0.75 [0.66, 0.83] | 0.61 [0.51, 0.71] | 0.82 [0.76, 0.88] | 0.58 [0.54, 0.63] | 0.68 [0.60, 0.76] |
| Same-route MI vs same-route without cardiac codes | 150 / 39 | 0.77 [0.69, 0.85] | 0.68 [0.60, 0.76] | 0.83 [0.78, 0.88] | 0.60 [0.56, 0.64] | 0.71 [0.64, 0.77] |
| Same-route MI vs cardiac non-MI (negative-control test) | 150 / 150 | 0.61 [0.55, 0.68] | 0.58 [0.53, 0.64] | 0.66 [0.61, 0.72] | 0.58 [0.54, 0.62] | 0.60 [0.55, 0.66] |
| One-route test: MI vs non-MI | 59 / 58 | 0.64 [0.53, 0.74] | 0.56 [0.47, 0.66] | 0.50 [0.50, 0.50] | 0.58 [0.51, 0.66] | 0.49 [0.42, 0.58] |

## 7. Does the model score add to age? One-route, patient level

Patient score = mean over clips of the 3-seed mean score. Logistic regressions fitted on the validation patients, applied unchanged to the test patients.

| Predictor | Test AUROC [95% CI] |
|---|---|
| Age only | 0.635 [0.530, 0.735] |
| Model score only | 0.739 [0.646, 0.829] |
| Age + model score | 0.720 [0.626, 0.811] |

Spearman correlation of patient score with age, test: MI 0.21, non-MI 0.31.
