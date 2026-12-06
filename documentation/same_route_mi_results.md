# Same-route MI test (RM-1): pre-specified results

Plan: `paper2/same_route_mi_plan.md` (fixed 2026-11-08, before download). Scripts: `build_same_route_mi_cohort.py`, `negative_control_views.py`, `same_route_mi_score.py`, `same_route_mi_analysis.py`. 95% CIs: patient-level cluster bootstrap, 2,000 resamples, every group resampled.

| Group | Clips | Patients | Median raw score, retrained (seeds 42/123/2026) | Median, original |
|---|---|---|---|---|
| MI_orig | 344 | 110 | 0.72 / 0.69 / 0.65 | 0.93 / 0.77 / 0.81 |
| MI_same | 654 | 150 | 0.20 / 0.21 / 0.25 | 0.76 / 0.66 / 0.81 |
| cardiac | 585 | 150 | 0.29 / 0.32 / 0.32 | 0.58 / 0.48 / 0.62 |
| healthy | 56 | 30 | 0.45 / 0.44 / 0.43 | 0.15 / 0.20 / 0.27 |

Cohort: 200 drawn (150 main + 50 spares, seed 42) from 253 MI-coded patients outside every cohort; A4C clip (EchoPrime first frame, ≥ 3 frames) in 127/150 main and 40/50 spares; analysis set = first 150 with an A4C clip (127 main + 23 spares). 1 of 14,195 files failed SHA-256 after two downloads (one patient in the set; first frame read as parasternal short axis, so it would not have been an A4C clip). Original test clips reproduced the earlier predictions (max |diff| 7.7e-05, `negative_control/same_route_mi_score.log`).

## 1. Primary: MI vs cardiac non-MI by MI route (AUROC)

| Comparison | Model | Seed 42 | Seed 123 | Seed 2026 | Seed mean |
|---|---|---|---|---|---|
| Original-route MI vs cardiac | retrained | 0.822 [0.770, 0.865] | 0.816 [0.763, 0.858] | 0.805 [0.753, 0.847] | 0.815 [0.763, 0.857] |
| Original-route MI vs cardiac | original | 0.718 [0.653, 0.776] | 0.673 [0.602, 0.740] | 0.645 [0.571, 0.716] | 0.679 [0.610, 0.741] |
| Same-route MI vs cardiac | retrained | 0.448 [0.398, 0.499] | 0.445 [0.396, 0.497] | 0.449 [0.400, 0.499] | 0.447 [0.400, 0.496] |
| Same-route MI vs cardiac | original | 0.576 [0.518, 0.633] | 0.585 [0.528, 0.641] | 0.624 [0.564, 0.679] | 0.595 [0.538, 0.649] |

Seed-mean difference (original-route − same-route), all three groups resampled:

| Model | Difference | Rule |
|---|---|---|
| retrained | 0.367 [0.315, 0.416] | CI excludes 0 or ≥ 0.05: report same-route AUROC as the estimate |
| original | 0.084 [0.012, 0.151] | (secondary) |

## 2. Original-route vs same-route MI (AUROC; 0.5 = no route cue among MI)

| Comparison | Model | Seed 42 | Seed 123 | Seed 2026 | Seed mean |
|---|---|---|---|---|---|
| Original-route vs same-route MI | retrained | 0.865 [0.822, 0.902] | 0.853 [0.810, 0.890] | 0.846 [0.801, 0.884] | 0.855 [0.813, 0.891] |
| Original-route vs same-route MI | original | 0.650 [0.580, 0.718] | 0.603 [0.527, 0.679] | 0.532 [0.455, 0.614] | 0.595 [0.523, 0.668] |

## 3. MI vs healthy by route (AUROC)

| Comparison | Model | Seed 42 | Seed 123 | Seed 2026 | Seed mean |
|---|---|---|---|---|---|
| Original-route MI vs healthy | retrained | 0.797 [0.719, 0.869] | 0.801 [0.723, 0.878] | 0.806 [0.729, 0.873] | 0.801 [0.726, 0.870] |
| Original-route MI vs healthy | original | 0.873 [0.807, 0.929] | 0.862 [0.789, 0.923] | 0.844 [0.769, 0.912] | 0.860 [0.791, 0.920] |
| Same-route MI vs healthy | retrained | 0.284 [0.222, 0.360] | 0.299 [0.236, 0.370] | 0.327 [0.259, 0.404] | 0.304 [0.242, 0.376] |
| Same-route MI vs healthy | original | 0.752 [0.678, 0.824] | 0.804 [0.734, 0.868] | 0.843 [0.785, 0.898] | 0.800 [0.736, 0.860] |

## 4. Same-route MI by type vs cardiac non-MI (AUROC)

Acute code (I21, I22, 410): 109 of 150 patients, 474 clips; I23 / I25.2 only: 41 patients, 180 clips.

| Comparison | Model | Seed 42 | Seed 123 | Seed 2026 | Seed mean |
|---|---|---|---|---|---|
| Same-route acute MI vs cardiac | retrained | 0.450 [0.396, 0.504] | 0.446 [0.393, 0.499] | 0.442 [0.390, 0.495] | 0.446 [0.394, 0.498] |
| Same-route acute MI vs cardiac | original | 0.576 [0.515, 0.637] | 0.588 [0.528, 0.648] | 0.620 [0.559, 0.681] | 0.595 [0.535, 0.653] |
| Same-route I23/I25.2-only vs cardiac | retrained | 0.441 [0.367, 0.519] | 0.444 [0.369, 0.519] | 0.466 [0.394, 0.539] | 0.450 [0.377, 0.524] |
| Same-route I23/I25.2-only vs cardiac | original | 0.579 [0.496, 0.651] | 0.575 [0.494, 0.649] | 0.632 [0.552, 0.703] | 0.595 [0.518, 0.665] |

## Interpretation (rule fixed before download)

Retrained model, seed-mean difference original-route − same-route = 0.367 [0.315, 0.416]. The CI excludes 0 or the point estimate is at least 0.05: part of the original-route AUROC comes from the assembly route; the same-route AUROC is reported as the estimate of MI-vs-cardiac discrimination, next to the original-route value, in the Abstract, §3.3, §4.1 and the Conclusions.
