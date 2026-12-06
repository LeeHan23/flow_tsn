# Same-route healthy test: pre-specified results

Plan: `paper2/same_route_healthy_plan.md` (fixed 2026-11-11, before download). Scripts: `build_same_route_healthy_cohort.py`, `negative_control_views.py`, `same_route_healthy_score.py`, `same_route_healthy_analysis.py`. 95% CIs: patient-level cluster bootstrap, 2,000 resamples, every group resampled. Column order in each row: per seed (42 / 123 / 2026), then seed mean.

| Group | Clips | Patients | Median raw score, retrained (seeds 42/123/2026) | Median, original |
|---|---|---|---|---|
| MI_o | 344 | 110 | 0.72 / 0.69 / 0.65 | 0.93 / 0.77 / 0.81 |
| MI_s | 654 | 150 | 0.20 / 0.21 / 0.25 | 0.76 / 0.66 / 0.81 |
| C | 585 | 150 | 0.29 / 0.32 / 0.32 | 0.58 / 0.48 / 0.62 |
| H_o | 56 | 30 | 0.45 / 0.44 / 0.43 | 0.15 / 0.20 / 0.27 |
| H_s | 138 | 39 | 0.14 / 0.15 / 0.20 | 0.21 / 0.33 / 0.35 |

## 1. Primary: MI vs healthy, by route (AUROC)

| Comparison | Model | Seed 42 | Seed 123 | Seed 2026 | Seed mean |
|---|---|---|---|---|---|
| Original-route MI vs original healthy | retrained | 0.797 [0.719, 0.869] | 0.801 [0.723, 0.878] | 0.806 [0.729, 0.873] | 0.801 [0.726, 0.870] |
| Original-route MI vs original healthy | original | 0.873 [0.807, 0.929] | 0.862 [0.789, 0.923] | 0.844 [0.769, 0.912] | 0.860 [0.791, 0.920] |
| Same-route MI vs same-route healthy | retrained | 0.595 [0.526, 0.663] | 0.583 [0.513, 0.651] | 0.588 [0.521, 0.656] | 0.589 [0.521, 0.656] |
| Same-route MI vs same-route healthy | original | 0.712 [0.634, 0.785] | 0.727 [0.665, 0.784] | 0.769 [0.689, 0.839] | 0.736 [0.670, 0.799] |

D = (MI_o vs H_o) − (MI_s vs H_s), seed mean, all four groups resampled:

| Model | D | Rule |
|---|---|---|
| original | 0.124 [0.036, 0.214] | CI excludes 0 or ≥ 0.05: Branch 2 |
| retrained | 0.212 [0.112, 0.310] | (secondary) |

## 2. Original vs same-route healthy (AUROC; 0.5 = no route cue among healthy)

Positive class = original healthy.

| Comparison | Model | Seed 42 | Seed 123 | Seed 2026 | Seed mean |
|---|---|---|---|---|---|
| Original healthy vs same-route healthy | retrained | 0.843 [0.771, 0.904] | 0.816 [0.739, 0.885] | 0.815 [0.738, 0.884] | 0.825 [0.753, 0.889] |
| Original healthy vs same-route healthy | original | 0.481 [0.351, 0.608] | 0.417 [0.304, 0.529] | 0.433 [0.316, 0.551] | 0.443 [0.329, 0.556] |

## 3. Coded heart disease vs healthy (AUROC)

| Comparison | Model | Seed 42 | Seed 123 | Seed 2026 | Seed mean |
|---|---|---|---|---|---|
| Same-route MI + cardiac non-MI vs same-route healthy | retrained | 0.620 [0.560, 0.675] | 0.612 [0.552, 0.665] | 0.616 [0.558, 0.667] | 0.616 [0.558, 0.667] |
| Same-route MI + cardiac non-MI vs same-route healthy | original | 0.679 [0.605, 0.747] | 0.682 [0.624, 0.738] | 0.709 [0.634, 0.779] | 0.690 [0.625, 0.750] |
| Cardiac non-MI vs same-route healthy | retrained | 0.648 [0.587, 0.705] | 0.643 [0.581, 0.702] | 0.646 [0.588, 0.702] | 0.646 [0.587, 0.701] |
| Cardiac non-MI vs same-route healthy | original | 0.641 [0.564, 0.722] | 0.633 [0.570, 0.699] | 0.643 [0.560, 0.722] | 0.639 [0.570, 0.711] |
| Cardiac non-MI vs original healthy | retrained | 0.361 [0.294, 0.438] | 0.378 [0.308, 0.458] | 0.395 [0.322, 0.471] | 0.378 [0.309, 0.454] |
| Cardiac non-MI vs original healthy | original | 0.673 [0.592, 0.754] | 0.710 [0.634, 0.782] | 0.715 [0.645, 0.784] | 0.699 [0.628, 0.770] |

## Interpretation (rule fixed before download)

Same-route healthy patients with an A4C clip: 39 (minimum 20). Original model: D = 0.124 [0.036, 0.214]; A_s (same-route MI vs same-route healthy) = 0.736 [0.670, 0.799]. Branch 2: the CI excludes 0 or the point estimate is at least 0.05, so part of the 0.868 comes from the assembly route. A_s is reported as the estimate of disease-vs-healthy discrimination, next to 0.868; a disease-detection claim only if A_s's CI excludes 0.5 (it does).
