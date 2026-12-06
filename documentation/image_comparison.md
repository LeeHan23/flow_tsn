# Image-level comparison of the scored clips

Script: `image_comparison.py`. Scored clips only (test list + same-route MI). Post hoc, descriptive. Per-clip table: `documentation/image_comparison.csv`.

| Field | MI_orig | MI_same | cardiac | healthy | AUROC orig vs same MI |
|---|---|---|---|---|---|
| p_A4C | 0.983 [0.956, 0.992] (n=344) | 0.914 [0.687, 0.981] (n=654) | 0.972 [0.831, 0.991] (n=585) | 0.985 [0.939, 0.994] (n=56) | 0.726 |
| flow_magnitude | 2.823 [2.642, 3.016] (n=344) | 2.846 [2.594, 3.183] (n=654) | 2.947 [2.713, 3.347] (n=585) | 3.046 [2.851, 3.362] (n=56) | 0.473 |
| brightness | 11.314 [9.359, 13.473] (n=344) | 9.250 [7.073, 12.024] (n=654) | 10.275 [8.171, 13.031] (n=585) | 10.372 [8.452, 12.576] (n=56) | 0.665 |
| score_rt | 0.677 [0.534, 0.767] (n=344) | 0.222 [0.082, 0.468] (n=654) | 0.317 [0.105, 0.539] (n=585) | 0.438 [0.318, 0.536] (n=56) | 0.864 |

## Spearman correlation with the retrained seed-mean score, within group

| Field | MI_orig | MI_same | cardiac | healthy |
|---|---|---|---|---|
| p_A4C | 0.18 (p=0.0006) | 0.08 (p=0.03) | 0.18 (p=2e-05) | 0.18 (p=0.2) |
| flow_magnitude | -0.19 (p=0.0005) | -0.28 (p=3e-13) | -0.23 (p=2e-08) | -0.07 (p=0.6) |
| brightness | 0.10 (p=0.06) | 0.09 (p=0.02) | 0.14 (p=0.0005) | 0.22 (p=0.1) |

## Restricted to clean A4C clips (EchoPrime p(A4C) threshold), retrained seed-mean score

| p(A4C) ≥ | Clips orig / same / cardiac | Median score orig / same / cardiac | AUROC orig vs same MI | AUROC same MI vs cardiac | AUROC orig MI vs cardiac |
|---|---|---|---|---|---|
| 0 | 344 / 654 / 585 | 0.68 / 0.22 / 0.32 | 0.864 | 0.445 | 0.823 |
| 0.95 | 264 / 256 / 332 | 0.69 / 0.25 / 0.40 | 0.838 | 0.427 | 0.796 |
| 0.98 | 186 / 171 / 255 | 0.70 / 0.20 / 0.43 | 0.841 | 0.413 | 0.797 |
