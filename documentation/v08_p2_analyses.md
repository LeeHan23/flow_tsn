# v0.8 P2 analyses: global-motion baseline and EchoPrime linear probe (post hoc)

Script: `paper2_v08_p2_analyses.py` (embeddings: `echoprime_embed.py`). Each representation is fitted on the design's own training split with logistic regression (standardised features, balanced class weights; C chosen on the validation split) and scored once on the test groups. TSN column: seed mean [95% CI] from the cited results file. 95% CIs: patient-level cluster bootstrap, 2,000 resamples, every group resampled.

Clips with no readable flow frames (features set to 0): 0 of 9261.

| Test contrast | Trained on (design) | Flow TSN | Flow magnitude + LR | EchoPrime linear probe |
|---|---|---|---|---|
| Curated MI vs no cardiac codes (internal test, A4C) | original | 0.860 [0.791, 0.920] | 0.640 [0.537, 0.744] | 0.966 [0.934, 0.986] |
| Same-route MI vs same-route no cardiac codes | original | 0.736 [0.670, 0.799] | 0.487 [0.399, 0.574] | 0.866 [0.807, 0.915] |
| Curated MI vs cardiac non-MI | original | 0.679 [0.610, 0.741] | 0.609 [0.544, 0.666] | 0.718 [0.640, 0.787] |
| Same-route MI vs cardiac non-MI | original | 0.595 [0.538, 0.649] | 0.518 [0.461, 0.574] | 0.672 [0.606, 0.735] |
| Route among no cardiac codes (curated vs same-route) | original | 0.443 [0.329, 0.556] | 0.447 [0.331, 0.561] | 0.264 [0.165, 0.374] |
| Curated MI vs cardiac non-MI | retrained | 0.815 [0.763, 0.857] | 0.618 [0.556, 0.672] | 0.846 [0.803, 0.883] |
| Same-route MI vs cardiac non-MI | retrained | 0.447 [0.400, 0.496] | 0.509 [0.454, 0.565] | 0.474 [0.426, 0.525] |
| Route among MI (curated vs same-route) | retrained | 0.855 [0.813, 0.891] | 0.605 [0.544, 0.666] | 0.857 [0.817, 0.892] |
| One-route MI vs non-MI, clip | one-route | 0.671 [0.612, 0.730] | 0.648 [0.570, 0.718] | 0.788 [0.705, 0.860] |
| One-route MI vs non-MI, patient | one-route | 0.724 [0.632, 0.812] | 0.670 [0.574, 0.765] | 0.783 [0.694, 0.860] |

## Tuning (validation AUROC, clip level)

| Representation | Design | C | Validation AUROC |
|---|---|---|---|
| flow magnitude | original | 0.1 | 0.695 |
| flow magnitude | retrained | 1 | 0.659 |
| flow magnitude | one-route | 1 | 0.587 |
| EchoPrime | original | 0.0001 | 0.940 |
| EchoPrime | retrained | 10 | 0.857 |
| EchoPrime | one-route | 0.0001 | 0.705 |

## One-route test: difference from the flow TSN (paired, same patients resampled)

| Representation | Level | Representation − TSN seed mean |
|---|---|---|
| flow magnitude | clip | -0.022 [-0.094, 0.051] |
| flow magnitude | patient | -0.054 [-0.154, 0.048] |
| EchoPrime | clip | 0.118 [0.048, 0.187] |
| EchoPrime | patient | 0.060 [-0.018, 0.136] |
