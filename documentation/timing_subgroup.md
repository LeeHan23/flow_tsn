# MI vs cardiac non-MI by echo timing (post hoc, exploratory)

Script: `timing_subgroup.py`. Seed-mean AUROC against the 150 cardiac non-MI test patients (585 clips), patient-level cluster bootstrap 95% CI. Timing from `metadata_comparison.csv`.

| MI subset | Clips | Patients | Original model | Retrained model |
|---|---|---|---|---|
| Same-route MI, echo during an MI admission | 368 | 80 | 0.628 [0.560, 0.691] | 0.470 [0.410, 0.531] |
| Same-route MI, echo 0–30 days after the first MI admission | 269 | 56 | 0.621 [0.545, 0.690] | 0.462 [0.392, 0.532] |
| Same-route MI, other timing | 286 | 70 | 0.552 [0.485, 0.615] | 0.418 [0.360, 0.475] |
| Original-route test MI, echo during an MI admission | 138 | 58 | 0.715 [0.651, 0.773] | 0.855 [0.815, 0.892] |
| Original-route test MI, other timing | 206 | 71 | 0.654 [0.565, 0.743] | 0.787 [0.727, 0.840] |
