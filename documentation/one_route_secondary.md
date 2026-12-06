# One-route model: amendment 1, S1 seed ensemble (post hoc, secondary)

Plan: `paper2/one_route_amendment.md`. Scores: `one_route/main/predictions_test_or_seed*.csv`. 95% CIs: patient-level cluster bootstrap, 2,000 resamples, both groups resampled. Post hoc: written after the primary test AUROCs were seen; no rule attached.

| Level | Patients (MI / non-MI) | Seed-mean AUROC (primary method) | Ensemble AUROC |
|---|---|---|---|
| clip | 59 / 58 | 0.671 [0.612, 0.730] | 0.683 [0.622, 0.746] |
| patient | 59 / 58 | 0.724 [0.632, 0.812] | 0.739 [0.646, 0.829] |
