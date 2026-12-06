# One-route cohort: pool sizes (build_one_route_cohort.py)

- Echo subjects 4572; with any hospital/ED code 4488.
- MI: acute code on an admission with an echo during it: **400** patients, all taken; 323 were in the original curated MI cohort.
- Non-MI with an echo during any admission: 1559 patients (1511 with a circulatory code); **400** drawn (seed 42).
- Healthy-rule patients (original exclusion list): 253; with any echo during an admission: 17. The healthy class cannot be matched to MI on care setting, so it is not a separate class here.

| Class | Set | Patients | DICOMs |
|---|---|---|---|
| MI | train | 280 | 21738 |
| MI | val | 60 | 4748 |
| MI | test | 60 | 4931 |
| non-MI | train | 280 | 20890 |
| non-MI | val | 60 | 4573 |
| non-MI | test | 60 | 4561 |

To download: 664 studies, 51156 DICOMs (136 studies already complete on disk); test patients first.
