# Metadata comparison: original-route vs same-route MI, cardiac non-MI, healthy

Script: `metadata_comparison.py` (DICOM headers + MIMIC-IV hosp admissions/diagnoses/patients). Post hoc, descriptive. All clips of each group (not only test). Per-clip table: `documentation/metadata_comparison.csv`.

| Group | Clips | Patients |
|---|---|---|
| MI_orig | 2461 | 779 |
| MI_same | 654 | 150 |
| cardiac | 714 | 184 |
| healthy | 448 | 205 |

## Numeric fields: median [IQR]; AUROC original-route vs same-route MI (clip level)

| Field | MI_orig | MI_same | cardiac | healthy | AUROC orig vs same MI |
|---|---|---|---|---|---|
| frames | 79 [67, 92] (n=2461) | 76 [65, 89] (n=654) | 79 [64.2, 89] (n=714) | 81 [72, 93] (n=448) | 0.537 |
| duration_s | 2.65 [2.21, 3.04] (n=2461) | 2.5 [2.13, 2.92] (n=654) | 2.63 [2.17, 2.95] (n=714) | 2.71 [2.42, 3.07] (n=448) | 0.549 |
| heart_rate | 70 [62, 82] (n=2455) | 73 [64, 84] (n=654) | 70 [63, 83] (n=714) | 68 [61, 75.2] (n=448) | 0.457 |
| fps | 29.8 [29.7, 29.9] (n=2461) | 29.8 [29.7, 29.9] (n=654) | 29.8 [29.7, 29.9] (n=714) | 29.8 [29.7, 29.9] (n=448) | 0.526 |
| depth_cm_per_px | 0.0307 [0.0289, 0.034] (n=2433) | 0.0306 [0.0255, 0.034] (n=641) | 0.0289 [0.0238, 0.0324] (n=698) | 0.0289 [0.0256, 0.0307] (n=442) | 0.576 |
| compression_ratio | 90 [90, 90] (n=2461) | 90 [90, 90] (n=654) | 90 [90, 90] (n=714) | 90 [90, 90] (n=448) | 0.502 |
| instance_number | 39 [31, 49] (n=2461) | 43 [32, 58] (n=654) | 41 [32, 52] (n=714) | 38 [30, 46.2] (n=448) | 0.432 |
| clips_in_set_per_patient | 4 [3, 7] (n=2461) | 5 [4, 7] (n=654) | 4 [3, 6] (n=714) | 3 [2, 4] (n=448) | 0.403 |
| patient_height_m | 1.68 [1.6, 1.75] (n=2418) | 1.7 [1.6, 1.75] (n=643) | 1.68 [1.6, 1.75] (n=711) | 1.68 [1.6, 1.73] (n=443) | 0.479 |
| patient_weight_kg | 78 [64.9, 91.6] (n=2418) | 86.2 [69.9, 98] (n=648) | 80.7 [64.9, 95.7] (n=711) | 73.5 [63.5, 86.2] (n=443) | 0.404 |
| age_at_echo | 73 [64, 83] (n=2453) | 75 [67, 84] (n=654) | 71 [63, 80] (n=714) | 62 [56, 69] (n=443) | 0.454 |
| real_year | 2018 [2018, 2019] (n=2453) | 2018 [2017, 2019] (n=654) | 2018 [2018, 2019] (n=714) | 2018 [2017, 2019] (n=443) | 0.567 |
| days_echo_minus_first_mi_admit | 11.6 [-4.33, 660] (n=2421) | 1.78 [0.474, 688] (n=650) | – | – | 0.504 |
| score_rt | 0.677 [0.534, 0.767] (n=344) | 0.222 [0.082, 0.468] (n=654) | 0.317 [0.105, 0.539] (n=585) | 0.438 [0.318, 0.536] (n=56) | 0.864 |

## Categorical fields: share of clips (top values)

### scanner

| Value | MI_orig | MI_same | cardiac | healthy |
|---|---|---|---|---|
| Vivid E95 | 0.56 | 0.47 | 0.66 | 0.86 |
| Vivid S70 | 0.41 | 0.53 | 0.31 | 0.10 |
| Vivid E90 | 0.02 | 0.01 | 0.02 | 0.05 |
| (distinct values) | 3 | 3 | 3 | 3 |

### software

| Value | MI_orig | MI_same | cardiac | healthy |
|---|---|---|---|---|
| Vivid E95:201.87.0 | 0.42 | 0.37 | 0.46 | 0.63 |
| Vivid S70:201.55.0 | 0.21 | 0.32 | 0.20 | 0.09 |
| Vivid E95:201.61.0 | 0.12 | 0.08 | 0.18 | 0.16 |
| Vivid S70:202.34.1 | 0.09 | 0.04 | 0.07 | 0.00 |
| Vivid S70:201.91.0 | 0.07 | 0.12 | 0.03 | 0.01 |
| Vivid S70:202.61.0 | 0.04 | 0.03 | 0.01 | 0.00 |
| (distinct values) | 11 | 10 | 9 | 6 |

### station

| Value | MI_orig | MI_same | cardiac | healthy |
|---|---|---|---|---|
| wqlbe7drpckk9xd | 0.00 | 0.02 | 0.00 | 0.00 |
| 9vhtd3vfk6mweht | 0.00 | 0.02 | 0.00 | 0.00 |
| z8h3tpt1wzxdw | 0.00 | 0.02 | 0.00 | 0.00 |
| 9hqg35mvifjfm | 0.00 | 0.02 | 0.00 | 0.00 |
| xo6c8mo3jjca6tp | 0.00 | 0.02 | 0.00 | 0.00 |
| zq2vr4lc40x8v | 0.00 | 0.00 | 0.02 | 0.00 |
| (distinct values) | 1156 | 150 | 184 | 227 |

### institution

| Value | MI_orig | MI_same | cardiac | healthy |
|---|---|---|---|---|
| x4wsc10zfaza | 0.00 | 0.02 | 0.00 | 0.00 |
| rxvsq3r3qczf | 0.00 | 0.02 | 0.00 | 0.00 |
| j4203lu81cr | 0.00 | 0.02 | 0.00 | 0.00 |
| za7u6ma3o4ex | 0.00 | 0.02 | 0.00 | 0.00 |
| 2hhvnsacvved | 0.00 | 0.02 | 0.00 | 0.00 |
| bbvw75hahqe | 0.00 | 0.00 | 0.02 | 0.00 |
| (distinct values) | 1157 | 150 | 184 | 227 |

### echo_setting

| Value | MI_orig | MI_same | cardiac | healthy |
|---|---|---|---|---|
| inpatient | 0.64 | 0.73 | 0.43 | 0.06 |
| outpatient/ED | 0.36 | 0.27 | 0.57 | 0.47 |
| no admission | 0.00 | 0.00 | 0.00 | 0.47 |
| (distinct values) | 2 | 2 | 2 | 3 |

### mi_timing

| Value | MI_orig | MI_same | cardiac | healthy |
|---|---|---|---|---|
| during MI admission | 0.42 | 0.56 | 0.00 | 0.00 |
| no MI admission | 0.01 | 0.01 | 1.00 | 1.00 |
| after first MI admission | 0.30 | 0.26 | 0.00 | 0.00 |
| before first MI admission | 0.26 | 0.17 | 0.00 | 0.00 |
| (distinct values) | 4 | 4 | 1 | 1 |

### sex

| Value | MI_orig | MI_same | cardiac | healthy |
|---|---|---|---|---|
| M | 0.53 | 0.64 | 0.48 | 0.39 |
| F | 0.45 | 0.35 | 0.50 | 0.55 |
| N | 0.02 | 0.02 | 0.02 | 0.05 |
| O | 0.00 | 0.00 | 0.00 | 0.00 |
| (distinct values) | 4 | 3 | 4 | 4 |

