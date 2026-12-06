# Code review guide

A map of every script in `mimic/`, grouped by the experiment it belongs to and in the order the experiments were run. Files were **not moved**: about 60 paths are cited in the paper (`paper2/config_and_evidence_map.md`, Supplementary Table S1), scripts import each other by module name, and the campaign shell scripts `cd` into absolute paths. Moving them would break all of that, so this guide does the grouping instead.

Each row gives: what the script does → what it writes → where the result appears in the paper (`paper2/draft_v0.9.md`, "E" sections are in `paper2/supplement_v09.md`).

---

## Suggested review order (about one hour)

1. **The model and training loop** (§1): `models.py` (`TSN_HMCQU` only, line ~636), `dataset.py`, `main_tsn.py` (`train`, `validate`). Every result in the paper comes through these.
2. **Leakage controls** (§3): the validation-only threshold (`main_tsn.py: validate(fixed_threshold=…)`, `recalibrate_threshold.py`) and validation-only Platt fit (`fit_platt_scaling.py`).
3. **Shared statistics** (§2): `negative_control_analysis.py: cluster_boot` — the patient-level cluster bootstrap behind every CI in the paper.
4. **One cohort builder end to end** (§9): `build_one_route_cohort.py` → `build_one_route_lists.py` → `one_route/run_campaign.sh` → `one_route_analysis.py`. This produces the paper's primary estimate (AUROC 0.671).
5. **HMC-QU transfer** (§12): `hmcqu_cv/run_cv.sh` → `compare_transfer_arms.py` (the thesis transfer objective).

---

## 0. Pipeline at a glance

```
DICOM (MIMIC-IV-ECHO)
  └─ extract_mimic_frames.py → preprocess_mimic.py (224×224 letterbox) → extract_flow.py (Farnebäck, ±20 px, 8-bit)
       └─ list files  "<clip_dir> <n_frames> <label>"
            └─ main_tsn.py  (TSN, 5 segments × 5 flow pairs, ResNet-101, BCE, weighted sampler, seeds 42/123/2026)
                 └─ predictions_{val,test}_*.csv  (video_path,label,score)
                      └─ *_analysis.py  (cluster-bootstrap AUROC, Youden on val, Platt on val)
                           └─ documentation/*.md  → paper tables/figures
```

Cohorts after the original one reuse the same pipeline through `negative_control_score.extract()` (DICOM → frames → flow, unchanged settings), so every later design is processed identically.

---

## 1. Core model and training (shared by every design)

| File | Role |
|---|---|
| `main_tsn.py` | Training and evaluation entry point. `train()`, `validate()` (writes predictions CSV and ROC; with `--test-list`, picks the Youden threshold on **val** and applies it unchanged to test). Data root = `mimic_frames/` or `mimic_flow/` next to the script. |
| `opts.py` | All CLI flags (`--seed`, `--early-stop-patience`, `--init-weights`, `--freeze-backbone`, `--test-list`, …). |
| `models.py` | `TSN_HMCQU` (~line 636) is the only class used: ResNet-101, 10-channel flow input, dropout + 1 logit, average consensus. The other classes in the file are inherited from the original TSN code and unused. |
| `dataset.py` | `TSNDataSet`, `VideoRecord` (parses list lines). |
| `transforms.py` | TSN group transforms (multi-scale crop, flip, stack, normalise). |
| `ops/basic_ops.py` | `ConsensusModule` (segment averaging). |
| `two_stream_fusion.py` | RGB+flow fusion model and its own training loop (original design comparator only). |

## 2. Shared analysis helpers (imported by most analysis scripts)

| File | What other scripts import from it |
|---|---|
| `negative_control_analysis.py` | `cluster_boot` (patient-level cluster bootstrap, 2,000 resamples), `auc`, `by_patient`, `val_threshold`, `fmt`, `SEEDS`. |
| `retraining_analysis.py` | `preds`, `new`/`old` (load retrained/original predictions), `grouped`, `youden`. |
| `build_cardiac_nonmi_cohort.py` | ICD code reading (`read_codes`, `load_eligible`), code lists (`MI`, `CARDIAC`, `SUBGROUPS`), `write_cohort`. Used by every later cohort builder. |
| `analyze_predictions.py` | `load`, `bootstrap_auc_ci` (clip-level). |
| `fit_platt_scaling.py` | Platt fit on validation predictions. |
| `negative_control_score.py` | `extract()` — runs new DICOMs through the unchanged frames/flow pipeline; scoring with the three original checkpoints. |

## 3. Original design (Table 1 row "Original"; Results "Original model")

| Step | Script | Output | Paper |
|---|---|---|---|
| Frames | `extract_mimic_frames.py`, `preprocess_mimic.py` | `mimic_frames/` | Methods, pre-processing |
| Flow | `extract_flow.py` | `mimic_flow/` | Methods |
| Split 70/15/15 by patient | `split_dataset.py` (test: `test_split_dataset.py`) | `mimic_{train,val,test}_list.txt` | Table 1 |
| Flow TSN, 3 seeds | `run_seeded_campaign.sh`, `autorun_flow_es.sh` → `main_tsn.py` | `check_point/seeded*`, `predictions_test_seeded*.csv` | 0.868 ± 0.009 |
| RGB TSN, 3 seeds | `RGB/autorun_seeded.sh`, `RGB/run_seeded_campaign_rgb.sh` | `RGB/` | 0.837 (Supp. Fig. S6) |
| Fusion, 3 seeds | `FUSION/autorun_fusion.sh` → `two_stream_fusion.py` | `FUSION/` | 0.849 (Supp. Fig. S6) |
| Flow-magnitude baseline | `flow_baseline.py` | stdout / `REPORT.md` | 0.625 |
| Ablations (pos_weight, augmentation) | `autorun_posweight.sh`, `FLOW_ROBUST/autorun_flow_robust.sh` | `FLOW_ROBUST/` | Supplement E2.4 |
| Bootstrap CI, AUPRC | `analyze_predictions.py` | `documentation/analyze_predictions_seeded42.txt` | E3.6 |
| Leak-free threshold | `recalibrate_threshold.py`, `operating_points.py` | `documentation/operating_points_seeded42.md` | threshold 0.4137 |
| Calibration | `fit_platt_scaling.py`, `calibration_report.py` | `documentation/calibration_*.{png,txt}` | E3.7, Supp. Fig. S10 |
| Grad-CAM | `grad_cam.py` | `documentation/gradcam_*.png` | Supp. Fig. S1 |
| Curves | `plot_training_curves.py` | `documentation/training_curves_*.png` | Supp. Figs |

## 4. Negative control: original model vs cardiac non-MI (plan `paper2/negative_control_plan.md`)

| Step | Script | Output |
|---|---|---|
| Draw 150 cardiac non-MI patients | `build_cardiac_nonmi_cohort.py` | `negative_control/cohort.csv`, download URLs |
| Missing-file check | `negative_control_missing.py` | stdout |
| EchoPrime view filter (A4C, ≥3 frames) | `echoprime_view_check.py`, `negative_control_views.py` | `negative_control/*views.csv` |
| Extract + score with original checkpoints | `negative_control_score.py` | `negative_control/` predictions |
| Pre-specified analyses | `negative_control_analysis.py` | `documentation/negative_control_results.md` → AUROC 0.860 vs 0.679 |

## 5. Retraining with cardiac controls (plan `paper2/retraining_plan.md`)

| Step | Script | Output |
|---|---|---|
| Draw 500 training controls | `build_cardiac_training_cohort.py` | `negative_control/training_cohort.csv` |
| Frames/flow | `extract_cardiac_training.py` | `mimic_flow/a4c_cardiac/` |
| Lists (main + ablation) | `build_retraining_lists.py` | `retrain/*_list.txt` |
| Train 3 seeds (+ failed-run rule) | `retrain/run_campaign.sh` → `retrain/autorun_retrain.sh`; `retrain/dump_val_preds.sh` | `retrain/main/`, `retrain/ablation/` |
| Analyses | `retraining_analysis.py` | `documentation/retraining_results.md` → 0.815 |
| Curves | `plot_retrain_curves.py` | `documentation/training_curves_rt_main*` |
| Post hoc: ischaemic codes, scanner, patient-level, MI type | `tabulate_ischaemic_controls.py`, `scanner_stratified_auroc.py`, `revision_analyses.py` | `documentation/{ischaemic_controls,scanner_stratified,revision_analyses}.md` |

## 6. Same-route MI test (plan `paper2/same_route_mi_plan.md`)

| Step | Script | Output |
|---|---|---|
| Draw 150 MI by the controls' route | `build_same_route_mi_cohort.py` | `negative_control/same_route_mi_cohort.csv` |
| Score | `same_route_mi_score.py` | predictions |
| Analyses | `same_route_mi_analysis.py` | `documentation/same_route_mi_results.md` → 0.447 (Table 4) |

## 7. Checks on the route cue (post hoc, supplement E3.4)

| Script | Question | Output |
|---|---|---|
| `reprocess_check.py` | Does re-extracting clips today change scores? (no) | `documentation/reprocess_check.md` |
| `metadata_comparison.py` | Does any DICOM header / timing field separate the routes? (no) | `documentation/metadata_comparison.md` |
| `image_comparison.py` | View quality, brightness, flow magnitude? (no) | `documentation/image_comparison.md` |
| `timing_subgroup.py` | AUROC by echo timing vs MI admission | `documentation/timing_subgroup.md` |

## 8. Same-route test without cardiac codes (plan `paper2/same_route_healthy_plan.md`)

| Step | Script | Output |
|---|---|---|
| Take all 49 eligible patients | `build_same_route_healthy_cohort.py` | `negative_control/same_route_healthy_cohort.csv` |
| Score | `same_route_healthy_score.py` | predictions |
| Analyses | `same_route_healthy_analysis.py` | `documentation/same_route_healthy_results.md` → 0.736 |

## 9. One-route model — primary estimate (plan `paper2/one_route_plan.md`)

| Step | Script | Output |
|---|---|---|
| Cohort (400 acute MI inpatients, 400 inpatient non-MI) | `build_one_route_cohort.py` | `negative_control/one_route_cohort.csv`, `documentation/one_route_counts.md` |
| Frames/flow | `extract_one_route.py` | `mimic_flow/` |
| Lists | `build_one_route_lists.py` | `one_route/{train,val,test}_list.txt` |
| Train 3 seeds | `one_route/run_campaign.sh` → `one_route/autorun.sh`; `one_route/dump_val_preds.sh` | `one_route/main/` |
| Pre-specified analyses | `one_route_analysis.py` | `documentation/one_route_results.md` → **0.671 (0.612–0.730)** |
| Seed ensemble (amendment S1) | `one_route_secondary.py` | `documentation/one_route_secondary.md` |

## 10. Review round 2 analyses (post hoc; Tables 2–3, comparators)

| Script | Content | Output |
|---|---|---|
| `paper2_v08_analyses.py` | Patient characteristics per arm, characteristic-only AUROCs, ICU/timing/sex/age strata, age + score LR, troponin | `documentation/v08_analyses.md`, `documentation/v08/` |
| `echoprime_embed.py` | EchoPrime 512-d embeddings for 9,261 clips | `v08_probe/` |
| `paper2_v08_p2_analyses.py` | EchoPrime linear probe and flow-magnitude baseline fitted on every design | `documentation/v08_p2_analyses.md` → probe 0.788 |

## 11. Paper figures

| Script | Figures |
|---|---|
| `paper2_figures.py` | Fig. 1 (cohort flow), Fig. 2 (scores by group), Supp. S9, S11 |
| `paper2_experiment_figures.py` | Fig. 3 (one-route), Fig. 4 (all designs), Supp. S6 |
| `paper2/v09_build.py`, `paper2/vancouver.py` | Build draft v0.9 and convert references |

## 12. HMC-QU transfer (thesis Ch 4.5–4.7; not in paper 2; plan `documentation/TRANSFER_EXPERIMENTS_PLAN.md`)

| Step | Script | Output |
|---|---|---|
| HMC-QU frames/flow, masked & cycle inputs | `prep_hmcqu_masked.py` (raw uses `extract_flow.py`) | `mimic_flow/hmcqu_*`, `hmcqu_*_ext_test_list.txt` |
| Frozen MIMIC model on HMC-QU | `main_tsn.py --evaluate` | `predictions_test_hmcqu_*` → 0.650 ± 0.028 |
| 7-fold lists | `make_hmcqu_folds.py`; learning-curve subsets `make_hmcqu_subsets.py` | `hmcqu_cv/lists/` |
| Runs (scratch / MIMIC fine-tune / frozen / Kinetics / fractions) | `hmcqu_cv/run_cv.sh`, `hmcqu_cv/run_transfer_campaign.sh`, `hmcqu_cv/run_learning_curve.sh`, `hmcqu_cv/run_remaining.sh` | `hmcqu_cv/<arm>/predictions_test_fold*.csv` |
| Kinetics weights | `convert_kinetics_flow_r50.py` | `pretrained/kinetics400_flow_r50_tsnhmcqu.pth` |
| Summaries | `summarise_hmcqu_cv.py` (Run 11), `compare_transfer_arms.py` (E1–E4, DeLong + paired bootstrap; test: `test_compare_transfer_arms.py`) | `hmcqu_cv/summary.csv`, `hmcqu_cv/transfer_comparison.csv` |
| E5a, E5c | `recalibration_ceiling.py`, `acquisition_differences.py` | `documentation/acquisition_differences.csv` |

## 13. Deployment (supplementary File S3; not a paper result)

`api.py` (FastAPI inference service), `Dockerfile`, `deploy/`, tests `test_api.py`, `test_api_http.py`. The report-generation layer lives in a separate repo (`/home/han/Desktop/projects/tsn_bot`).

## 14. Tests (all assert-based, no GPU)

`test_split_dataset.py`, `test_recalibrate_threshold.py`, `test_fit_platt_scaling.py`, `test_compare_transfer_arms.py`, `test_two_stream_fusion.py`, `test_api.py`, `test_api_http.py`. Run any with `python3 <file>`.

## 15. Not used by any paper result (historical, safe to skip)

| File | Why it exists |
|---|---|
| `generate_visuals.py`, `slide*.png` | March 2026 presentation slides |
| `plot_val_test_auc.py`, `autorun_overfit_run.sh` | Early-stopping diagnostics (REPORT.md Run 5) |
| `MI vs Healthy reference.ipynb` | Original cohort curation notebook (partly unrecorded rules; see Limitations) |
| `archive_pre_leakfix/`, `check_point_archive_epoch_snapshots/` | Checkpoints from before the 2026-07-25 threshold-leakage fix |
| `tf_model_zoo/`, most classes in `models.py` | Inherited from the original TSN codebase |
| `real_roc_curve*.png`, `predictions_*.csv` in the root | Per-run outputs of `main_tsn.py` (written to the working directory) |

---

## Known issues worth raising in review

1. **Git**: the Oct–Dec work is on branch `review/oct-dec-2026` (PR #1 into `main`). MIMIC patient-level files (DICOMs, patient tables, split lists, per-clip CSVs) are deliberately excluded by `.gitignore` because the repo is public, so the cohort and analysis scripts cannot be re-run from GitHub alone without credentialed MIMIC access.
2. **Absolute paths**: cohort builders read MIMIC CSVs from `/home/han/Downloads/` and `/run/media/han/MEEEE/` (`build_cardiac_nonmi_cohort.py:21-24`); campaign scripts `cd` to `/home/han/Desktop/projects/TL/mimic/...`. Fine for this machine, not portable.
3. **Exact reproducibility**: seeds fix `random/numpy/torch` but not `cudnn.deterministic`, and several runs were paused/resumed, so re-running a seed will not give identical weights (stated in the paper's Limitations).
4. **Plans not version-controlled**: pre-specification relies on dated files and SHA-256 hashes (Supplementary Table S1); depositing them on OSF before submission is still open.
5. **`models.py` is 1,580 lines**, of which only `TSN_HMCQU` is used; trimming is cosmetic and was left alone to avoid touching the code that produced the results.
