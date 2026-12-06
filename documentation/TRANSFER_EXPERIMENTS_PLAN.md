# Transfer-Learning Evidence Plan (MIMIC-IV → HMC-QU)

**Thesis claim being tested (author's words, 2026-10-19):** "the model i trained is transferable" — a model trained on MIMIC-IV can be transferred to and used on HMC-QU, "albeit requiring some form of fine tuning based on the population" of the target site.

**Existing evidence (Run 11, `REPORT.md`):** frozen MIMIC model on HMC-QU 0.650 ± 0.028 (3 seeds); ImageNet-init "scratch" 7-fold CV pooled AUROC 0.574 [0.483, 0.663]; MIMIC-init fine-tuned 0.801 [0.728, 0.867]; fine-tuned beat scratch in 6/7 paired folds (1 tie). **Weakness:** one training seed per fold, test folds of 15–23 clips, no formal test of the AUROC difference.

## Experiments

| # | Experiment | Question it answers | Priority | Status |
|---|---|---|---|---|
| E1 | Repeat `mimicft_raw` and `scratch_raw` 7-fold CV with seeds 123 and 2026 (seed 42 already done); report paired ΔAUROC with bootstrap CI and DeLong test on pooled out-of-fold predictions | Is the fine-tuned-vs-scratch gap robust to training randomness, and statistically significant? | **Priority** | **Done** (2026-10-19). Pooled AUROC, 3 seeds: MIMIC-init full fine-tune 0.773 ± 0.031 (seed-avg score 0.791 [0.719, 0.859]); ImageNet scratch 0.629 ± 0.064 (0.654 [0.569, 0.736]). Paired Δ = +0.137 [+0.053, +0.221], DeLong p = 0.0011; positive in all 3 seeds (+0.227 / +0.078 / +0.127); fine-tune wins 13/21 paired folds (2 ties). Seed 42 (0.801) was the best fine-tune seed, so Run 11's single-seed number overstated the mean |
| E2 | Head-only fine-tuning: MIMIC weights, backbone frozen (`--init-weights … --freeze-backbone`), seeds 42/123/2026, same 7 folds | Do the MIMIC-learned features themselves transfer, or is full re-training of the backbone needed? | **Priority** | **Done** (2026-10-19): pooled AUROC 0.668 / 0.677 / 0.686 (seeds 42/123/2026), mean 0.677 ± 0.009; seed-averaged 0.678 [0.589, 0.757]. 3-seed paired: full fine-tune − frozen = +0.113 [+0.045, +0.182], DeLong p = 0.0007 (16/21 folds); frozen − scratch = +0.023 [−0.064, +0.114], p = 0.6 (10/21 folds) — head-only transfer is no better than scratch |
| E3 | Kinetics-pretrained TSN flow initialisation as a third arm | Is the gain from *cardiac/MI* knowledge, or from any motion pretraining? (ImageNet RGB weights handicap a flow input) | Strong | **Done** (runs finished 2026-10-20, summarised 2026-12-06 by `compare_transfer_arms.py`): ResNet-50 pooled AUROC, 3 seeds: Kinetics-flow init 0.564 ± 0.045 (seed-avg 0.612 [0.523, 0.699]); ImageNet init 0.625 ± 0.020 (0.645 [0.556, 0.727]). Δ = −0.033 [−0.115, +0.053], DeLong p = 0.45 (10/21 folds). Generic motion pretraining does not help, so the MIMIC fine-tune gain is task/domain knowledge, not motion pretraining as such (depth caveat: ResNet-50 vs ResNet-101) |
| E4 | Learning curve: fine-tune with 10/25/50/100% of each training fold, MIMIC-init vs scratch | How many labelled local videos does a target hospital need? (tests the "fine-tune at the local hospital" argument) | Strong | **Done** (runs finished 2026-10-20, summarised 2026-12-06 by `compare_transfer_arms.py`): seed-avg pooled AUROC, MIMIC-init vs scratch, at 10% 0.685 vs 0.547 (Δ +0.138 [+0.034, +0.241], p = 0.008); 25% 0.725 vs 0.657 (Δ +0.068 [−0.031, +0.172], p = 0.19); 50% 0.767 vs 0.624 (Δ +0.143 [+0.044, +0.237], p = 0.003); 100% 0.791 vs 0.654 (E1). MIMIC init with ~11 local training clips per fold (10%) ≈ scratch with all ~114 |
| E5a | Paragraph: recalibration (threshold/Platt) cannot rescue the frozen model — AUROC is rank-based and unchanged by monotonic recalibration | Is fine-tuning *necessary*, not just recalibration? | Cheap, no runs | **Done** (2026-10-19, `recalibration_ceiling.py`) — see E5a result below |
| E5b | Grad-CAM on HMC-QU: does attention fall on the segments HMC-QU labels as infarcted (fine-tuned vs scratch vs frozen)? | Does the transferred model look at the right wall segments? | Optional | Not started |
| E5c | Acquisition-difference table: frame rate, resolution, clip length, vendor, label definition — MIMIC-IV-ECHO vs HMC-QU | What actually shifts between the datasets? Flow is px/frame, so frame rate changes flow magnitude | Cheap, no runs | **Done** (2026-10-19, `acquisition_differences.py` → `documentation/acquisition_differences.csv`) — see E5c result below |

### E5a result — recalibration cannot rescue the frozen model

Frozen MIMIC model (3-seed mean score) on HMC-QU, n=162: AUROC 0.663. Even an **oracle** threshold tuned on the test clips themselves (optimistic by construction) reaches only sens 0.677 / spec 0.667, Youden's J 0.344. The MIMIC-init fully fine-tuned model (seed 42) at its honest fold-validation thresholds reaches J 0.374 (sens 0.548 / spec 0.826), and J 0.473 at 0.5 (sens 0.849 / spec 0.623), with AUROC 0.801. The frozen model's mean score is 0.250 against an MI prevalence of 0.574 (it under-calls MI on HMC-QU); out-of-fold Platt scaling fixes the probability scale (Brier 0.336 → 0.233, mean score 0.572) but cannot change ranking within a fold (pooled AUROC 0.663 → 0.638 only because separate per-fold Platt fits are pooled). Conclusion: the frozen model's problem is discrimination, not calibration, so fine-tuning is necessary.

### E5c result — acquisition differences (header metadata; flow is computed on 224×224 letterboxed frames for both datasets)

| | MIMIC-IV-ECHO (n=2,909) | HMC-QU (n=162) |
|---|---|---|
| Frame rate (fps), median [IQR] (range) | 29.8 [29.7, 29.9] (20.9–115.8) | 30.0 [30.0, 30.0] (30.0–60.0) |
| Frames per clip, median [IQR] (range) | 80 [68, 92] (3–857) | 46 [39, 52] (13–136) |
| Clip duration, median | 2.66 s | 1.53 s |
| Native resolution | 1016×708 (all) | 636×422 (122), 636×434 (38), 974×604 (1) |
| Vendor | GE Vivid E95 (1,769), Vivid S70 (1,063), Vivid E90 (77) | Not stored in the AVI files; HMC-QU documentation reports Philips and GE Vivid machines (**verify against the HMC-QU dataset paper**) |
| Label | ICD-9/10 diagnosis codes, per subject | Per-segment visual wall-motion read; MI if any of 6 segments is MI |

Reading: frame rate is matched (~30 fps), so flow magnitude per frame is comparable; aspect ratios are similar (1.44 vs 1.51), so letterboxing pads similarly. The real differences are clip length (HMC-QU clips are ~1.7× shorter, so each of the 5 TSN segments covers less of the cardiac cycle), vendor mix (MIMIC is GE-only), and label definition.

### Implementation notes (E1, E2)

- Runner: `hmcqu_cv/run_cv.sh <scratch|mimicft> raw`, now with env `SEED` (default 42) and `EXTRA` (extra training flags, e.g. `--freeze-backbone`); output folder suffix via `TAG`.
- Folds, lists, epochs/patience (200/40), lr 0.001, batch 8 are identical to Run 11, so seed-42 results are reused unchanged.
- E2 head initialisation: `--init-weights` loads the full MIMIC state dict, so the head starts from the MIMIC head and is re-trained on HMC-QU while the backbone stays frozen (head-only fine-tuning, not a randomly re-initialised linear probe).
- Campaign script: `hmcqu_cv/run_transfer_campaign.sh`; log `hmcqu_cv/transfer_campaign.log`.
- Analysis (after runs): paired bootstrap ΔAUROC + DeLong test, per seed and seed-averaged scores.

### E3 design note (2026-10-19)

The only published Kinetics-400 TSN **flow** checkpoints are ResNet-50 (MMAction2 0.x, `tsn_r50_320p_1x1x3_110e_kinetics400_flow_20200705-3036bab6.pth`; `in_channels=10` = 5 stacked x/y flow pairs, matching this pipeline). The thesis model is ResNet-101, and no ResNet-101 Kinetics flow weights were found. Options:
- **A (cheap):** ResNet-50 Kinetics-flow init vs ResNet-50 ImageNet init on HMC-QU. Clean test of "does motion pretraining help over ImageNet", but compares to the ResNet-101 MIMIC arm only across a depth change.
- **B (clean, costly):** also retrain the MIMIC model as ResNet-50 (3 seeds on MIMIC), then compare all inits at depth 50. Adds multi-day MIMIC training.
- **C:** drop E3 and state the ImageNet-init handicap as a limitation.
**Chosen: A.** Converter `convert_kinetics_flow_r50.py` maps all 318 backbone tensors (strict load verified) and rescales conv1 by 255×0.226/128 so the first layer sees MMAction2's (p−128)/128 input normalisation exactly. Channel layout (5 frames × interleaved x/y) and clip_len=5 match MMAction2's config. Thesis wording must note the depth change (ResNet-50 here vs ResNet-101 for the MIMIC arm).

### GPU memory incident (2026-10-19)

`mimicft_s123` and `scratch_s123` hit CUDA OOM: full ResNet-101 training needs ~7.4 GB and two `recipe_bot` processes (`web_api.py`, Streamlit `app.py`) hold ~7 GB. Frozen-backbone runs fit. `run_remaining.sh` waits for ≥ 8.5 GB free before each config and re-runs failed configs (finished folds are skipped).

**Script-edit incident (2026-10-19):** `run_cv.sh` was edited (E3 arms) while `mimicft_frozen_s123` was executing it; bash reads scripts incrementally, so the running copy executed a misaligned line that overwrote `mimicft_raw_frozen_s123/LOGS/fold6_eval.log` (predictions CSV unaffected — verified identical). `hmcqu_cv/fix_frozen_s123_fold6_eval.sh` re-runs that deterministic eval when GPU memory allows (log `fix_fold6.log`). Do not edit `run_cv.sh`, `run_transfer_campaign.sh`, or `run_remaining.sh` while campaigns are running.

## Qwen chatbot — answered 2026-10-19 (placement in `/home/han/Desktop/projects/TL/PHD_THESIS_PLAN.md` §4)

Author's answers: (1) code in `/home/han/Desktop/projects/bare_NutriChatbot` (base) and `/home/han/Desktop/projects/tsn_bot` (this application) — explains the results and produces a report from echo videos; (2) not evaluated (though `tsn_bot/eval_report_models.py` already runs deterministic grounding/format checks across Ollama models); (3) research question stays on classification; the chatbot is for practicality.

Original questions:

A local Qwen-model chatbot that explains the classifier's results exists but is not in the `mimic/` project tree. Before it can be placed in the thesis, the author will answer:

1. Where the code lives and what it does (explain a single prediction to a clinician? answer questions about the study's results?).
2. Whether it has been evaluated (factual accuracy against the model's real outputs, hallucination rate, clinician/user ratings). Unevaluated → system description (Methods/appendix); evaluated → a contribution.
3. Whether it joins the research question as a third objective (explainability; LR §2.5.1 "black-box" dilemma) or stays supporting engineering.

Note: Ollama (which presumably serves the Qwen model) is stopped during GPU campaigns because it OOM-killed training runs before; restart it with `sudo systemctl start ollama` afterwards.
