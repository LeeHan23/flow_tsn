# Onboarding a new site's data

This is the code-side runbook for pointing this pipeline at a new hospital's
echo data, using the generalization work from the real-world-readiness pass
(`split_dataset.py`'s configurable patient-ID extraction,
`extract_mimic_frames.py`'s validation/PHI-guardrail flags,
`recalibrate_threshold.py`). It does **not** replace the real prerequisites —
IRB/ethics approval, a data use agreement, and confirming the new site's
outcome-label provenance are still required before any of this runs, per the
gaps already documented in `README.md` § Ethics & Data Use and
`documentation/METHODS_RESULTS_DISCUSSION_DRAFT.md` § Limitations.

## What's actually generalized vs. still MIMIC-specific

Be honest with yourself about this before starting:

- **Generalized**: patient-ID extraction (`split_dataset.py`), DICOM
  modality/frame-count validation and PHI guardrail (`extract_mimic_frames.py`),
  the `mimic_frames`→`mimic_flow` path inference (`dataset.py`), and per-class
  output count (`opts.py --num-class`).
- **Still hardcoded**: `main_tsn.py`'s data roots are literally named
  `mimic_frames/` and `mimic_flow/` regardless of site, and the CLI's
  positional `dataset` argument only accepts `mimic` (or the other pre-existing
  enum values) — there's no per-site dataset name yet. A new site's data
  still needs to live under those same folder names, and every command below
  still passes `mimic` as the positional dataset argument, even though the
  images come from somewhere else. Renaming that is a small follow-up, not
  done here.
- **Not attempted anywhere in this pipeline**: burned-in overlay/PHI
  redaction. `extract_mimic_frames.py --overlay-redaction-ack` is a guardrail
  that makes you explicitly acknowledge this, not a fix for it.

## Steps

1. **Confirm de-identification out of band.** MIMIC-IV-ECHO arrives
   pre-de-identified; a new site's raw DICOMs likely aren't. If overlay
   redaction hasn't been handled separately, this pipeline does not do it —
   don't proceed past this step until it has.

2. **Lay out the source DICOMs** the same way `a4c_MI`/`a4c_Normal` are laid
   out today (one folder per class), then extract:

   ```bash
   python3 extract_mimic_frames.py \
     --no-assume-deidentified --overlay-redaction-ack \
     --skip-log new_site_extract_skips.log
   ```

   Review `new_site_extract_skips.log` afterward — anything skipped for
   `Modality != 'US'` or a `NumberOfFrames` mismatch needs a manual look, not
   a silent re-run.

3. **Resize and compute flow** exactly as before (unchanged, no new flags):

   ```bash
   python3 preprocess_mimic.py
   python3 extract_flow.py
   ```

   Caveat carried over from the main real-world-readiness plan, not resolved
   here: `extract_flow.py`'s `BOUND = 20.0` px/frame clip was tuned for
   MIMIC's acquisition rate, not re-derived for a new site's fps. If the new
   site's echo fps is meaningfully different, flow magnitude will be
   systematically off relative to what the model was trained on.

4. **Split with an explicit patient-ID source** — don't rely on the
   MIMIC-shaped default regex for a differently-named dataset:

   ```bash
   # Safest: patient ID as an explicit column (add it to your list-generation
   # step) rather than inferred from the filename.
   python3 split_dataset.py --patient-id-column 3

   # Or, if filenames do encode a patient ID in a consistent but
   # non-MIMIC pattern:
   python3 split_dataset.py --patient-id-regex '<your pattern>'
   ```

   Either way, confirm the printed per-split patient/video counts look
   sane before training on the result — a wrong regex won't error, it'll
   just silently produce the wrong grouping (this is exactly the failure
   mode `--patient-id-column` avoids).

5. **Train/evaluate as usual** (still `mimic` as the positional dataset arg,
   per the caveat above):

   ```bash
   python3 main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
     --arch resnet101 --num_segments 5 --epochs 400 --batch-size 8 --lr 0.001 \
     --snapshot_pref new_site --seed 42 --early-stop-patience 60
   ```

6. **Recalibrate the decision threshold on the new site's validation set —
   never reuse MIMIC's 0.4137 (or the older test-selected 0.7057/0.7685) unchanged.** Run evaluation on the new
   site's held-out validation split (not test) to get a predictions CSV,
   then:

   ```bash
   python3 main_tsn.py mimic Flow mimic_train_list.txt mimic_val_list.txt \
     --arch resnet101 --num_segments 5 \
     --resume check_point/new_site_flow_model_best.pth.tar --evaluate
   # (rename/point at whatever predictions_validation_*.csv that produced)
   python3 recalibrate_threshold.py predictions_validation_new_site.csv
   ```

   Only apply the resulting threshold to the new site's held-out test set —
   fitting it on the test set itself is the same leakage `main_tsn.py`
   already guards against for the original MIMIC split (see `CLAUDE.md` §
   Decision threshold).

7. **If deploying via `api.py`**, update `OPTIMAL_THRESHOLD` and
   `THIS_CHECKPOINT_TEST_AUC` to the new site's own numbers from steps 5-6 —
   don't leave MIMIC's constants in place pointing at different weights (see
   the `seeded42`/`myrun_flow_es` mismatch this exact mistake caused, fixed
   in commit `b276c2d`).
