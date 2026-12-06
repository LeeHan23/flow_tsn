# Reprocessing check (original-route test clips through today's pipeline)

Script: `reprocess_check.py`. Random sample (seed 0) of original-route test clips re-extracted from their DICOMs (`a4c_MI/`, `a4c_Normal/`) with the current `extract_mimic_frames` -> `preprocess_mimic` -> `extract_flow`, then scored with the three retrained checkpoints.

## Pixel comparison, old (March 2026) vs new extraction

| Group | Clips | Frame count equal | Frames mean abs diff | Frames identical | Flow count equal | Flow mean abs diff | Flow identical |
|---|---|---|---|---|---|---|---|
| MI | 50 | 50/50 | 0.223 | 0.000 | 50/50 | 0.048 | 0.000 |
| Normal | 20 | 20/20 | 0.214 | 0.000 | 20/20 | 0.048 | 0.000 |

## Scores, published vs re-extracted (retrained model)

| Group | Seed | Median published | Median re-extracted | Mean abs diff | Max abs diff |
|---|---|---|---|---|---|
| MI | 42 | 0.725 | 0.728 | 0.0039 | 0.0162 |
| Normal | 42 | 0.460 | 0.449 | 0.0042 | 0.0154 |
| MI | 123 | 0.694 | 0.694 | 0.0030 | 0.0130 |
| Normal | 123 | 0.435 | 0.434 | 0.0029 | 0.0068 |
| MI | 2026 | 0.652 | 0.650 | 0.0033 | 0.0092 |
| Normal | 2026 | 0.396 | 0.402 | 0.0035 | 0.0080 |
