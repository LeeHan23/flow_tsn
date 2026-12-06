# Test AUROC by scanner model (post hoc)

| Scanner | MI clips | Healthy clips | Cardiac clips |
|---|---|---|---|
| Vivid E95 | 202 | 50 | 387 |
| Vivid S70 | 139 | 6 | 184 |
| Vivid E90 | 3 | 0 | 14 |

AUROC with patient-level cluster bootstrap 95% CI; scanners with fewer than 10 clips in a group are skipped.

| Model | Seed | Scanner | MI vs cardiac non-MI | MI vs healthy |
|---|---|---|---|---|
| original | 42 | Vivid E95 | 0.692 [0.613, 0.768] | 0.835 [0.755, 0.909] |
| original | 42 | Vivid S70 | 0.754 [0.664, 0.832] | — |
| original | 42 | Vivid E90 | — | — |
| original | 123 | Vivid E95 | 0.635 [0.546, 0.724] | 0.813 [0.715, 0.897] |
| original | 123 | Vivid S70 | 0.718 [0.631, 0.803] | — |
| original | 123 | Vivid E90 | — | — |
| original | 2026 | Vivid E95 | 0.605 [0.516, 0.693] | 0.793 [0.693, 0.883] |
| original | 2026 | Vivid S70 | 0.694 [0.594, 0.786] | — |
| original | 2026 | Vivid E90 | — | — |
| retrained | 42 | Vivid E95 | 0.804 [0.741, 0.862] | 0.730 [0.627, 0.829] |
| retrained | 42 | Vivid S70 | 0.844 [0.769, 0.904] | — |
| retrained | 42 | Vivid E90 | — | — |
| retrained | 123 | Vivid E95 | 0.796 [0.731, 0.853] | 0.754 [0.650, 0.851] |
| retrained | 123 | Vivid S70 | 0.849 [0.782, 0.904] | — |
| retrained | 123 | Vivid E90 | — | — |
| retrained | 2026 | Vivid E95 | 0.786 [0.722, 0.843] | 0.750 [0.653, 0.841] |
| retrained | 2026 | Vivid S70 | 0.827 [0.750, 0.890] | — |
| retrained | 2026 | Vivid E90 | — | — |
