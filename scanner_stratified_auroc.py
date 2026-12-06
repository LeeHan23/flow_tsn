"""Scanner-model check for the retraining (Stage 2.5 round 3, failure mode 4).

The Vivid S70 (bedside) recorded about 40% of MI, 30% of cardiac non-MI and 9%
of healthy training clips, so scanner model, a marker of care setting, could be
a shortcut. Reads the DICOM header of every test clip and reports, per scanner
model, the clip counts and the test AUROC (MI vs cardiac non-MI, MI vs healthy)
of the original and retrained models. Post hoc, descriptive.

Writes documentation/scanner_stratified.md.
Run (mimic env): python scanner_stratified_auroc.py
"""
import collections

import numpy as np
import pydicom

from negative_control_analysis import NC, auc, cluster_boot, patient
from retraining_analysis import SEEDS, new, old

DCM = {"a4c_MI/": "a4c_MI/", "a4c_Normal/": "a4c_Normal/", "a4c_cardiac/": f"{NC}/a4c_cardiac_dcm/"}


def scanner(v):
    pre = next(p for p in DCM if v.startswith(p))
    name = v[len(pre):]
    for f in (f"{DCM[pre]}{name}.dcm", f"{DCM[pre]}{'_'.join(name.split('_')[:3])}.dcm"):
        try:
            d = pydicom.dcmread(f, stop_before_pixels=True)
            return str(d.get("ManufacturerModelName", "?")).strip()
        except FileNotFoundError:
            continue
    raise FileNotFoundError(v)


def main():
    test = sorted(line.split()[0] for line in open("retrain/test_list.txt"))
    scan = {v: scanner(v) for v in test}
    cls = lambda v: "MI" if v.startswith("a4c_MI/") else "healthy" if v.startswith("a4c_Normal/") else "cardiac"
    counts = collections.Counter((scan[v], cls(v)) for v in test)
    models = sorted({s for s, _ in counts}, key=lambda s: -sum(n for (m, _), n in counts.items() if m == s))
    out = ["# Test AUROC by scanner model (post hoc)", "",
           "| Scanner | MI clips | Healthy clips | Cardiac clips |", "|---|---|---|---|"]
    out += [f"| {m} | {counts[(m, 'MI')]} | {counts[(m, 'healthy')]} | {counts[(m, 'cardiac')]} |" for m in models]
    out += ["", "AUROC with patient-level cluster bootstrap 95% CI; scanners with fewer than 10 clips in a group are skipped.", "",
            "| Model | Seed | Scanner | MI vs cardiac non-MI | MI vs healthy |", "|---|---|---|---|---|"]
    for name, get in (("original", lambda s: old(s, set(test))), ("retrained", new)):
        for s in SEEDS:
            sc = get(s)
            for m in models:
                g = {k: [(patient(v), sc[v]) for v in test if scan[v] == m and cls(v) == k] for k in ("MI", "healthy", "cardiac")}
                cells = []
                for neg in ("cardiac", "healthy"):
                    if min(len(g["MI"]), len(g[neg])) < 10:
                        cells.append("—")
                        continue
                    a = auc(np.array([x for _, x in g["MI"]]), np.array([x for _, x in g[neg]]))
                    lo, hi = cluster_boot(auc, g["MI"], g[neg])
                    cells.append(f"{a:.3f} [{lo:.3f}, {hi:.3f}]")
                out.append(f"| {name} | {s} | {m} | " + " | ".join(cells) + " |")
    open("documentation/scanner_stratified.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
