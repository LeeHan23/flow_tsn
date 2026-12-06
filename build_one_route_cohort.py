"""One-route MIMIC-IV-ECHO cohort for MI vs non-MI (paper2/one_route_plan.md).

Every class assembled by one rule, with the echo taken in the same setting
(during a hospital admission), regardless of earlier cohorts:
  MI (1): acute MI code (I21, I22, 410) on a hospital admission, first echo study
          recorded during such an admission. All eligible patients (no draw).
  non-MI (0): no MI code at any time (I21, I22, I23, I252, 410, 412; hospital + ED),
          at least one code, first echo study recorded during any hospital admission.
          N_NONMI drawn at random (seed 42).
Patient-level split 70/15/15 within each class (seed 42), fixed before download.

Writes negative_control/one_route_cohort.csv, one_route_download_urls.txt (studies
not yet complete on disk) and documentation/one_route_counts.md (pool sizes, incl.
the care setting of the healthy-rule patients). Run: python3 build_one_route_cohort.py
"""
import csv
import os
import random
from collections import defaultdict

import pandas as pd

from build_cardiac_nonmi_cohort import CARDIAC, ED, HOSP, OUT, RECORDS, STUDIES, SUBGROUPS, URL, read_codes
from build_same_route_healthy_cohort import EXCL

H = "/home/han/Desktop/physionet.org/files/mimiciv/3.1/hosp/"
DL = "/run/media/han/MEEEE/physionet.org/files/mimic-iv-echo/1.0.1/"
MI_ANY = ("I21", "I22", "I23", "I252", "410", "412")
ACUTE = ("I21", "I22", "410")
ISCH = ("I20", "I24", "I25", "411", "413", "414")       # non-infarct ischaemic (I25.2 excluded by MI_ANY)
N_NONMI = 400


def split(ids, rng):
    ids = sorted(ids)
    rng.shuffle(ids)
    a, b = round(.7 * len(ids)), round(.85 * len(ids))
    return {s: "train" if i < a else "val" if i < b else "test" for i, s in enumerate(ids)}


def main():
    echo = {r["subject_id"] for r in csv.DictReader(open(STUDIES))}
    codes = read_codes(HOSP, echo, defaultdict(set))
    read_codes(ED, echo, codes)
    st = pd.read_csv(STUDIES, dtype=str)
    st["t"] = pd.to_datetime(st.study_datetime)
    adm = pd.read_csv(H + "admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime"],
                      dtype={"subject_id": str})
    adm[["admittime", "dischtime"]] = adm[["admittime", "dischtime"]].apply(pd.to_datetime)
    dx = pd.read_csv(H + "diagnoses_icd.csv.gz", usecols=["hadm_id", "icd_code"], dtype=str)
    acute_hadm = set(dx[dx.icd_code.str.startswith(ACUTE)].hadm_id.astype(int))
    inpt = st.merge(adm, on="subject_id")
    inpt = inpt[(inpt.t >= inpt.admittime) & (inpt.t <= inpt.dischtime)].sort_values("t")

    mi = inpt[inpt.hadm_id.isin(acute_hadm)].drop_duplicates("subject_id")
    nonmi_ids = {s for s, c in codes.items() if c and not any(x.startswith(MI_ANY) for x in c)}
    nonmi_pool = inpt[inpt.subject_id.isin(nonmi_ids)].drop_duplicates("subject_id")
    picked = set(random.Random(42).sample(sorted(nonmi_pool.subject_id), N_NONMI))
    nonmi = nonmi_pool[nonmi_pool.subject_id.isin(picked)]

    n_files, paths = defaultdict(int), defaultdict(list)
    for r in csv.DictReader(open(RECORDS)):
        n_files[r["study_id"]] += 1
        paths[r["study_id"]].append(r["dicom_filepath"])
    orig = {f.split("_")[0][1:] for lab in ("a4c_MI", "a4c_Normal") for f in os.listdir(lab)}
    rng = random.Random(42)
    sets = {**split(mi.subject_id, rng), **split(nonmi.subject_id, rng)}

    rows = []
    for df, label in ((mi, 1), (nonmi, 0)):
        for r in df.itertuples():
            c = codes[r.subject_id]
            rows.append(dict(subject_id=r.subject_id, study_id=r.study_id, study_datetime=r.study_datetime,
                             hadm_id=int(r.hadm_id), label=label, set=sets[r.subject_id], n_dicoms=n_files[r.study_id],
                             in_original_cohort=int(r.subject_id in orig),
                             circulatory=int(any(x.startswith(CARDIAC) for x in c)),
                             ischaemic_non_mi=int(any(x.startswith(ISCH) for x in c)),
                             healthy_rule=int(not any(x.startswith(EXCL) for x in c)),
                             **{k: int(any(x.startswith(p) for x in c)) for k, p in SUBGROUPS.items()}))
    with open(f"{OUT}/one_route_cohort.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    todo = [r for r in rows if not all(os.path.exists(DL + p) for p in paths[r["study_id"]])]
    with open(f"{OUT}/one_route_download_urls.txt", "w") as f:
        f.writelines(f"{URL}files/p{r['subject_id'][:2]}/p{r['subject_id']}/s{r['study_id']}/\n"
                     for r in sorted(todo, key=lambda r: r["set"] != "test"))      # test patients first

    healthy = {s for s, c in codes.items() if c and not any(x.startswith(EXCL) for x in c)}
    out = ["# One-route cohort: pool sizes (build_one_route_cohort.py)", "",
           f"- Echo subjects {len(echo)}; with any hospital/ED code {len(codes)}.",
           f"- MI: acute code on an admission with an echo during it: **{len(mi)}** patients, all taken; "
           f"{int(mi.subject_id.isin(orig).sum())} were in the original curated MI cohort.",
           f"- Non-MI with an echo during any admission: {len(nonmi_pool)} patients "
           f"({int(nonmi_pool.subject_id.map(lambda s: any(x.startswith(CARDIAC) for x in codes[s])).sum())} with a "
           f"circulatory code); **{N_NONMI}** drawn (seed 42).",
           f"- Healthy-rule patients (original exclusion list): {len(healthy)}; with any echo during an admission: "
           f"{int(inpt.subject_id.isin(healthy).groupby(inpt.subject_id).any().sum())}. The healthy class cannot be "
           "matched to MI on care setting, so it is not a separate class here.",
           "", "| Class | Set | Patients | DICOMs |", "|---|---|---|---|"]
    for lab in (1, 0):
        for s in ("train", "val", "test"):
            x = [r for r in rows if r["label"] == lab and r["set"] == s]
            out.append(f"| {'MI' if lab else 'non-MI'} | {s} | {len(x)} | {sum(r['n_dicoms'] for r in x)} |")
    out += ["", f"To download: {len(todo)} studies, {sum(r['n_dicoms'] for r in todo)} DICOMs "
            f"({len(rows) - len(todo)} studies already complete on disk); test patients first."]
    open("documentation/one_route_counts.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
