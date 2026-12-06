"""Negative-control cohort for the shortcut check (paper2/negative_control_plan.md):
MIMIC-IV-ECHO v1.0.1 subjects with at least one circulatory/cardiac hospital
ICD code and no MI code, not in a4c_MI/ or a4c_Normal/. Draws 150 + 50 spare
subjects (seed 42) and one study each (earliest), writes the study list,
the subgroup flags, and the wget URL list for the DICOMs.

Hospital codes only (MIMIC-IV 3.1 hosp/diagnoses_icd): the ED module was not
available when this cohort was drawn, and the draw is kept as is.
load_eligible(ed=True) adds MIMIC-IV-ED diagnosis codes, as the notebook did,
for later cohorts; ed_mi_subjects() finds drawn patients with an ED-only MI.
Prefix rules follow MI vs Healthy reference.ipynb.

Run: python3 build_cardiac_nonmi_cohort.py
"""
import csv
import gzip
import os
import random
from collections import defaultdict

HOSP = "/home/han/Desktop/physionet.org/files/mimiciv/3.1/hosp/diagnoses_icd.csv.gz"
ED = "/run/media/han/MEEEE/physionet.org/files/mimic-iv-ed/2.2/ed/diagnosis.csv.gz"
RECORDS = "/home/han/Downloads/echo-record-list.csv"
STUDIES = "/home/han/Downloads/echo-study-list.csv"
OUT = "negative_control"
URL = "https://physionet.org/files/mimic-iv-echo/1.0.1/"

CARDIAC = ("I", "39", "40", "41", "42", "43", "44", "45")      # notebook's circulatory prefixes
MI = ("I21", "I22", "I23", "I252", "410", "412")               # training MI codes + ICD-9 old MI (412)
SUBGROUPS = {
    "heart_failure": ("I50", "428"),
    "af_flutter": ("I48", "4273"),
    "valve": ("I34", "I35", "I36", "I37", "424"),
    "cardiomyopathy": ("I42", "425"),
}
N_MAIN, N_SPARE = 150, 50


def read_codes(path, subjects, codes):
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            if r["subject_id"] in subjects:
                codes[r["subject_id"]].add(r["icd_code"].strip())
    return codes


def ed_mi_subjects(subjects):
    """Subjects among `subjects` with an MI code in the ED diagnoses."""
    ed = read_codes(ED, set(subjects), defaultdict(set))
    return {s for s, c in ed.items() if any(x.startswith(MI) for x in c)}


def load_eligible(ed=False):
    """Eligible cardiac non-MI subjects (sorted), their codes, studies, DICOM counts.
    ed=True adds MIMIC-IV-ED diagnosis codes to the hospital codes."""
    echo_subjects = {r["subject_id"] for r in csv.DictReader(open(STUDIES))}
    codes = read_codes(HOSP, echo_subjects, defaultdict(set))
    if ed:
        read_codes(ED, echo_subjects, codes)

    used = {f.split("_")[0][1:] for lab in ("a4c_MI", "a4c_Normal") for f in os.listdir(lab)}
    eligible = sorted(s for s, c in codes.items()
                      if s not in used
                      and any(x.startswith(CARDIAC) for x in c)
                      and not any(x.startswith(MI) for x in c))

    studies = defaultdict(list)
    for r in csv.DictReader(open(STUDIES)):
        studies[r["subject_id"]].append((r["study_datetime"], r["study_id"]))
    n_files = defaultdict(int)
    for r in csv.DictReader(open(RECORDS)):
        n_files[r["study_id"]] += 1
    print(f"echo subjects {len(echo_subjects)}; with {'hosp+ED' if ed else 'hosp'} codes {len(codes)}; "
          f"excluded as training {len(used & set(codes))}")
    return eligible, codes, studies, n_files


def write_cohort(picked, sets, codes, studies, n_files, cohort_path, urls_path):
    """Earliest study per subject, subgroup flags; writes the cohort CSV and wget URL list."""
    rows = []
    for s, set_name in zip(picked, sets):
        dt, study = min(studies[s])
        flags = {k: int(any(x.startswith(p) for x in codes[s])) for k, p in SUBGROUPS.items()}
        rows.append(dict(subject_id=s, study_id=study, study_datetime=dt, n_dicoms=n_files[study],
                         set=set_name, **flags))
    os.makedirs(os.path.dirname(cohort_path), exist_ok=True)
    with open(cohort_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(urls_path, "w") as f:
        for r in rows:
            f.write(f"{URL}files/p{r['subject_id'][:2]}/p{r['subject_id']}/s{r['study_id']}/\n")
    return rows


def main():
    eligible, codes, studies, n_files = load_eligible()
    rng = random.Random(42)
    picked = rng.sample(eligible, N_MAIN + N_SPARE)
    rows = write_cohort(picked, ["main"] * N_MAIN + ["spare"] * N_SPARE, codes, studies, n_files,
                        f"{OUT}/cohort.csv", f"{OUT}/download_urls.txt")

    print(f"eligible cardiac non-MI {len(eligible)}; picked {len(rows)} ({N_MAIN} main + {N_SPARE} spare)")
    for k in SUBGROUPS:
        print(f"  {k}: {sum(r[k] for r in rows[:N_MAIN])}/{N_MAIN} main")
    print(f"DICOMs to download: {sum(r['n_dicoms'] for r in rows)} "
          f"(main {sum(r['n_dicoms'] for r in rows[:N_MAIN])})")

if __name__ == "__main__":
    main()
