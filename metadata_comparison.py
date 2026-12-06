"""Metadata comparison after the same-route MI test and the reprocessing check
(documentation/same_route_mi_results.md, reprocess_check.md).

The retrained model separates original-route from same-route MI (AUROC 0.855)
and re-extraction leaves its scores unchanged, so the cue is in the clips. This
compares the four groups on DICOM header fields and on the clinical timing of
the echo, to look for what the original curation selected on. Headers only
(pydicom stop_before_pixels), CPU. Post hoc, descriptive.

Groups (all clips, not only test): original-route MI (a4c_MI/), same-route MI
(negative_control/a4c_MI_sameroute_dcm/), cardiac non-MI (negative-control
cohort, a4c_cardiac_dcm/), healthy (a4c_Normal/).
For each numeric field: median [IQR] per group and the clip-level AUROC of
original-route vs same-route MI (0.5 = no difference). Categorical fields: share
of the most common values. Retrained seed-mean score per clip where scored
(test clips and same-route MI), to see whether a field tracks the score.

Writes documentation/metadata_comparison.md and documentation/metadata_comparison.csv.
Run (mimic env): python metadata_comparison.py
"""
import glob
import os
from collections import Counter

import numpy as np
import pandas as pd
import pydicom

from negative_control_analysis import auc
from retraining_analysis import SEEDS, preds

HOSP = "/home/han/Desktop/physionet.org/files/mimiciv/3.1/hosp/"
STUDIES = "/home/han/Downloads/echo-study-list.csv"
MI = ("I21", "I22", "I23", "I252", "410")
GROUPS = {"MI_orig": ("a4c_MI", "a4c_MI/"), "MI_same": ("negative_control/a4c_MI_sameroute_dcm", "a4c_MI_sameroute/"),
          "cardiac": ("negative_control/a4c_cardiac_dcm", "a4c_cardiac/"), "healthy": ("a4c_Normal", "a4c_Normal/")}
NUM = ["frames", "duration_s", "heart_rate", "fps", "depth_cm_per_px", "compression_ratio", "instance_number",
       "clips_in_set_per_patient", "patient_height_m", "patient_weight_kg", "age_at_echo", "real_year",
       "days_echo_minus_first_mi_admit", "score_rt"]
CAT = ["scanner", "software", "station", "institution", "echo_setting", "mi_timing", "sex"]


def header(f):
    d = pydicom.dcmread(f, stop_before_pixels=True)
    reg = d.get("SequenceOfUltrasoundRegions")
    ft = d.get("FrameTime")
    n = int(d.get("NumberOfFrames") or 1)
    return dict(frames=n, fps=1000 / float(ft) if ft else np.nan, duration_s=n * float(ft) / 1000 if ft else np.nan,
                heart_rate=float(d.get("HeartRate") or np.nan),
                depth_cm_per_px=float(reg[0].PhysicalDeltaY) if reg and "PhysicalDeltaY" in reg[0] else np.nan,
                compression_ratio=float(d.get("LossyImageCompressionRatio") or np.nan),
                instance_number=int(d.get("InstanceNumber") or 0), scanner=str(d.get("ManufacturerModelName", "")),
                software=str(d.get("SoftwareVersions", "")), station=str(d.get("StationName", "")),
                institution=str(d.get("InstitutionName", "")), sex=str(d.get("PatientSex", "")),
                patient_height_m=float(d.get("PatientSize") or np.nan),
                patient_weight_kg=float(d.get("PatientWeight") or np.nan))


def clinical(df):
    """Echo timing: setting (during any admission or not) and timing against MI-coded admissions."""
    subj = set(df.subject_id)
    st = pd.read_csv(STUDIES, usecols=["subject_id", "study_id", "study_datetime"]).drop_duplicates("study_id")
    df = df.merge(st[["study_id", "study_datetime"]], on="study_id", how="left")
    df["echo_t"] = pd.to_datetime(df.study_datetime)
    adm = pd.read_csv(HOSP + "admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime"])
    adm = adm[adm.subject_id.isin(subj)]
    adm[["admittime", "dischtime"]] = adm[["admittime", "dischtime"]].apply(pd.to_datetime)
    dx = pd.read_csv(HOSP + "diagnoses_icd.csv.gz", usecols=["subject_id", "hadm_id", "icd_code"], dtype=str)
    dx = dx[dx.subject_id.astype(int).isin(subj)]
    mi_hadm = set(dx[dx.icd_code.str.startswith(MI)].hadm_id.astype(int))
    pat = pd.read_csv(HOSP + "patients.csv.gz", usecols=["subject_id", "anchor_age", "anchor_year", "anchor_year_group"])
    df = df.merge(pat, on="subject_id", how="left")
    df["age_at_echo"] = df.anchor_age + df.echo_t.dt.year - df.anchor_year
    df["real_year"] = df.anchor_year_group.str[:4].astype(float) + 1 + df.echo_t.dt.year - df.anchor_year

    by = {s: g for s, g in adm.groupby("subject_id")}
    setting, timing, days = [], [], []
    for s, t in zip(df.subject_id, df.echo_t):
        a = by.get(s)
        if a is None:
            setting.append("no admission"); timing.append("no MI admission"); days.append(np.nan); continue
        cur = a[(a.admittime <= t) & (t <= a.dischtime)]
        setting.append("inpatient" if len(cur) else "outpatient/ED")
        mi = a[a.hadm_id.isin(mi_hadm)]
        if not len(mi):
            timing.append("no MI admission"); days.append(np.nan); continue
        first = mi.admittime.min()
        days.append((t - first).total_seconds() / 86400)
        timing.append("during MI admission" if cur.hadm_id.isin(mi_hadm).any() else
                      "after first MI admission" if t > first else "before first MI admission")
    df["echo_setting"], df["mi_timing"], df["days_echo_minus_first_mi_admit"] = setting, timing, days
    return df


def main():
    score = {}
    for s in SEEDS:
        for v, x in preds(f"negative_control/same_route_eval/predictions_test_sr_rt_main{s}.csv").items():
            score.setdefault(v, []).append(x)
    rows = []
    for g, (d, key) in GROUPS.items():
        for f in sorted(glob.glob(f"{d}/*.dcm")):
            stem = os.path.basename(f)[:-4]
            p = stem.split("_")
            sc = score.get(key + stem)
            rows.append(dict(group=g, clip=key + stem, subject_id=int(p[0][1:]), study_id=int(p[1]),
                             score_rt=np.mean(sc) if sc else np.nan, **header(f)))
    df = pd.DataFrame(rows)
    df["clips_in_set_per_patient"] = df.groupby(["group", "subject_id"]).clip.transform("count")
    df = clinical(df)
    df.to_csv("documentation/metadata_comparison.csv", index=False)

    G = list(GROUPS)
    out = ["# Metadata comparison: original-route vs same-route MI, cardiac non-MI, healthy", "",
           "Script: `metadata_comparison.py` (DICOM headers + MIMIC-IV hosp admissions/diagnoses/patients). Post hoc, "
           "descriptive. All clips of each group (not only test). Per-clip table: `documentation/metadata_comparison.csv`.", "",
           "| Group | Clips | Patients |", "|---|---|---|"]
    out += [f"| {g} | {sum(df.group == g)} | {df[df.group == g].subject_id.nunique()} |" for g in G]
    out += ["", "## Numeric fields: median [IQR]; AUROC original-route vs same-route MI (clip level)", "",
            "| Field | " + " | ".join(G) + " | AUROC orig vs same MI |", "|---|" + "---|" * (len(G) + 1)]
    for c in NUM:
        cells = []
        for g in G:
            x = df.loc[df.group == g, c].dropna()
            fm = ".0f" if c == "real_year" else ".3g"
            cells.append(f"{x.median():{fm}} [{x.quantile(.25):{fm}}, {x.quantile(.75):{fm}}] (n={len(x)})" if len(x) else "–")
        a, b = (df.loc[df.group == g, c].dropna().values for g in ("MI_orig", "MI_same"))
        out.append(f"| {c} | " + " | ".join(cells) + f" | {auc(a, b):.3f} |" if len(a) and len(b) else " | – |")
    out += ["", "## Categorical fields: share of clips (top values)", ""]
    for c in CAT:
        top = [k for k, _ in Counter(df[c]).most_common(6)]
        out += [f"### {c}", "", "| Value | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
        for k in top:
            out.append(f"| {k or '(empty)'} | " + " | ".join(f"{np.mean(df[df.group == g][c] == k):.2f}" for g in G) + " |")
        out.append(f"| (distinct values) | " + " | ".join(str(df[df.group == g][c].nunique()) for g in G) + " |")
        out.append("")
    open("documentation/metadata_comparison.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
