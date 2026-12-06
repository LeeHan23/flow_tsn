"""Analyses added for draft v0.8 (paper2/stage3/review_round2_v06.md, RM2-2, RM2-4, RM2-8, RM2-10). All post hoc.

1. Patient characteristics of every arm (age, sex, echo during an admission / ICU stay, scanner, clips per patient),
   and of the one-route cohort by class and set (TRIPOD+AI item 20).
2. Acuity check, one-route test set: AUROC of ICU-at-scan and of days from admission to echo as predictors of the
   label on their own, and model AUROC within ICU / ward scans and within early / late scans.
3. One-route model AUROC by sex and age band (< 65 / >= 65).
4. Troponin check of MI labels (MIMIC-IV hosp labevents, troponin I 51002/52642 and T 51003): share of MI patients
   with a troponin above the upper reference limit; one-route AUROC with troponin-positive MI only.
5. Patient-level cluster-bootstrap CI for the original model's seed-mean internal test AUROC (0.868).

Every CI: patient-level cluster bootstrap, 2,000 resamples, every group resampled. Seed mean = mean of 3 seed AUROCs.
Needs documentation/v08/troponin_labevents.csv (troponin rows of labevents.csv.gz, extracted with awk on itemid).
Writes documentation/v08_analyses.md and documentation/v08/patients.csv. Run (mimic env): python paper2_v08_analyses.py
"""
import collections
import csv
import os

import numpy as np
import pandas as pd
import pydicom

from negative_control_analysis import auc, cluster_boot, primary_patients
from one_route_analysis import clips, load, mean3, per_patient
from retraining_analysis import SEEDS, preds

H = "/home/han/Desktop/physionet.org/files/mimiciv/3.1/"
STUDIES = "negative_control/echo-study-list.csv"
TROP = "documentation/v08/troponin_labevents.csv"
ACUTE = ("I21", "I22", "410")
MI_ANY = ("I21", "I22", "I23", "I252", "410")


def lines(path, prefix=None):
    out = [x.split()[0] for x in open(path) if x.strip()]
    return [v for v in out if prefix is None or v.startswith(prefix)]


def arms():
    nc = set(primary_patients())
    orl = {s: [x.split() for x in open(f"one_route/{s}_list.txt")] for s in ("train", "val", "test")}
    a = {"Original MI": lines("mimic_list.txt", "a4c_MI/"),
         "Original controls without cardiac codes": lines("mimic_list.txt", "a4c_Normal/"),
         "Cardiac non-MI, negative-control test": [v for v in lines("negative_control/a4c_cardiac_list.txt")
                                                   if v.split("/")[1].split("_")[0] in nc],
         "Cardiac non-MI, retraining draw": lines("negative_control/a4c_cardiac_train_list.txt"),
         "Same-route MI": lines("negative_control/a4c_MI_sameroute_list.txt"),
         "Same-route without cardiac codes": lines("negative_control/a4c_Normal_sameroute_list.txt")}
    for s, rows in orl.items():
        for lab, name in (("1", "MI"), ("0", "non-MI")):
            a[f"One-route {name}, {s}"] = [r[0] for r in rows if r[2] == lab]
    return a


def dcm(v):
    cls, stem = v.split("/")
    f = f"{cls}/{stem}.dcm"
    return f if os.path.exists(f) else f"negative_control/{cls}_dcm/{stem}.dcm"


def clip_table():
    rows = []
    for arm, vs in arms().items():
        for v in vs:
            p = v.split("/")[1].split("_")
            d = pydicom.dcmread(dcm(v), stop_before_pixels=True)
            rows.append(dict(arm=arm, clip=v, subject_id=int(p[0][1:]), study_id=int(p[1]),
                             scanner=str(d.get("ManufacturerModelName", "")).strip() or "?"))
    return pd.DataFrame(rows)


def clinical(df):
    subj = set(df.subject_id)
    st = pd.read_csv(STUDIES, usecols=["study_id", "study_datetime"]).drop_duplicates("study_id")
    df = df.merge(st, on="study_id", how="left")
    df["t"] = pd.to_datetime(df.study_datetime)
    pat = pd.read_csv(H + "hosp/patients.csv.gz", usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    df = df.merge(pat, on="subject_id", how="left")
    df["age"] = df.anchor_age + df.t.dt.year - df.anchor_year
    adm = pd.read_csv(H + "hosp/admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime"],
                      parse_dates=["admittime", "dischtime"])
    icu = pd.read_csv(H + "icu/icustays.csv.gz", usecols=["subject_id", "intime", "outtime"], parse_dates=["intime", "outtime"])
    A = {s: g for s, g in adm[adm.subject_id.isin(subj)].groupby("subject_id")}
    I = {s: g for s, g in icu[icu.subject_id.isin(subj)].groupby("subject_id")}
    inp, inicu, days = [], [], []
    for s, t in zip(df.subject_id, df.t):
        a, i = A.get(s), I.get(s)
        cur = a[(a.admittime <= t) & (t <= a.dischtime)] if a is not None else []
        inp.append(len(cur) > 0)
        days.append((t - cur.admittime.min()).total_seconds() / 86400 if len(cur) else np.nan)
        inicu.append(i is not None and bool(((i.intime <= t) & (t <= i.outtime)).any()))
    df["inpatient"], df["icu"], df["days_from_admit"] = inp, inicu, days
    return df


def q(x, f=".0f"):
    x = pd.Series(x).dropna()
    return f"{x.median():{f}} [{x.quantile(.25):{f}}–{x.quantile(.75):{f}}]"


def characteristics(df, arm_names):
    pt = df.sort_values("t").groupby(["arm", "subject_id"], as_index=False).first()
    cpp = df.groupby(["arm", "subject_id"]).size().rename("n").reset_index()
    rows = [("Patients", lambda a, p, c: f"{len(p)}"), ("Clips", lambda a, p, c: f"{len(c)}"),
            ("Clips per patient, median [IQR]", lambda a, p, c: q(cpp[cpp.arm == a].n)),
            ("Age at echo, years, median [IQR]", lambda a, p, c: q(p.age)),
            ("Female, n (%)", lambda a, p, c: f"{(p.gender == 'F').sum()} ({100 * (p.gender == 'F').mean():.0f}%)"),
            ("Echo during a hospital admission, n (%)", lambda a, p, c: f"{p.inpatient.sum()} ({100 * p.inpatient.mean():.0f}%)"),
            ("Echo during an ICU stay, n (%)", lambda a, p, c: f"{p.icu.sum()} ({100 * p.icu.mean():.0f}%)"),
            ("Clips from Vivid E95 / S70 / other, %", lambda a, p, c: "{:.0f} / {:.0f} / {:.0f}".format(
                100 * (c.scanner == "Vivid E95").mean(), 100 * (c.scanner == "Vivid S70").mean(),
                100 * (~c.scanner.isin(["Vivid E95", "Vivid S70"])).mean())),
            ("Missing age or sex, n", lambda a, p, c: f"{int((p.age.isna() | p.gender.isna()).sum())}")]
    out = ["| Characteristic | " + " | ".join(arm_names) + " |", "|---|" + "---|" * len(arm_names)]
    for name, f in rows:
        out.append(f"| {name} | " + " | ".join(f(a, pt[pt.arm == a], df[df.arm == a]) for a in arm_names) + " |")
    return out


def seed_row(name, pos, neg):
    P, N = np.array([s for _, s in pos]), np.array([s for _, s in neg])
    a = [auc(P[:, i], N[:, i]) for i in range(3)]
    ci = cluster_boot(mean3, pos, neg)
    return (f"| {name} | {len({p for p, _ in pos})} / {len({p for p, _ in neg})} | "
            f"{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f} [{ci[0]:.3f}, {ci[1]:.3f}] |")


def one_auc_row(name, pos, neg):
    """pos/neg: [(patient, value)] one row per patient; AUROC of the value alone."""
    P, N = np.array([v for _, v in pos], float), np.array([v for _, v in neg], float)
    ci = cluster_boot(auc, pos, neg)
    return f"| {name} | {len(pos)} / {len(neg)} | {auc(P, N):.3f} [{ci[0]:.3f}, {ci[1]:.3f}] |"


def troponin(df_pt, cohort):
    tr = pd.read_csv(TROP, usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "ref_range_upper", "flag"],
                     parse_dates=["charttime"])
    tr = tr[tr.subject_id.isin(set(df_pt.subject_id))]
    tr["pos"] = (tr.flag == "abnormal") | (tr.valuenum > tr.ref_range_upper)
    adm = pd.read_csv(H + "hosp/admissions.csv.gz", usecols=["subject_id", "hadm_id", "admittime", "dischtime"],
                      parse_dates=["admittime", "dischtime"])
    dx = pd.read_csv(H + "hosp/diagnoses_icd.csv.gz", usecols=["subject_id", "hadm_id", "icd_code"], dtype=str)
    dx = dx[dx.subject_id.astype(int).isin(set(df_pt.subject_id))]
    acute_hadm = set(dx[dx.icd_code.str.startswith(ACUTE)].hadm_id.astype(int))
    mi_hadm = set(dx[dx.icd_code.str.startswith(MI_ANY)].hadm_id.astype(int))

    def status(s, hadms):
        """'positive' / 'negative' / 'not measured' for troponin during the given admissions (+-1 day)."""
        a = adm[(adm.subject_id == s) & adm.hadm_id.isin(hadms)]
        t = tr[tr.subject_id == s]
        hit = t[[any((x >= r.admittime - pd.Timedelta(days=1)) & (x <= r.dischtime) for r in a.itertuples())
                 for x in t.charttime]] if len(a) and len(t) else t.iloc[0:0]
        return "not measured" if not len(hit) else "positive" if hit.pos.any() else "negative"

    res = {}
    for arm, g in df_pt.groupby("arm"):
        for s in g.subject_id:
            if arm.startswith("One-route"):
                res[(arm, s)] = status(s, {int(cohort[str(s)]["hadm_id"])})       # the index admission
            elif "MI" in arm and "non-MI" not in arm:
                res[(arm, s)] = status(s, acute_hadm & set(adm[adm.subject_id == s].hadm_id))  # any acute-MI admission
    return res


def main():
    out = ["# Analyses for draft v0.8 (post hoc)", "",
           "Script: `paper2_v08_analyses.py`. Requested by the round-2 review (`paper2/stage3/review_round2_v06.md`, "
           "RM2-2, RM2-4, RM2-8, RM2-10). All analyses were added after every test result below them was known; "
           "they are descriptive. CIs: patient-level cluster bootstrap, 2,000 resamples, every group resampled.", ""]
    df = clinical(clip_table())
    df.to_csv("documentation/v08/patients.csv", index=False)
    names = list(arms())
    main_arms = names[:6] + ["One-route MI", "One-route non-MI"]
    d2 = df.copy()
    d2.loc[d2.arm.str.startswith("One-route MI"), "arm"] = "One-route MI"
    d2.loc[d2.arm.str.startswith("One-route non-MI"), "arm"] = "One-route non-MI"
    out += ["## 1. Patient characteristics", "",
            "One row per patient, from the earliest study among the patient's clips. Inpatient / ICU: the echo "
            "datetime lies within a hospital admission (admissions) / an ICU stay (icustays). Scanner from the DICOM header.", ""]
    out += characteristics(d2, main_arms)
    out += ["", "### One-route cohort by set", ""] + characteristics(df, names[6:])

    # --- 2. acuity, one-route test
    cohort = {r["subject_id"]: r for r in csv.DictReader(open("negative_control/one_route_cohort.csv"))}
    t = load("test")
    info = df[df.arm.str.startswith("One-route") & df.arm.str.endswith("test")].sort_values("t").groupby("subject_id").first()
    pinfo = {f"p{s}": r for s, r in info.iterrows()}
    adm = pd.read_csv(H + "hosp/admissions.csv.gz", usecols=["hadm_id", "admittime"], parse_dates=["admittime"])
    admit = dict(zip(adm.hadm_id, adm.admittime))
    days = {f"p{s}": (pd.Timestamp(cohort[str(s)]["study_datetime"]) - admit[int(cohort[str(s)]["hadm_id"])]).total_seconds() / 86400
            for s in info.index}
    mi, non = clips(t[1]), clips(t[0])
    pts = lambda g: sorted({p for p, _ in g})
    med = float(np.median([days[p] for p in pts(mi) + pts(non)]))
    out += ["", "## 2. Acuity check, one-route test set", "",
            f"Days from admission to echo: index admission of the cohort (`hadm_id`). Median over test patients "
            f"{med:.1f} days (split point for 'early' / 'late'). ICU: echo during an ICU stay.", "",
            "| Group | MI | non-MI |", "|---|---|---|",
            f"| Patients | {len(pts(mi))} | {len(pts(non))} |",
            f"| Echo during an ICU stay, n (%) | {sum(bool(pinfo[p].icu) for p in pts(mi))} ({100 * np.mean([bool(pinfo[p].icu) for p in pts(mi)]):.0f}%) | "
            f"{sum(bool(pinfo[p].icu) for p in pts(non))} ({100 * np.mean([bool(pinfo[p].icu) for p in pts(non)]):.0f}%) |",
            f"| Days from admission to echo, median [IQR] | {q([days[p] for p in pts(mi)], '.1f')} | {q([days[p] for p in pts(non)], '.1f')} |",
            "", "**Confounder alone (patient level): AUROC for MI vs non-MI**", "",
            "| Predictor | Patients (MI / non-MI) | AUROC [95% CI] |", "|---|---|---|",
            one_auc_row("ICU at scan (1/0)", [(p, float(pinfo[p].icu)) for p in pts(mi)], [(p, float(pinfo[p].icu)) for p in pts(non)]),
            one_auc_row("Days from admission (fewer = MI)", [(p, -days[p]) for p in pts(mi)], [(p, -days[p]) for p in pts(non)]),
            "", "**Model within strata (clip level, seed mean ± SD [95% CI])**", "",
            "| Stratum | Patients (MI / non-MI) | Seed-mean AUROC |", "|---|---|---|",
            seed_row("All (primary, for reference)", mi, non)]
    for name, f in (("Echo during an ICU stay", lambda p: bool(pinfo[p].icu)), ("Echo outside the ICU", lambda p: not pinfo[p].icu),
                    (f"Echo <= {med:.1f} days from admission", lambda p: days[p] <= med),
                    (f"Echo > {med:.1f} days from admission", lambda p: days[p] > med)):
        out.append(seed_row(name, [x for x in mi if f(x[0])], [x for x in non if f(x[0])]))

    # --- 3. sex and age
    out += ["", "## 3. One-route model by sex and age (test set, clip level)", "",
            "| Stratum | Patients (MI / non-MI) | Seed-mean AUROC |", "|---|---|---|"]
    for name, f in (("Female", lambda p: pinfo[p].gender == "F"), ("Male", lambda p: pinfo[p].gender == "M"),
                    ("Age < 65", lambda p: pinfo[p].age < 65), ("Age >= 65", lambda p: pinfo[p].age >= 65)):
        out.append(seed_row(name, [x for x in mi if f(x[0])], [x for x in non if f(x[0])]))

    # --- 4. troponin
    pt = df.sort_values("t").groupby(["arm", "subject_id"], as_index=False).first()
    tro = troponin(pt, cohort)
    out += ["", "## 4. Troponin check of MI labels", "",
            "Troponin I (51002, 52642) or T (51003) in MIMIC-IV hosp labevents, from 1 day before admission to discharge. "
            "Positive: flagged abnormal or above the upper reference limit. One-route: the index admission. Original and "
            "same-route MI: any admission with an acute MI code (I21, I22, 410); patients whose only MI code is I23 or I25.2 "
            "have no such admission and count as not measured.", "",
            "| Group | Patients | Positive | Negative | Not measured |", "|---|---|---|---|---|"]
    for arm in ("Original MI", "Same-route MI", "One-route MI", "One-route non-MI"):
        v = [s for (a, _), s in tro.items() if a == arm or a.startswith(arm + ",")]
        c = collections.Counter(v)
        out.append(f"| {arm} | {len(v)} | " + " | ".join(f"{c[k]} ({100 * c[k] / len(v):.0f}%)" for k in ("positive", "negative", "not measured")) + " |")
    trop = {f"p{s}": st for (a, s), st in tro.items() if a.startswith("One-route") and a.endswith("test")}
    out += ["", "**One-route model, test set, by MI troponin status (clip level)**", "",
            "| Comparison | Patients (MI / non-MI) | Seed-mean AUROC |", "|---|---|---|",
            seed_row("All MI vs all non-MI (primary, for reference)", mi, non),
            seed_row("Troponin-positive MI vs all non-MI", [x for x in mi if trop[x[0]] == "positive"], non),
            seed_row("MI without a positive troponin vs all non-MI", [x for x in mi if trop[x[0]] != "positive"], non),
            seed_row("Troponin-positive MI vs non-MI without a positive troponin",
                     [x for x in mi if trop[x[0]] == "positive"], [x for x in non if trop[x[0]] != "positive"])]

    # --- 5. original model, patient-level CI
    lst = {x.split()[0]: int(x.split()[2]) for x in open("mimic_test_list.txt")}
    maps = [preds(f"predictions_test_seeded{s}.csv") for s in SEEDS]
    for m in maps:
        assert set(m) == set(lst), "original predictions do not match mimic_test_list.txt"
    g = {1: [], 0: []}
    for v in sorted(lst):
        g[lst[v]].append((v.split("/")[1].split("_")[0], tuple(m[v] for m in maps)))
    out += ["", "## 5. Original model, internal test set: seed-mean AUROC with patient-level CI", "",
            "| Comparison | Patients (MI / non-MI) | Seed-mean AUROC |", "|---|---|---|",
            seed_row("Clip level (as in Table 4 of the draft)", g[1], g[0]),
            seed_row("Patient level (one mean score per patient)", per_patient(g[1]), per_patient(g[0]))]

    # --- 6. patient characteristics alone, per design
    test_pts = {int(v.split("/")[1].split("_")[0][1:]) for v in lst}
    s70 = df.assign(s=df.scanner == "Vivid S70").groupby(["arm", "subject_id"]).s.mean()
    designs = (("Original internal test: MI vs controls without cardiac codes", "Original MI", "Original controls without cardiac codes", test_pts),
               ("Same-route MI vs same-route without cardiac codes", "Same-route MI", "Same-route without cardiac codes", None),
               ("Same-route MI vs cardiac non-MI (negative-control test)", "Same-route MI", "Cardiac non-MI, negative-control test", None),
               ("One-route test: MI vs non-MI", "One-route MI, test", "One-route non-MI, test", None))
    feats = (("Age (older = MI)", lambda r: r.age), ("Male sex", lambda r: float(r.gender == "M")),
             ("Echo during an admission", lambda r: float(r.inpatient)), ("Echo during an ICU stay", lambda r: float(r.icu)),
             ("Share of clips from Vivid S70", None))
    out += ["", "## 6. Patient characteristics alone as predictors of the class (patient level)", "",
            "AUROC of one characteristic, no model. 0.5 = the classes do not differ on it.", "",
            "| Design | Patients (MI / non-MI) | " + " | ".join(n for n, _ in feats) + " |", "|---|---|" + "---|" * len(feats)]
    for name, a1, a0, keep in designs:
        g1, g0 = pt[pt.arm == a1], pt[pt.arm == a0]
        if keep is not None:
            g1, g0 = g1[g1.subject_id.isin(keep)], g0[g0.subject_id.isin(keep)]
        g1, g0 = g1[g1.age.notna()], g0[g0.age.notna()]
        cells = []
        for fname, f in feats:
            val = (lambda r, a: s70[(a, r.subject_id)]) if f is None else (lambda r, a, f=f: f(r))
            P = [(r.subject_id, val(r, a1)) for r in g1.itertuples()]
            N = [(r.subject_id, val(r, a0)) for r in g0.itertuples()]
            ci = cluster_boot(auc, P, N)
            cells.append(f"{auc(np.array([v for _, v in P]), np.array([v for _, v in N])):.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
        out.append(f"| {name} | {len(g1)} / {len(g0)} | " + " | ".join(cells) + " |")

    # --- 7. does the score add to age? one-route, patient level; logistic models fitted on validation, scored on test
    from sklearn.linear_model import LogisticRegression
    v = load("val")
    age = {f"p{r.subject_id}": r.age for r in pt[pt.arm.str.startswith("One-route")].itertuples()}

    def xy(g):
        rows = [(p, 1, np.mean(s)) for p, s in per_patient(clips(g[1]))] + [(p, 0, np.mean(s)) for p, s in per_patient(clips(g[0]))]
        return rows, np.array([[age[p], s] for p, _, s in rows]), np.array([y for _, y, _ in rows])

    (_, Xv, yv), (rt, Xt, yt) = xy(v), xy(t)
    out += ["", "## 7. Does the model score add to age? One-route, patient level", "",
            "Patient score = mean over clips of the 3-seed mean score. Logistic regressions fitted on the validation "
            "patients, applied unchanged to the test patients.", "",
            "| Predictor | Test AUROC [95% CI] |", "|---|---|"]
    for name, cols in (("Age only", [0]), ("Model score only", [1]), ("Age + model score", [0, 1])):
        m = LogisticRegression(C=1e9).fit(Xv[:, cols], yv)
        pr = m.predict_proba(Xt[:, cols])[:, 1]
        P = [(p, x) for (p, y, _), x in zip(rt, pr) if y == 1]
        N = [(p, x) for (p, y, _), x in zip(rt, pr) if y == 0]
        ci = cluster_boot(auc, P, N)
        out.append(f"| {name} | {auc(np.array([x for _, x in P]), np.array([x for _, x in N])):.3f} [{ci[0]:.3f}, {ci[1]:.3f}] |")
    out.append("")
    out.append(f"Spearman correlation of patient score with age, test: MI {pd.Series(Xt[yt == 1, 1]).corr(pd.Series(Xt[yt == 1, 0]), method='spearman'):.2f}, "
               f"non-MI {pd.Series(Xt[yt == 0, 1]).corr(pd.Series(Xt[yt == 0, 0]), method='spearman'):.2f}.")

    open("documentation/v08_analyses.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
