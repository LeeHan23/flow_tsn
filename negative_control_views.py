"""EchoPrime view check on the downloaded negative-control studies
(paper2/negative_control_plan.md, "View selection").

Same classifier and input as echoprime_view_check.py: first frame,
crop_and_scale to 224, EchoPrime mean/std, no mask_outside_ultrasound.
Also checks every file against PhysioNet's SHA256SUMS; a file that fails
(still downloading, truncated) is not written and is retried next run. Only
studies with every file present are read; already classified files are
skipped, so re-running picks up newly finished studies.

Writes negative_control/views.csv (or the given output CSV):
subject_id,study_id,file,n_frames,top_view,p_top,p_A4C

Run (mimic env): python negative_control_views.py [cohort.csv out.csv]
  e.g. python negative_control_views.py negative_control/training_cohort.csv negative_control/training_views.csv
"""
import csv
import hashlib
import io
import os
import sys

import pydicom
import torch
import torchvision
from pydicom.pixels import pixel_array

ECHOPRIME = "/home/han/Desktop/projects/echoprime_viewcheck/EchoPrime"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ECHOPRIME)
ARGS = [os.path.abspath(a) for a in sys.argv[1:3]]       # before chdir
os.chdir(ECHOPRIME)                                     # utils reads assets/ relative to cwd
from utils import utils  # noqa: E402

DL = "/run/media/han/MEEEE/physionet.org/files/mimic-iv-echo/1.0.1/"
SUMS = "/home/han/Downloads/SHA256SUMS.txt"
COHORT, OUT = ARGS or (f"{HERE}/negative_control/cohort.csv", f"{HERE}/negative_control/views.csv")
FIELDS = ["subject_id", "study_id", "file", "n_frames", "top_view", "p_top", "p_A4C"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([29.110628, 28.076836, 29.096405]).reshape(3, 1, 1)
STD = torch.tensor([47.989223, 46.456997, 47.20083]).reshape(3, 1, 1)


def main():
    cohort = list(csv.DictReader(open(COHORT)))
    want = {r["study_id"] for r in cohort}
    sums = {}
    for line in open(SUMS):
        h, path = line.split(maxsplit=1)
        path = path.strip()
        if path.endswith(".dcm") and path.split("/")[-2][1:] in want:
            sums[path] = h

    done = set()
    if os.path.exists(OUT):
        done = {r["file"] for r in csv.DictReader(open(OUT))}

    vc = torchvision.models.convnext_base()
    vc.classifier[-1] = torch.nn.Linear(vc.classifier[-1].in_features, 11)
    vc.load_state_dict(torch.load(f"{ECHOPRIME}/model_data/weights/view_classifier.pt", map_location="cpu"))
    vc.eval().to(DEV)

    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    n_studies = n_files = n_bad = 0
    for r in cohort:
        rel = f"files/p{r['subject_id'][:2]}/p{r['subject_id']}/s{r['study_id']}"
        files = sorted(p for p in sums if p.startswith(rel + "/"))
        if not all(os.path.exists(DL + p) for p in files):
            continue                                    # download not finished
        todo = [p for p in files if p not in done]
        if not todo:
            continue
        n_studies += 1
        for p in todo:
            data = open(DL + p, "rb").read()
            if hashlib.sha256(data).hexdigest() != sums[p]:
                n_bad += 1
                continue
            row = dict(subject_id=r["subject_id"], study_id=r["study_id"], file=p)
            try:
                ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True)
                row["n_frames"] = int(getattr(ds, "NumberOfFrames", 1) or 1)
                frame0 = pixel_array(io.BytesIO(data), index=0)  # RGB, as ds.pixel_array[0]
                if frame0.ndim == 2:
                    frame0 = frame0[..., None].repeat(3, -1)
                x = (torch.as_tensor(utils.crop_and_scale(frame0), dtype=torch.float).permute(2, 0, 1) - MEAN) / STD
                with torch.no_grad():
                    prob = torch.softmax(vc(x[None].to(DEV)), 1)[0].cpu()
                top = int(prob.argmax())
                row.update(top_view=utils.COARSE_VIEWS[top], p_top=f"{prob[top]:.4f}", p_A4C=f"{prob[2]:.4f}")
            except Exception as e:                      # unreadable despite a good checksum: keep the row, no view
                row["top_view"] = f"ERROR {type(e).__name__}"
            w.writerow(row)
            n_files += 1
        f.flush()
        print(f"s{r['study_id']}: {len(todo)} files", flush=True)
    f.close()

    rows = list(csv.DictReader(open(OUT)))
    a4c = [x for x in rows if x["top_view"] == "A4C"]
    print(f"this run: {n_studies} studies, {n_files} files, {n_bad} failed SHA256 (retry next run)")
    print(f"total: {len({x['study_id'] for x in rows})} studies, {len(rows)} files, "
          f"errors {sum(x['top_view'].startswith('ERROR') for x in rows)}")
    print(f"A4C: {len(a4c)} files ({sum(int(x['n_frames']) > 1 for x in a4c)} multi-frame) "
          f"in {len({x['study_id'] for x in a4c})} studies")


if __name__ == "__main__":
    main()
