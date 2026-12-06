"""EchoPrime view classifier (11 coarse views) on a TSN list file's clips.
Same input as EchoPrime.get_views (first frame, crop_and_scale to 224,
EchoPrime mean/std) except mask_outside_ultrasound is skipped: on these GE
DICOMs it turns A4C frames into Doppler/SSN predictions (check_suffix.py).
Writes <out>.csv: video_path,label,top_view,p_top,p_A4C.

Run from EchoPrime/: python ../classify_clips.py <list_file> <out.csv>
"""
import csv
import sys

import pydicom
import torch
import torchvision

sys.path.insert(0, ".")
from utils import utils  # noqa: E402

MIMIC = "/home/han/Desktop/projects/TL/mimic"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([29.110628, 28.076836, 29.096405]).reshape(3, 1, 1)
STD = torch.tensor([47.989223, 46.456997, 47.20083]).reshape(3, 1, 1)

vc = torchvision.models.convnext_base()
vc.classifier[-1] = torch.nn.Linear(vc.classifier[-1].in_features, 11)
vc.load_state_dict(torch.load("model_data/weights/view_classifier.pt", map_location="cpu"))
vc.eval().to(DEV)

out = []
for line in open(sys.argv[1]):
    rel, _, label = line.split()[:3]
    frame0 = pydicom.dcmread(f"{MIMIC}/{rel}.dcm").pixel_array[0]  # pydicom 3: RGB
    x = (torch.as_tensor(utils.crop_and_scale(frame0), dtype=torch.float).permute(2, 0, 1) - MEAN) / STD
    with torch.no_grad():
        p = torch.softmax(vc(x[None].to(DEV)), 1)[0].cpu()
    top = int(p.argmax())
    out.append(dict(video_path=rel, label=label, top_view=utils.COARSE_VIEWS[top],
                    p_top=f"{p[top]:.4f}", p_A4C=f"{p[2]:.4f}"))

with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(f"{len(out)} clips -> {sys.argv[2]}")
