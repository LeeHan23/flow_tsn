"""EchoPrime video-encoder embeddings (512-d) for every clip in the v0.8 P2 probes
(paper2 review round 2, RM2-11). Input as EchoPrime.process_dicoms: frames 0-30, stride 2
(16 frames), crop_and_scale to 224, EchoPrime mean/std, zero padding when < 32 frames;
mask_outside_ultrasound skipped, as in echoprime_view_check.py. Only the 16 needed frames
are decoded.

Writes <MIMIC>/v08_probe/echoprime_emb.npz (clips, emb).
Run from EchoPrime/ (utils reads assets/ relative to cwd):
  python /home/han/Desktop/projects/TL/mimic/echoprime_embed.py
"""
import glob
import os
import sys

import numpy as np
import torch
import torchvision
from pydicom.pixels import iter_pixels

sys.path.insert(0, ".")
from utils import utils  # noqa: E402

MIMIC = "/home/han/Desktop/projects/TL/mimic"
LISTS = ["mimic_train_list.txt", "mimic_val_list.txt", "retrain/train_list.txt", "retrain/val_list.txt",
         "negative_control/same_route_healthy_eval_list.txt"] + [f"one_route/{s}_list.txt" for s in ("train", "val", "test")]
MEAN = torch.tensor([29.110628, 28.076836, 29.096405]).reshape(3, 1, 1, 1)
STD = torch.tensor([47.989223, 46.456997, 47.20083]).reshape(3, 1, 1, 1)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dcm(v):
    cls, stem = v.split("/")
    f = f"{MIMIC}/{cls}/{stem}.dcm"
    return f if os.path.exists(f) else f"{MIMIC}/negative_control/{cls}_dcm/{stem}.dcm"


class Clips(torch.utils.data.Dataset):
    def __init__(self, clips):
        self.clips = clips

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        v, n = self.clips[i]
        fr = [utils.crop_and_scale(f) for f in iter_pixels(dcm(v), indices=list(range(0, min(32, n), 2)))]
        x = (torch.as_tensor(np.stack(fr), dtype=torch.float).permute(3, 0, 1, 2) - MEAN) / STD
        return torch.cat([x, torch.zeros(3, 16 - x.shape[1], 224, 224)], 1)


def main():
    clips = {}
    for lf in LISTS:
        for line in open(f"{MIMIC}/{lf}"):
            v, n = line.split()[:2]
            clips[v] = int(n)
    clips = sorted(clips.items())
    enc = torchvision.models.video.mvit_v2_s()
    enc.head[-1] = torch.nn.Linear(enc.head[-1].in_features, 512)
    enc.load_state_dict(torch.load("model_data/weights/echo_prime_encoder.pt", map_location="cpu"))
    enc.eval().to(DEV)
    dl = torch.utils.data.DataLoader(Clips(clips), batch_size=16, num_workers=8)
    out = []
    with torch.no_grad():
        for i, x in enumerate(dl):
            out.append(enc(x.to(DEV)).cpu().numpy())
            if i % 50 == 0:
                print(f"{i * 16}/{len(clips)}", flush=True)
    os.makedirs(f"{MIMIC}/v08_probe", exist_ok=True)
    np.savez(f"{MIMIC}/v08_probe/echoprime_emb.npz", clips=np.array([v for v, _ in clips]), emb=np.concatenate(out))
    print(f"{len(clips)} clips -> v08_probe/echoprime_emb.npz")


if __name__ == "__main__":
    main()
