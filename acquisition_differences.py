"""E5c (documentation/TRANSFER_EXPERIMENTS_PLAN.md): acquisition differences between the
MIMIC-IV-ECHO A4C clips used for training and the HMC-QU A4C clips used for transfer.
Flow is measured in px/frame, so frame rate and native resolution change the flow
magnitude the same heart motion produces; this table puts numbers on that.

Reads headers only (pydicom stop_before_pixels; OpenCV container metadata).
    python acquisition_differences.py   # -> documentation/acquisition_differences.csv
"""
import glob
import os
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import pydicom

ROOT = os.path.dirname(os.path.abspath(__file__))
HMCQU = '/home/han/Desktop/projects/archive/HMC-QU Echos'


def dicom_rows():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'a4c_MI', '*.dcm')) + glob.glob(os.path.join(ROOT, 'a4c_Normal', '*.dcm'))):
        d = pydicom.dcmread(f, stop_before_pixels=True)
        ft = getattr(d, 'FrameTime', None)  # ms per frame
        fps = 1000 / float(ft) if ft else getattr(d, 'CineRate', None) or getattr(d, 'RecommendedDisplayFrameRate', None)
        rows.append(dict(dataset='MIMIC-IV-ECHO', fps=float(fps) if fps else np.nan,
                         width=int(d.Columns), height=int(d.Rows), frames=int(getattr(d, 'NumberOfFrames', 1)),
                         vendor=f"{getattr(d, 'Manufacturer', '?')} {getattr(d, 'ManufacturerModelName', '')}".strip()))
    return rows


def avi_rows():
    rows = []
    for f in sorted(glob.glob(os.path.join(HMCQU, '*.avi'))):
        if os.path.basename(f).startswith('._'):  # macOS resource forks, not videos
            continue
        c = cv2.VideoCapture(f)
        rows.append(dict(dataset='HMC-QU', fps=c.get(cv2.CAP_PROP_FPS), width=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         height=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)), frames=int(c.get(cv2.CAP_PROP_FRAME_COUNT)),
                         vendor='not in AVI container'))
        c.release()
    return rows


def summary(df):
    out = []
    for name, g in df.groupby('dataset', sort=False):
        q = lambda s: f'{s.median():.1f} [{s.quantile(.25):.1f}, {s.quantile(.75):.1f}] (range {s.min():.1f}–{s.max():.1f})'
        res = Counter(f'{w}×{h}' for w, h in zip(g.width, g.height)).most_common(3)
        out.append(dict(dataset=name, clips=len(g), fps_median_IQR_range=q(g.fps.dropna()),
                        fps_missing=int(g.fps.isna().sum()), frames_median_IQR_range=q(g.frames),
                        duration_s_median=f'{(g.frames / g.fps).median():.2f}',
                        top_resolutions='; '.join(f'{r} (n={n})' for r, n in res),
                        top_vendors='; '.join(f'{v} (n={n})' for v, n in Counter(g.vendor).most_common(3))))
    return pd.DataFrame(out)


def main():
    df = pd.DataFrame(dicom_rows() + avi_rows())
    s = summary(df)
    print(s.T.to_string(header=False))
    s.to_csv(os.path.join(ROOT, 'documentation', 'acquisition_differences.csv'), index=False)


if __name__ == '__main__':
    main()
