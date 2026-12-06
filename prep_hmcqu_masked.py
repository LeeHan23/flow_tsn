"""HMC-QU A4C -> one-cardiac-cycle, LV-wall-masked frames + flow + test list.

External validation input for the frozen MIMIC Flow checkpoints. Only the 109
clips with a ground-truth LV-wall mask are used. Label: MI if any of the 6
segments is MI (same rule as hmcqu_xlsx_labels.txt).

    python prep_hmcqu_masked.py              # -> hmcqu_masked/, hmcqu_masked_ext_test_list.txt
    python prep_hmcqu_masked.py --no-mask    # control: cycle trim only -> hmcqu_cycle/
"""
import argparse
import os
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np
import pandas as pd
import scipy.io

from extract_flow import compute_and_save_flow

ARCHIVE = '/home/han/Desktop/projects/archive'
ROOT = os.path.dirname(os.path.abspath(__file__))


def letterbox(img, size=224):
    # Same as preprocess_mimic.py: pad to square, INTER_AREA down to 224.
    h, w = img.shape[:2]
    m = max(h, w)
    top, left = (m - h) // 2, (m - w) // 2
    img = cv2.copyMakeBorder(img, top, m - h - top, left, m - w - left, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-mask', action='store_true')
    ap.add_argument('--dilate', type=int, default=0, help='dilate mask by N px (native resolution)')
    args = ap.parse_args()
    sub = 'hmcqu_cycle' if args.no_mask else 'hmcqu_masked'

    d = pd.read_excel(os.path.join(ARCHIVE, 'A4C.xlsx'), header=None, skiprows=2)
    d = d[d[9] == 'ü']
    lines, tasks = [], []
    for _, r in d.iterrows():
        raw, name = r[0], r[0].replace(' ', '')
        label = int((r[[1, 2, 3, 4, 5, 6]] == 'MI').any())
        ref, end = int(r[7]), int(r[8])
        mask = scipy.io.loadmat(os.path.join(ARCHIVE, 'LV Ground-truth Segmentation Masks', f'Mask_{raw}.mat'))['predicted']
        assert len(mask) == end - ref + 1, (name, mask.shape, ref, end)

        cap = cv2.VideoCapture(os.path.join(ARCHIVE, 'HMC-QU Echos', f'{raw}.avi'))
        cap.set(cv2.CAP_PROP_POS_FRAMES, ref - 1)
        frames_dir = os.path.join(ROOT, 'mimic_frames', sub, name)
        os.makedirs(frames_dir, exist_ok=True)
        for i, m in enumerate(mask, 1):
            ok, f = cap.read()
            assert ok, (name, ref + i - 1)
            if not args.no_mask:
                m = cv2.resize(m.astype(np.uint8), (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST)
                if args.dilate:
                    m = cv2.dilate(m, np.ones((2 * args.dilate + 1,) * 2, np.uint8))
                f = f * m[..., None]
            cv2.imwrite(os.path.join(frames_dir, f'img_{i:05d}.jpg'), letterbox(f))
        cap.release()
        tasks.append((frames_dir, os.path.join(ROOT, 'mimic_flow', sub, name)))
        lines.append(f'{sub}/{name} {len(mask)} {label}')

    with Pool(max(1, cpu_count() - 2)) as p:
        p.map(compute_and_save_flow, tasks)

    assert len(lines) == 109 and sum(int(l[-1]) for l in lines) == 72, (len(lines),)
    with open(os.path.join(ROOT, f'{sub}_ext_test_list.txt'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f'{len(lines)} clips -> {sub}_ext_test_list.txt')


if __name__ == '__main__':
    main()
