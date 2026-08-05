"""Grad-CAM for the Flow TSN_HMCQU model, for one TP/TN/FP/FN example each,
picked from a predictions CSV (see analyze_predictions.py) at the Youden's-J
optimal threshold. Inference-only, no retraining.

Hooks base_model.layer4 (the last conv block, before global avgpool) since
TSN_HMCQU.forward() runs each of the num_segments frames through the backbone
independently, as a genuine per-segment spatial feature map, before any
segment-averaging/consensus. Overlaid on the paired RGB frame (flow x/y
grayscale alone isn't visually interpretable in a figure), even though the
model itself only ever sees flow.

Usage: mamba run -n mimic python3 grad_cam.py predictions_test_myrun_flow_es.csv \
           check_point/myrun_flow_es_flow_model_best.pth.tar
"""
import sys
import csv
import numpy as np
import torch
import torchvision
from PIL import Image
import matplotlib.pyplot as plt

from dataset import TSNDataSet, VideoRecord
from models import TSN_HMCQU
from transforms import GroupScale, GroupCenterCrop, Stack, ToTorchFormatTensor, GroupNormalize

NUM_SEGMENTS = 5
THRESHOLD = 0.7685  # Youden's-J optimal threshold reported in REPORT.md
FLOW_ROOT = 'mimic_flow'
RGB_ROOT = 'mimic_frames'


def pick_examples(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    picks = {}
    for row in rows:
        label, score = int(row['label']), float(row['score'])
        pred = int(score >= THRESHOLD)
        kind = {(1, 1): 'TP', (0, 0): 'TN', (0, 1): 'FP', (1, 0): 'FN'}[(label, pred)]
        # keep the most confident example of each kind
        conf = abs(score - THRESHOLD)
        if kind not in picks or conf > picks[kind][1]:
            picks[kind] = (row['video_path'], conf, score)
    return picks


def load_model(ckpt_path):
    model = TSN_HMCQU(1, NUM_SEGMENTS, 'Flow', base_model='resnet101',
                       consensus_type='avg', dropout=0.5, partial_bn=False)
    state_dict = torch.load(ckpt_path, map_location='cpu')['state_dict']
    state_dict = {k.replace('module.', '', 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model


def build_dataset(model):
    normalize = GroupNormalize(model.input_mean, model.input_std)
    transform = torchvision.transforms.Compose([
        GroupScale(int(model.crop_size)),
        GroupCenterCrop(model.crop_size),
        Stack(roll=False),
        ToTorchFormatTensor(div=True),
        normalize,
    ])
    return TSNDataSet(FLOW_ROOT, 'mimic_test_list.txt', num_segments=NUM_SEGMENTS,
                       new_length=5, modality='Flow', image_tmpl='flow_{}_{:05d}.jpg',
                       random_shift=False, transform=transform)


def grad_cam_for_video(model, dataset, video_path):
    idx = next(i for i, r in enumerate(dataset.video_list) if r.path == video_path)
    record = dataset.video_list[idx]
    seg_indices = dataset._get_val_indices(record)  # start frame of each segment

    tensor, _ = dataset[idx]
    input_var = tensor.unsqueeze(0)
    input_var.requires_grad_(False)

    activations, gradients = {}, {}

    def fwd_hook(_, __, out):
        activations['value'] = out

    def bwd_hook(_, grad_in, grad_out):
        gradients['value'] = grad_out[0]

    h1 = model.base_model.layer4.register_forward_hook(fwd_hook)
    h2 = model.base_model.layer4.register_full_backward_hook(bwd_hook)

    output = model(input_var)  # shape (1, 1) -- single logit
    model.zero_grad()
    output.sum().backward()

    h1.remove()
    h2.remove()

    act = activations['value']       # (num_segments, C, h, w)
    grad = gradients['value']        # (num_segments, C, h, w)
    weights = grad.mean(dim=(2, 3))  # (num_segments, C)
    cams = torch.relu((weights.unsqueeze(-1).unsqueeze(-1) * act).sum(dim=1))  # (num_segments, h, w)

    cams_np = cams.detach().numpy()
    cams_np = [(c - c.min()) / (c.max() - c.min() + 1e-8) for c in cams_np]

    rgb_frames = []
    for p in seg_indices:
        img = Image.open('{}/{}/img_{:05d}.jpg'.format(RGB_ROOT, video_path, int(p))).convert('RGB')
        rgb_frames.append(img.resize((model.crop_size, model.crop_size)))

    score = torch.sigmoid(output).item()
    return rgb_frames, cams_np, score


def save_figure(kind, video_path, rgb_frames, cams, score, out_path):
    fig, axes = plt.subplots(1, NUM_SEGMENTS, figsize=(3 * NUM_SEGMENTS, 3.3))
    for i, ax in enumerate(axes):
        cam_resized = np.array(Image.fromarray((cams[i] * 255).astype(np.uint8)).resize(rgb_frames[i].size))
        ax.imshow(rgb_frames[i])
        ax.imshow(cam_resized, cmap='jet', alpha=0.45)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'seg {i}')
    fig.suptitle(f'{kind}: {video_path}  (score={score:.3f}, thresh={THRESHOLD})')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f'Saved {out_path}')


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    csv_path, ckpt_path = sys.argv[1], sys.argv[2]

    picks = pick_examples(csv_path)
    print('Selected examples:', {k: v[0] for k, v in picks.items()})

    model = load_model(ckpt_path)
    dataset = build_dataset(model)

    for kind, (video_path, _, _) in picks.items():
        rgb_frames, cams, score = grad_cam_for_video(model, dataset, video_path)
        save_figure(kind, video_path, rgb_frames, cams, score,
                    f'documentation/gradcam_{kind}.png')


if __name__ == '__main__':
    main()
