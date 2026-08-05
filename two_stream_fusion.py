"""Two-stream RGB+Flow fusion: dataset/model building blocks, plus a full
training loop mirroring main_tsn.py (differential LR, checkpointing, early
stopping, --test-list evaluation with leak-free threshold selection).

Rationale for revisiting fusion now (2026-07-25, see documentation/REPORT.md):
RGB alone was believed to carry no signal (Runs 1-2, and Run 6's
frozen-backbone + full-length differential-LR attempts, all ~0.50 AUC) --
but that collapse turned out to be an LR-magnitude problem, not a signal
problem. RGB trained at a 100x lower LR (backbone 1e-6, head 1e-5) reaches
~0.84 test AUC (3 seeds). With both streams now independently informative,
fusing them is worth trying -- Flow alone still leads (~0.87), so the
interesting question is whether fusion beats Flow alone, not just RGB alone.

Contents:
    TSNDataSetFusion  -- loads paired, time-aligned RGB + Flow tensors for
                         the same video, for the same list-file format
                         already used everywhere else in this project.
    TSN_TwoStream     -- reuses two full TSN_HMCQU instances (imported from
                         models.py) purely as per-segment feature extractors,
                         concatenates their pooled features, and adds a small
                         fusion head + the existing ConsensusModule.
    build_dataloaders -- constructs correctly-configured train/val/test
                         TSNDataSetFusion + DataLoader triples, mirroring how
                         main_tsn.py builds its single-modality loaders.
    train_one_epoch, validate, save_checkpoint, main -- the training loop
                         itself; run this file directly to train (see the
                         argparse block at the bottom for all flags).
"""
import argparse
import os
import random
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.utils.data as data
import torchvision
from numpy.random import randint
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve

from dataset import VideoRecord
from models import TSN_HMCQU
from ops.basic_ops import ConsensusModule
from transforms import (GroupScale, GroupCenterCrop, Stack, ToTorchFormatTensor,
                         GroupNormalize)

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


class TSNDataSetFusion(data.Dataset):
    """Loads both RGB and Flow for the same video, aligned to the same
    per-segment start frame.

    TSNDataSet (dataset.py) picks segment start offsets using its own
    modality's `new_length` (1 for RGB, 5 for Flow) -- pairing two
    independent TSNDataSet instances for the same video would therefore pick
    slightly different frame offsets per modality (RGB's offset formula
    isn't the same as Flow's), silently misaligning the two streams in time.
    This class computes ONE set of offsets per video, sized against Flow's
    new_length (the more restrictive stream, since it needs 5 consecutive
    frames per segment vs. RGB's single frame), and loads both modalities
    from that same starting index -- keeping segment t's RGB frame and
    segment t's Flow frames genuinely describing the same moment.
    """

    def __init__(self, rgb_root, flow_root, list_file, num_segments=5,
                 flow_length=5, rgb_transform=None, flow_transform=None,
                 random_shift=True, flow_image_tmpl='flow_{}_{:05d}.jpg'):
        self.rgb_root = rgb_root
        self.flow_root = flow_root
        self.list_file = list_file
        self.num_segments = num_segments
        self.flow_length = flow_length
        self.rgb_transform = rgb_transform
        self.flow_transform = flow_transform
        self.random_shift = random_shift
        self.flow_image_tmpl = flow_image_tmpl
        self._parse_list()

    def _parse_list(self):
        self.video_list = [VideoRecord(x.strip().split(' ')) for x in open(self.list_file)]

    def _segment_offsets(self, record):
        """Mirrors TSNDataSet._sample_indices / _get_val_indices exactly,
        but with Flow's new_length as the single shared constraint for both
        streams."""
        n = record.num_frames - self.flow_length + 1
        if self.random_shift:
            average_duration = n // self.num_segments
            if average_duration > 0:
                offsets = np.multiply(list(range(self.num_segments)), average_duration) + \
                    randint(average_duration, size=self.num_segments)
            elif record.num_frames > self.num_segments:
                offsets = np.sort(randint(max(n, 1), size=self.num_segments))
            else:
                offsets = np.zeros((self.num_segments,), dtype=int)
        else:
            if record.num_frames > self.num_segments + self.flow_length - 1:
                tick = n / float(self.num_segments)
                offsets = np.array([int(tick / 2.0 + tick * x) for x in range(self.num_segments)])
            else:
                offsets = np.zeros((self.num_segments,), dtype=int)
        return offsets + 1

    def _load_rgb(self, directory, p):
        return [Image.open(os.path.join(
            self.rgb_root, directory, 'img_{:05d}.jpg'.format(p))).convert('RGB')]

    def _load_flow_frame(self, directory, idx):
        try:
            x_img = Image.open(os.path.join(
                self.flow_root, directory, self.flow_image_tmpl.format('x', idx))).convert('L')
            y_img = Image.open(os.path.join(
                self.flow_root, directory, self.flow_image_tmpl.format('y', idx))).convert('L')
        except FileNotFoundError:
            # Flow has one fewer frame than the raw video; duplicate the
            # previous frame at the boundary (same fallback as dataset.py).
            fallback = max(1, idx - 1)
            x_img = Image.open(os.path.join(
                self.flow_root, directory, self.flow_image_tmpl.format('x', fallback))).convert('L')
            y_img = Image.open(os.path.join(
                self.flow_root, directory, self.flow_image_tmpl.format('y', fallback))).convert('L')
        return [x_img, y_img]

    def __getitem__(self, index):
        record = self.video_list[index]
        offsets = self._segment_offsets(record)

        rgb_images, flow_images = [], []
        for seg_ind in offsets:
            p = int(seg_ind)
            rgb_images.extend(self._load_rgb(record.path, p))
            for _ in range(self.flow_length):
                flow_images.extend(self._load_flow_frame(record.path, p))
                if p < record.num_frames:
                    p += 1

        rgb_tensor = self.rgb_transform(rgb_images) if self.rgb_transform else rgb_images
        flow_tensor = self.flow_transform(flow_images) if self.flow_transform else flow_images
        return rgb_tensor, flow_tensor, record.label

    def __len__(self):
        return len(self.video_list)


class TSN_TwoStream(nn.Module):
    """RGB+Flow fusion model: two full TSN_HMCQU instances used purely as
    per-segment feature extractors (`return_features=True`, an existing
    forward() parameter -- see models.py), fused by concatenation + a small
    head, then averaged over segments by the existing ConsensusModule.

    Each stream keeps its own dropout/new_fc head (dropout=0.5, matching
    TSN_HMCQU's single-modality defaults) even though that head's output is
    never used -- return_features=True returns the pooled backbone feature
    *before* new_fc runs, so new_fc's weights simply go unused here. Left in
    place rather than special-cased to keep TSN_HMCQU's construction path
    (backbone prep, flow-channel inflation, partial-BN freezing) identical
    to the single-modality case, which is the whole point of reusing it.
    """

    def __init__(self, num_segments, base_model='resnet101', consensus_type='avg',
                 partial_bn=True):
        super().__init__()
        self.num_segments = num_segments

        self.rgb_stream = TSN_HMCQU(1, num_segments, 'RGB', base_model=base_model,
                                     consensus_type=consensus_type, dropout=0.5,
                                     partial_bn=partial_bn)
        self.flow_stream = TSN_HMCQU(1, num_segments, 'Flow', base_model=base_model,
                                      consensus_type=consensus_type, dropout=0.5,
                                      partial_bn=partial_bn)

        feature_dim = self.rgb_stream.new_fc[0].in_features  # 2048 for resnet101
        fused_dim = feature_dim * 2
        self.fusion_head = nn.Sequential(
            nn.Linear(fused_dim, int(fused_dim * 0.25)),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(int(fused_dim * 0.25), int(fused_dim * 0.125)),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(int(fused_dim * 0.125), 1),
        )
        self.consensus = ConsensusModule(consensus_type)

    def get_augmentation(self):
        """Returns a dict, not a single transform -- each stream needs its
        own TSN-standard augmentation (Flow's flip additionally negates the
        x-channel; see ARCHITECTURE.md)."""
        return {'rgb': self.rgb_stream.get_augmentation(),
                'flow': self.flow_stream.get_augmentation()}

    def partialBN(self, enable):
        self.rgb_stream.partialBN(enable)
        self.flow_stream.partialBN(enable)
        # nn.Module.train() recurses into child modules automatically and
        # calls each child's own overridden train(), which re-applies partial
        # BN freezing (see TSN_HMCQU.train()) -- no train() override needed here.

    def forward(self, rgb_input, flow_input):
        rgb_feat = self.rgb_stream(rgb_input, return_features=True)    # (B*S, 2048)
        flow_feat = self.flow_stream(flow_input, return_features=True)  # (B*S, 2048)

        fused = torch.cat([rgb_feat, flow_feat], dim=1)           # (B*S, 4096)
        out = self.fusion_head(fused)                             # (B*S, 1)
        out = out.view((-1, self.num_segments) + out.size()[1:])  # (B, S, 1)
        out = self.consensus(out)                                 # (B, 1, 1)
        return out.squeeze(1)


def build_dataloaders(train_list, val_list, rgb_root, flow_root, model,
                       num_segments=5, flow_length=5, batch_size=8, workers=0,
                       test_list=None):
    """Mirrors how main_tsn.py builds its single-modality loaders, but for
    TSNDataSetFusion / TSN_TwoStream. `model` should be a TSN_TwoStream
    instance (its two streams carry their own crop_size/input_mean/input_std,
    already correct per-modality). Returns (train_loader, val_loader,
    test_loader) -- test_loader is None if test_list is None."""
    rgb_aug = model.rgb_stream.get_augmentation()
    flow_aug = model.flow_stream.get_augmentation()
    crop_size = model.rgb_stream.crop_size  # same for both streams (both resnet101, 224)

    rgb_normalize = GroupNormalize(model.rgb_stream.input_mean, model.rgb_stream.input_std)
    flow_normalize = GroupNormalize(model.flow_stream.input_mean, model.flow_stream.input_std)

    # Flatten each stream's Compose (from get_augmentation()) into one Compose
    # list, same pattern main_tsn.py uses -- not nesting, so `.transforms` on
    # the result stays a flat, inspectable list.
    rgb_train_transform = torchvision.transforms.Compose(
        list(rgb_aug.transforms) + [Stack(roll=False), ToTorchFormatTensor(div=True), rgb_normalize])
    flow_train_transform = torchvision.transforms.Compose(
        list(flow_aug.transforms) + [Stack(roll=False), ToTorchFormatTensor(div=True), flow_normalize])
    rgb_eval_transform = torchvision.transforms.Compose([
        GroupScale(int(crop_size)), GroupCenterCrop(crop_size),
        Stack(roll=False), ToTorchFormatTensor(div=True), rgb_normalize])
    flow_eval_transform = torchvision.transforms.Compose([
        GroupScale(int(crop_size)), GroupCenterCrop(crop_size),
        Stack(roll=False), ToTorchFormatTensor(div=True), flow_normalize])

    train_set = TSNDataSetFusion(rgb_root, flow_root, train_list, num_segments=num_segments,
                                  flow_length=flow_length, rgb_transform=rgb_train_transform,
                                  flow_transform=flow_train_transform, random_shift=True)
    val_set = TSNDataSetFusion(rgb_root, flow_root, val_list, num_segments=num_segments,
                                flow_length=flow_length, rgb_transform=rgb_eval_transform,
                                flow_transform=flow_eval_transform, random_shift=False)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)

    test_loader = None
    if test_list:
        test_set = TSNDataSetFusion(rgb_root, flow_root, test_list, num_segments=num_segments,
                                     flow_length=flow_length, rgb_transform=rgb_eval_transform,
                                     flow_transform=flow_eval_transform, random_shift=False)
        test_loader = torch.utils.data.DataLoader(
            test_set, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)

    return train_loader, val_loader, test_loader


class AverageMeter(object):
    """Same as main_tsn.py's AverageMeter -- tracks running mean of a scalar."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def build_weighted_sampler(train_list):
    """Same class-balancing approach as main_tsn.py's main(): inverse-frequency
    WeightedRandomSampler built from the label in each list-file line."""
    labels = []
    with open(train_list) as f:
        for line in f:
            parts = line.strip().split(' ')
            if len(parts) >= 3:
                labels.append(int(parts[-1]))
    labels = np.array(labels)
    class_counts = np.array([len(np.where(labels == c)[0]) for c in np.unique(labels)])
    weight = 1. / class_counts
    sample_weight = torch.from_numpy(np.array([weight[t] for t in labels])).double()
    print(f"WeightedRandomSampler enabled. Class counts: {class_counts}")
    return torch.utils.data.sampler.WeightedRandomSampler(sample_weight, len(sample_weight))


def train_one_epoch(train_loader, model, criterion, optimizer, epoch, args):
    batch_time, data_time, losses, acc_meter = AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter()
    # partialBN() just sets a flag each stream's overridden train() reads --
    # must be set before calling model.train() (which cascades into both
    # streams' train() and applies BN-freezing based on that flag), not after.
    model.module.partialBN(not args.no_partialbn)
    model.train()

    optimizer.zero_grad()
    accumulation_steps = max(1, 16 // args.batch_size)  # effective batch size 16, same as main_tsn.py

    end = time.time()
    for i, (rgb_input, flow_input, target) in enumerate(train_loader):
        data_time.update(time.time() - end)
        target = target.cuda()

        output = model(rgb_input, flow_input)
        loss = criterion(output, target.view(-1, 1).float())

        predicted = (torch.sigmoid(output.data) > 0.5).float()
        correct = predicted.eq(target.view(-1, 1).float()).sum().item()
        acc_meter.update(100.0 * correct / target.size(0), target.size(0))
        losses.update(loss.item(), target.size(0))

        (loss / accumulation_steps).backward()
        if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
            optimizer.step()
            optimizer.zero_grad()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            print(f'Epoch: [{epoch}][{i}/{len(train_loader)}]\t'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Acc {acc_meter.val:.3f} ({acc_meter.avg:.3f})')


def validate(loader, model, criterion, args, split_name='Validation', fixed_threshold=None):
    """Mirrors main_tsn.py's validate(): computes AUC, picks a decision
    threshold via Youden's J, and reports accuracy/sensitivity/specificity/F1
    at both the default 0.5 threshold and the chosen one.

    fixed_threshold: when given (i.e. evaluating Test), this threshold is used
    instead of recomputing Youden's J on this split's own scores -- tuning the
    threshold on the test set's own ROC curve is test-set leakage (see the
    matching fix in main_tsn.py's validate()). Pass the threshold selected on
    Validation instead.
    """
    model.eval()
    losses, acc_meter = AverageMeter(), AverageMeter()
    all_target, all_scores = [], []

    with torch.no_grad():
        for i, (rgb_input, flow_input, target) in enumerate(loader):
            target = target.cuda()
            output = model(rgb_input, flow_input)
            loss = criterion(output.float(), target.view(-1, 1).float())

            scores = torch.sigmoid(output).cpu().numpy().flatten()
            predicted = (scores > 0.5).astype(float)
            correct = (predicted == target.view(-1).cpu().numpy()).sum()
            acc_meter.update(100.0 * correct / target.size(0), target.size(0))
            losses.update(loss.item(), target.size(0))

            all_target.extend(target.view(-1).cpu().numpy().tolist())
            all_scores.extend(scores.tolist())

            if i % args.print_freq == 0:
                print(f'{split_name}: [{i}/{len(loader)}]\tLoss {losses.val:.4f} ({losses.avg:.4f})\t'
                      f'Acc {acc_meter.val:.3f} ({acc_meter.avg:.3f})')

    print(f'{split_name} Results: Acc {acc_meter.avg:.3f} Loss {losses.avg:.5f}')

    all_target = np.array(all_target)
    all_scores = np.array(all_scores)

    if split_name == 'Test' and getattr(args, 'test_list', ''):
        with open(args.test_list) as f:
            video_paths = [line.split()[0] for line in f if line.strip()]
        dump_path = f'predictions_test_{args.snapshot_pref}.csv'
        with open(dump_path, 'w') as f:
            f.write('video_path,label,score\n')
            for path, label, score in zip(video_paths, all_target, all_scores):
                f.write(f'{path},{int(label)},{float(score)}\n')
        print(f'Saved {len(video_paths)} raw predictions to {dump_path}')

    if len(np.unique(all_target)) > 1:
        auc_metric = roc_auc_score(all_target, all_scores)
        fpr, tpr, thresholds = roc_curve(all_target, all_scores)
        youden_threshold = thresholds[np.argmax(tpr - fpr)]
        best_threshold = fixed_threshold if fixed_threshold is not None else youden_threshold
        if fixed_threshold is not None:
            print(f'Using fixed threshold {fixed_threshold:.4f} (selected on Validation) instead of '
                  f"this split's own Youden's J threshold ({youden_threshold:.4f}).")

        plt.figure(figsize=(8, 8))
        plt.plot(fpr, tpr, color='#9b59b6', lw=3, label='ROC Curve (AUC = %0.4f)' % auc_metric)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
        used_idx = int(np.argmin(np.abs(thresholds - best_threshold)))
        plt.scatter(fpr[used_idx], tpr[used_idx], s=150, color='#e74c3c', zorder=5,
                    label=f'Threshold used ({best_threshold:.4f})')
        plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
        plt.title(f'Fusion {split_name} ROC Curve'); plt.legend(loc='lower right')
        plt.tight_layout()
        roc_filename = 'real_roc_curve.png' if split_name == 'Validation' \
            else f'real_roc_curve_test_{args.snapshot_pref}.png'
        plt.savefig(roc_filename, dpi=300)
        plt.close()
        print(f'Saved ROC curve to {roc_filename}')
    else:
        auc_metric = float('nan')
        best_threshold = fixed_threshold if fixed_threshold is not None else 0.5

    def _report(threshold, label):
        preds = (all_scores >= threshold).astype(int)
        cm = confusion_matrix(all_target, preds)
        tn, fp, fn, tp = cm.ravel()
        acc = (tp + tn) / (tp + tn + fp + fn)
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = f1_score(all_target, preds)
        print(f'{label} ({threshold:.4f}): Acc {acc:.4f}  Sens {sens:.4f}  Spec {spec:.4f}  F1 {f1:.4f}')
        print(cm)

    print('\n' + '=' * 50)
    print(f'{split_name.upper()} EVALUATION METRICS (AUC: {auc_metric:.4f})')
    print('=' * 50)
    _report(0.5, 'Default Threshold')
    print('-' * 50)
    _report(best_threshold, 'Optimal Threshold')
    print('=' * 50 + '\n')

    return acc_meter.avg, auc_metric, best_threshold, losses.avg


def save_checkpoint(state, is_best, args):
    os.makedirs('check_point', exist_ok=True)
    filename = f"check_point/{args.snapshot_pref}_fusion_epoch_{state['epoch']}_checkpoint.pth.tar"
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, f"check_point/{args.snapshot_pref}_fusion_model_best.pth.tar")


def build_argparser():
    p = argparse.ArgumentParser(description='RGB+Flow two-stream TSN fusion training')
    p.add_argument('--train-list', default=os.path.join(_PROJECT_ROOT, 'mimic_train_list.txt'))
    p.add_argument('--val-list', default=os.path.join(_PROJECT_ROOT, 'mimic_val_list.txt'))
    p.add_argument('--test-list', default='')
    p.add_argument('--rgb-root', default=os.path.join(_PROJECT_ROOT, 'mimic_frames'))
    p.add_argument('--flow-root', default=os.path.join(_PROJECT_ROOT, 'mimic_flow'))
    p.add_argument('--arch', default='resnet101')
    p.add_argument('--num_segments', type=int, default=5)
    p.add_argument('--consensus_type', default='avg')
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--no_partialbn', action='store_true', default=False)
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('-b', '--batch-size', type=int, default=8)
    p.add_argument('-j', '--workers', type=int, default=0)
    # Differential LR per param group. Defaults are the empirically-proven
    # per-stream magnitudes from single-modality training (see
    # documentation/REPORT.md): RGB only trains with a backbone LR two orders
    # of magnitude below Flow's -- Runs 1-2/6 collapsed at Flow's LR scale.
    # The fusion head is new/untrained, so it gets its own (higher) LR.
    p.add_argument('--rgb-backbone-lr', type=float, default=1e-6)
    p.add_argument('--flow-backbone-lr', type=float, default=1e-4)
    p.add_argument('--head-lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--print-freq', type=int, default=20)
    p.add_argument('--eval-freq', type=int, default=5)
    p.add_argument('--early-stop-patience', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--snapshot_pref', default='fusion')
    p.add_argument('--resume', default='')
    p.add_argument('--evaluate', action='store_true', default=False)
    return p


def main():
    args = build_argparser().parse_args()

    print(f'=> using random seed {args.seed}')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    cudnn.benchmark = True

    model = TSN_TwoStream(args.num_segments, base_model=args.arch,
                           consensus_type=args.consensus_type, partial_bn=not args.no_partialbn)
    model = torch.nn.DataParallel(model).cuda()

    best_val_loss = float('inf')
    start_epoch = 0
    checkpoint = None
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"=> loading checkpoint '{args.resume}'")
            checkpoint = torch.load(args.resume)
            start_epoch = checkpoint['epoch']
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            model.load_state_dict(checkpoint['state_dict'])
            print(f"=> loaded checkpoint '{args.resume}' (epoch {checkpoint['epoch']})")
        else:
            print(f"=> no checkpoint found at '{args.resume}'")

    sampler = build_weighted_sampler(args.train_list)
    train_loader, val_loader, test_loader = build_dataloaders(
        args.train_list, args.val_list, args.rgb_root, args.flow_root, model.module,
        num_segments=args.num_segments, batch_size=args.batch_size, workers=args.workers,
        test_list=args.test_list or None)
    # Swap in the weighted sampler (build_dataloaders() defaults to
    # shuffle=True for train, matching main_tsn.py's imbalanced-data handling)
    train_loader = torch.utils.data.DataLoader(
        train_loader.dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.workers, pin_memory=True)

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0]).cuda()).cuda()

    rgb_backbone = list(model.module.rgb_stream.base_model.parameters())
    flow_backbone = list(model.module.flow_stream.base_model.parameters())
    head_params = list(model.module.fusion_head.parameters())
    print(f'--- Differential LR: rgb backbone {args.rgb_backbone_lr:.2e}, '
          f'flow backbone {args.flow_backbone_lr:.2e}, fusion head {args.head_lr:.2e} ---')
    optimizer = torch.optim.Adam([
        {'params': rgb_backbone, 'lr': args.rgb_backbone_lr},
        {'params': flow_backbone, 'lr': args.flow_backbone_lr},
        {'params': head_params, 'lr': args.head_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    if checkpoint is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
    for _ in range(start_epoch):
        scheduler.step()

    if args.evaluate:
        if test_loader is not None:
            # Select threshold on Validation, apply unchanged to Test (see
            # validate()'s docstring for why this must not be test-derived).
            _, _, val_threshold, _ = validate(val_loader, model, criterion, args)
            validate(test_loader, model, criterion, args, split_name='Test',
                     fixed_threshold=val_threshold)
        else:
            validate(val_loader, model, criterion, args)
        return

    epochs_no_improve = 0
    for epoch in range(start_epoch, args.epochs):
        train_one_epoch(train_loader, model, criterion, optimizer, epoch, args)
        scheduler.step()

        if (epoch + 1) % args.eval_freq == 0 or epoch == args.epochs - 1:
            _, auc, _, val_loss = validate(val_loader, model, criterion, args,
                                            split_name='Validation')
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += args.eval_freq

            save_checkpoint({
                'epoch': epoch + 1,
                'arch': args.arch,
                'state_dict': model.state_dict(),
                'best_val_loss': best_val_loss,
                'optimizer': optimizer.state_dict(),
            }, is_best, args)

            if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
                print(f'Early stopping: val loss hasn\'t improved in {epochs_no_improve} epochs '
                      f'(patience {args.early_stop_patience}). Best val loss: {best_val_loss:.5f} '
                      f'(AUC at last eval: {auc:.4f})')
                break


if __name__ == '__main__':
    main()
