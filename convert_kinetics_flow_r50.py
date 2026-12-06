"""E3 (documentation/TRANSFER_EXPERIMENTS_PLAN.md): convert MMAction2's Kinetics-400 TSN
ResNet-50 *flow* checkpoint into a TSN_HMCQU (resnet50, Flow) state dict usable with
main_tsn.py --init-weights.

Both pipelines feed 10 channels (5 frames x interleaved x/y flow) encoded the same way
(flow clipped to +/-20 px, scaled to [0, 255]). Normalisation differs:
  MMAction2: (p - 128) / 128          (mean=128, std=128 on 0..255 pixels)
  this repo: (p/255 - 0.5) / 0.226    (TSN_HMCQU input_mean/input_std for resnet Flow)
so conv1 weights are scaled by 255*0.226/128 to make the first layer see the same
activations it was trained on (the -0.5/128 offset difference is absorbed by bn1).
The Kinetics classifier head is dropped; new_fc keeps its fresh init (seeded).

    python convert_kinetics_flow_r50.py   # -> pretrained/kinetics400_flow_r50_tsnhmcqu.pth
"""
import os
import re

import torch

from models import TSN_HMCQU

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, 'pretrained', 'tsn_r50_320p_1x1x3_110e_kinetics400_flow_20200705-3036bab6.pth')
DST = os.path.join(ROOT, 'pretrained', 'kinetics400_flow_r50_tsnhmcqu.pth')
CONV1_SCALE = 255 * 0.226 / 128


def map_key(k):
    """MMAction2 ResNet key -> torchvision ResNet key (under base_model.); None = drop."""
    if not k.startswith('backbone.'):
        return None
    k = k[len('backbone.'):]
    k = re.sub(r'^conv1\.conv\.', 'conv1.', k)
    k = re.sub(r'^conv1\.bn\.', 'bn1.', k)
    k = re.sub(r'\.conv(\d)\.conv\.', r'.conv\1.', k)
    k = re.sub(r'\.conv(\d)\.bn\.', r'.bn\1.', k)
    k = k.replace('.downsample.conv.', '.downsample.0.').replace('.downsample.bn.', '.downsample.1.')
    return 'base_model.' + k


def main():
    torch.manual_seed(0)
    model = TSN_HMCQU(1, 5, 'Flow', base_model='resnet50')
    assert abs(model.input_std[0] - 0.226) < 1e-9 and model.input_mean == [0.5]
    src = torch.load(SRC, map_location='cpu', weights_only=False)['state_dict']
    own = model.state_dict()
    mapped = {map_key(k): v for k, v in src.items() if map_key(k)}
    backbone = {k for k in own if k.startswith('base_model.')}
    assert set(mapped) == backbone, (set(mapped) ^ backbone)
    for k, v in mapped.items():
        assert own[k].shape == v.shape, (k, own[k].shape, v.shape)
    mapped['base_model.conv1.weight'] = mapped['base_model.conv1.weight'] * CONV1_SCALE
    own.update(mapped)
    model.load_state_dict(own)
    torch.save({'state_dict': {'module.' + k: v for k, v in model.state_dict().items()},
                'source': os.path.basename(SRC), 'conv1_scale': CONV1_SCALE}, DST)
    print(f'mapped {len(mapped)} backbone tensors (+{len(own) - len(mapped)} head/new_fc kept) -> {DST}')


if __name__ == '__main__':
    main()
