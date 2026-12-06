import argparse

# Known dataset -> number of output classes. mimic/HMCQU are the datasets
# actually used by this project; ucf101/kinetics remain valid --dataset
# choices for historical reasons but have no entry here. Adding a new
# site/dataset name doesn't require editing this dict -- pass --num-class
# explicitly instead.
DATASET_NUM_CLASSES = {
    'mimic': 1,
    'HMCQU': 2,
    'hmdb51': 51,
}

parser = argparse.ArgumentParser(description="PyTorch implementation of Temporal Segment Networks")
parser.add_argument('dataset', type=str, choices=['ucf101', 'hmdb51', 'kinetics', 'HMCQU','mimic'])
parser.add_argument('--num-class', type=int, default=None,
                    help='override the number of output classes instead of looking '
                         'up --dataset in opts.DATASET_NUM_CLASSES (required if '
                         '--dataset is not already in that dict, e.g. ucf101/kinetics)')
parser.add_argument('modality', type=str, choices=['RGB', 'Flow', 'RGBDiff'])
parser.add_argument('train_list', type=str)
parser.add_argument('val_list', type=str)
parser.add_argument('--test-list', type=str, default='',
                    help='held-out test list; with --evaluate, evaluates on '
                         'this instead of val_list (default: none, uses val_list)')

# ========================= Model Configs ==========================
parser.add_argument('--arch', type=str, default="resnet101")
parser.add_argument('--num_segments', type=int, default=5)
parser.add_argument('--consensus_type', type=str, default='avg',
                    choices=['avg', 'max', 'topk', 'identity', 'rnn', 'cnn'])
parser.add_argument('--k', type=int, default=3)

parser.add_argument('--dropout', '--do', default=0.5, type=float,
                    metavar='DO', help='dropout ratio (default: 0.5)')
parser.add_argument('--loss_type', type=str, default="nll",
                    choices=['nll'])
parser.add_argument('--pos-weight', default=1.0, type=float,
                    help='BCEWithLogitsLoss pos_weight for the positive (MI, label 1) '
                         'class. WeightedRandomSampler already balances batches ~50/50, '
                         'so this is an additional lever on top of that, not a class-count '
                         'correction — <1 penalizes missed MI less, trading sensitivity for '
                         'specificity at the default 0.5 threshold (default: 1.0, no-op)')

# ========================= Learning Configs ==========================
parser.add_argument('--epochs', default=400, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('-b', '--batch-size', default=1, type=int,
                    metavar='N', help='mini-batch size (default: 1)')
parser.add_argument('--effective-batch-size', default=16, type=int,
                    help='target effective batch size after gradient accumulation; '
                         'must be evenly divisible by --batch-size (default: 16)')
parser.add_argument('--lr', '--learning-rate', default=0.001, type=float,
                    metavar='LR', help='initial learning rate')
parser.add_argument('--lr_steps', default=[20, 40], type=float, nargs="+",
                    metavar='LRSteps', help='epochs to decay learning rate by 10')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--weight-decay', '--wd', default=5e-4, type=float,
                    metavar='W', help='weight decay (default: 5e-4)')
parser.add_argument('--clip-gradient', '--gd', default=None, type=float,
                    metavar='W', help='gradient norm clipping (default: disabled)')
parser.add_argument('--no_partialbn', '--npb', default=False, action="store_true")

# ========================= Monitor Configs ==========================
parser.add_argument('--print-freq', '-p', default=20, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--eval-freq', '-ef', default=5, type=int,
                    metavar='N', help='evaluation frequency (default: 5)')
parser.add_argument('--early-stop-patience', default=60, type=int,
                    help='stop training if val AUC does not improve for this '
                         'many epochs (0 disables early stopping, default: 60)')


# ========================= Runtime Configs ==========================
parser.add_argument('-j', '--workers', default=0, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--init-weights', default='', type=str, metavar='PATH',
                    help='load only model weights from a checkpoint (fine-tuning); '
                         'unlike --resume, epoch/optimizer/best-AUC start fresh')
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true', default=False,
                    help='evaluate model on validation set')
parser.add_argument('--snapshot_pref', type=str, default="")
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('--gpus', nargs='+', type=int, default=None)
parser.add_argument('--flow_prefix', default="flow_", type=str)
parser.add_argument('--seed', default=42, type=int,
                    help='random seed for torch/numpy/random, for reproducible '
                         'and comparable runs (default: 42)')
parser.add_argument('--freeze-backbone', action='store_true', default=False,
                    help='freeze all pretrained backbone weights (requires_grad=False) '
                         'and train only the head. Diagnostic for whether fine-tuning '
                         'is destroying pretrained features vs. the input modality '
                         'genuinely lacking signal (default: False, backbone fine-tunes '
                         'at a lower differential LR as usual)')
parser.add_argument('--debug', action='store_true', default=False,
                    help='set CUDA_LAUNCH_BLOCKING=1 for synchronous CUDA error traces '
                         '(default: False -- this hurts throughput, only enable when '
                         'chasing a CUDA-side crash)')
parser.add_argument('--deterministic', action='store_true', default=False,
                    help='set cudnn.deterministic=True / cudnn.benchmark=False for '
                         'bit-reproducible runs given the same --seed. Off by default '
                         '(current behavior, cudnn.benchmark=True) since determinism '
                         'costs throughput -- turn on for a final reproducibility check, '
                         'not routine experimentation')
parser.add_argument('--flow-augment', action='store_true', default=False,
                     help='Flow-only: add GroupRandomAffine (mild rotation/translation) '
                          'and GroupFlowMagnitudeJitter to training augmentation, on top '
                          'of the existing crop+flip. Off by default so the existing '
                          'headline recipe (0.8684+/-0.0093) is unaffected -- this is an '
                          'unvalidated lever against single-vendor overfitting, run as a '
                          'seeded ablation (e.g. into FLOW_ROBUST/) before adopting.')
parser.add_argument('--partial-bn-unfreeze-n', default=1, type=int,
                    help='number of leading BatchNorm2d layers left trainable when '
                         'partial-BN is enabled (all others stay frozen at their '
                         'pretrained-ImageNet running stats). Default 1 matches the '
                         'original TSN convention/current behavior; raising this lets '
                         'more BN layers adapt to the ultrasound domain but is an '
                         'unvalidated lever -- treat as an experiment, not a default '
                         'change (small-dataset BN adaptation is a known instability risk)')








