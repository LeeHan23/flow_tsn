"""E4 learning curve (documentation/TRANSFER_EXPERIMENTS_PLAN.md): nested, label-stratified
subsets of each raw fold's TRAIN list (10% c 25% c 50% c 100%); val and test lists are
copied unchanged, so every fraction is scored on the same clips as the full-data runs.

    python make_hmcqu_subsets.py   # -> hmcqu_cv/lists/raw_frac{10,25,50}/fold{k}_{train,val,test}.txt
"""
import os
import random
import shutil

FRACS, SEED = (10, 25, 50), 42
LISTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hmcqu_cv', 'lists')


def nested_subsets(lines, seed):
    """One shuffled order per label; each fraction takes a prefix of it, so subsets nest."""
    rng = random.Random(seed)
    by_label = {}
    for l in lines:
        by_label.setdefault(l.split()[-1], []).append(l)
    for v in by_label.values():
        rng.shuffle(v)
    return {f: [l for v in by_label.values() for l in v[:max(1, round(len(v) * f / 100))]]
            for f in FRACS}


def main():
    for k in range(7):
        src = os.path.join(LISTS, 'raw', f'fold{k}_train.txt')
        lines = [l.rstrip('\n') for l in open(src) if l.strip()]
        subs = nested_subsets(lines, SEED + k)
        assert set(subs[10]) <= set(subs[25]) <= set(subs[50]) <= set(lines)
        for f, sub in subs.items():
            out = os.path.join(LISTS, f'raw_frac{f}')
            os.makedirs(out, exist_ok=True)
            open(os.path.join(out, f'fold{k}_train.txt'), 'w').write('\n'.join(sub) + '\n')
            for split in ('val', 'test'):
                shutil.copy(os.path.join(LISTS, 'raw', f'fold{k}_{split}.txt'), out)
        print(f'fold{k}: train {len(lines)} -> ' + ', '.join(
            f'{f}%: {len(s)} (MI {sum(l.endswith(" 1") for l in s)})' for f, s in subs.items()))


if __name__ == '__main__':
    main()
