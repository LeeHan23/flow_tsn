"""7-fold CV lists for retraining on HMC-QU, each fold ~70/15/15 train/val/test.

Outer StratifiedKFold(7) -> test = 1/7 (~14.3%); inner stratified split of the
rest takes 15% of the total as val -> train ~70.7%. Every clip is tested once.
Folds are stratified on label x has-mask, so the masked folds are exactly the
raw folds restricted to the 109 masked clips. One clip = one patient in
HMC-QU, so clip-level splits are patient-level.

    python make_hmcqu_folds.py   # -> hmcqu_cv/lists/{raw,masked}/fold{k}_{train,val,test}.txt
"""
import os

from sklearn.model_selection import StratifiedKFold, train_test_split

K, SEED, VAL_FRAC = 7, 42, 0.15
ROOT = os.path.dirname(os.path.abspath(__file__))


def read(path):
    return {l.split()[0].split('/')[1]: l.strip() for l in open(os.path.join(ROOT, path)) if l.strip()}


def main():
    raw, masked = read('hmcqu_raw_ext_test_list.txt'), read('hmcqu_masked_ext_test_list.txt')
    assert len(raw) == 162 and len(masked) == 109 and set(masked) <= set(raw)
    names = sorted(raw)
    label = {n: raw[n].split()[-1] for n in names}
    strata = [label[n] + ('m' if n in masked else 'u') for n in names]

    tested = []
    outer = StratifiedKFold(K, shuffle=True, random_state=SEED)
    for k, (tr_idx, te_idx) in enumerate(outer.split(names, strata)):
        rest, test = [names[i] for i in tr_idx], [names[i] for i in te_idx]
        train, val = train_test_split(rest, test_size=VAL_FRAC * len(names) / len(rest),
                                      stratify=[strata[i] for i in tr_idx], random_state=SEED)
        assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
        tested += test
        for kind, src in (('raw', raw), ('masked', masked)):
            out = os.path.join(ROOT, 'hmcqu_cv', 'lists', kind)
            os.makedirs(out, exist_ok=True)
            for split, ns in (('train', train), ('val', val), ('test', test)):
                with open(os.path.join(out, f'fold{k}_{split}.txt'), 'w') as f:
                    f.write(''.join(src[n] + '\n' for n in ns if n in src))
        m = lambda ns: sum(n in masked for n in ns)
        print(f'fold{k}: raw {len(train)}/{len(val)}/{len(test)}  masked {m(train)}/{m(val)}/{m(test)}  '
              f'test MI {sum(label[n] == "1" for n in test)}')
    assert sorted(tested) == names  # every clip tested exactly once


if __name__ == '__main__':
    main()
