import argparse
import os
import random
import re
from collections import defaultdict

# Reproduces the original hardcoded `basename.split('_')[0]` behavior exactly
# (matches MIMIC's "pXXXXXXXX_..." naming) so the default split is
# byte-identical to before. A different site's naming convention should pass
# --patient-id-column (safest: make patient ID an explicit list-file column
# instead of inferring it) or --patient-id-regex, rather than silently
# inheriting this MIMIC-specific assumption.
DEFAULT_PATIENT_ID_REGEX = r'^([^_]+)'

def get_patient_id(line, id_column=None, id_regex=DEFAULT_PATIENT_ID_REGEX):
    """
    Extracts the patient identification from a dataset line.
    Format is: folder_path num_frames label [patient_id]
    e.g. "a4c_Normal/p16068752_97548164_0047_583 60 0" -> "p16068752_97548164_0047_583"
    """
    parts = line.strip().split()
    if id_column is not None:
        if len(parts) <= id_column:
            raise ValueError(
                f"--patient-id-column {id_column} out of range for line "
                f"with {len(parts)} fields: {line!r}")
        return parts[id_column]

    basename = os.path.basename(parts[0])
    match = re.match(id_regex, basename)
    if not match:
        raise ValueError(
            f"--patient-id-regex {id_regex!r} did not match filename "
            f"{basename!r} (from line: {line!r}). Fix the regex, or pass "
            f"--patient-id-column to read patient ID from an explicit "
            f"list-file column instead of inferring it from the filename.")
    return match.group(1)

def _split_patients(patients, train_ratio, val_ratio):
    """Splits a shuffled patient list into train/val/test slices by cutoff index."""
    n = len(patients)
    train_idx = int(n * train_ratio)
    val_idx = train_idx + int(n * val_ratio)
    return patients[:train_idx], patients[train_idx:val_idx], patients[val_idx:]

def create_stratified_split(input_list, train_out, val_out, test_out,
                             train_ratio=0.7, val_ratio=0.15,
                             patient_id_column=None, patient_id_regex=DEFAULT_PATIENT_ID_REGEX):
    """
    Reads the master dataset list, groups videos by patient, performs a
    stratified train/val/test split at the PATIENT level (never the clip
    level), and writes out the three lists. Guarantees no patient appears
    in more than one of the three sets. The test ratio is implied as
    1 - train_ratio - val_ratio.
    """
    if not os.path.exists(input_list):
        print(f"⚠️ Error: Could not find {input_list}")
        return

    with open(input_list, 'r') as f:
        lines = [line for line in f.readlines() if line.strip()]

    # Group every clip by patient, and track each patient's class label
    patient_lines = defaultdict(list)
    patient_label = {}
    for line in lines:
        pid = get_patient_id(line, id_column=patient_id_column, id_regex=patient_id_regex)
        label = line.strip().split()[-1]
        patient_lines[pid].append(line)
        if pid in patient_label and patient_label[pid] != label:
            raise ValueError(
                f"Patient {pid} appears with conflicting labels "
                f"({patient_label[pid]} and {label}) - check the input list."
            )
        patient_label[pid] = label

    # Separate patients by class label (not individual clips)
    normal_patients = [pid for pid, lbl in patient_label.items() if lbl == '0']
    mi_patients = [pid for pid, lbl in patient_label.items() if lbl == '1']

    # Shuffle the patient lists so the split is random, but set a seed for reproducibility
    random.seed(42)
    random.shuffle(normal_patients)
    random.shuffle(mi_patients)

    # Split each class independently (stratified) at the patient level
    normal_train, normal_val, normal_test = _split_patients(normal_patients, train_ratio, val_ratio)
    mi_train, mi_val, mi_test = _split_patients(mi_patients, train_ratio, val_ratio)

    train_patients = normal_train + mi_train
    val_patients = normal_val + mi_val
    test_patients = normal_test + mi_test

    # Hard guarantee: no patient can be in more than one set
    sets = {"train": set(train_patients), "val": set(val_patients), "test": set(test_patients)}
    for name_a, name_b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = sets[name_a] & sets[name_b]
        assert not overlap, f"Patient leakage detected between {name_a}/{name_b}: {overlap}"

    # Expand back out to all clips belonging to each patient
    train_lines = [line for pid in train_patients for line in patient_lines[pid]]
    val_lines = [line for pid in val_patients for line in patient_lines[pid]]
    test_lines = [line for pid in test_patients for line in patient_lines[pid]]

    # Shuffle the final lists so the model doesn't see all Normal then all MI
    random.shuffle(train_lines)
    random.shuffle(val_lines)
    random.shuffle(test_lines)

    # Write the output files
    with open(train_out, 'w') as f:
        f.writelines(train_lines)
    with open(val_out, 'w') as f:
        f.writelines(val_lines)
    with open(test_out, 'w') as f:
        f.writelines(test_lines)

    # Print a clean summary
    print(f"✅ Split Complete!")
    print(f"Total videos processed: {len(lines)}")
    print(f"Total unique patients: {len(patient_label)}")
    print("-" * 30)
    print(f"📁 Training Set ({train_out}): {len(train_lines)} videos, {len(train_patients)} patients")
    print(f"   - Normal (Class 0): {len(normal_train)} patients")
    print(f"   - MI (Class 1): {len(mi_train)} patients")
    print("-" * 30)
    print(f"📁 Validation Set ({val_out}): {len(val_lines)} videos, {len(val_patients)} patients")
    print(f"   - Normal (Class 0): {len(normal_val)} patients")
    print(f"   - MI (Class 1): {len(mi_val)} patients")
    print("-" * 30)
    print(f"📁 Test Set ({test_out}): {len(test_lines)} videos, {len(test_patients)} patients")
    print(f"   - Normal (Class 0): {len(normal_test)} patients")
    print(f"   - MI (Class 1): {len(mi_test)} patients")

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-list', default='mimic_list.txt')
    p.add_argument('--train-out', default='mimic_train_list.txt')
    p.add_argument('--val-out', default='mimic_val_list.txt')
    p.add_argument('--test-out', default='mimic_test_list.txt')
    p.add_argument('--train-ratio', type=float, default=0.7)
    p.add_argument('--val-ratio', type=float, default=0.15)
    p.add_argument('--patient-id-column', type=int, default=None,
                    help='0-indexed column to read patient ID from directly, instead '
                         'of inferring it from the filename via --patient-id-regex. '
                         'Safest option for a new site/dataset naming convention.')
    p.add_argument('--patient-id-regex', default=DEFAULT_PATIENT_ID_REGEX,
                    help=f'regex whose first capture group is the patient ID, applied '
                         f'to the filename (default: {DEFAULT_PATIENT_ID_REGEX!r}, '
                         f"reproduces MIMIC's original p<ID>_... convention exactly)")
    args = p.parse_args()

    create_stratified_split(args.input_list, args.train_out, args.val_out, args.test_out,
                             train_ratio=args.train_ratio, val_ratio=args.val_ratio,
                             patient_id_column=args.patient_id_column,
                             patient_id_regex=args.patient_id_regex)
