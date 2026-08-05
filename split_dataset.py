import os
import random
from collections import defaultdict

def get_patient_id(line):
    """
    Extracts the patient identification from a dataset line.
    Format is: folder_path num_frames label
    e.g. "a4c_Normal/p16068752_97548164_0047_583 60 0" -> "p16068752_97548164_0047_583"
    """
    folder_path = line.strip().split()[0]
    basename = os.path.basename(folder_path)

    #Split by '_' and keep only the first chunk to isolate the true Patient ID
    return basename.split('_')[0]

def _split_patients(patients, train_ratio, val_ratio):
    """Splits a shuffled patient list into train/val/test slices by cutoff index."""
    n = len(patients)
    train_idx = int(n * train_ratio)
    val_idx = train_idx + int(n * val_ratio)
    return patients[:train_idx], patients[train_idx:val_idx], patients[val_idx:]

def create_stratified_split(input_list, train_out, val_out, test_out,
                             train_ratio=0.7, val_ratio=0.15):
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
        pid = get_patient_id(line)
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
    # File paths
    INPUT_LIST = "mimic_list.txt"
    TRAIN_OUTPUT = "mimic_train_list.txt"
    VAL_OUTPUT = "mimic_val_list.txt"
    TEST_OUTPUT = "mimic_test_list.txt"

    create_stratified_split(INPUT_LIST, TRAIN_OUTPUT, VAL_OUTPUT, TEST_OUTPUT,
                             train_ratio=0.7, val_ratio=0.15)
