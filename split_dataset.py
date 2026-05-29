import os
import random

def create_stratified_split(input_list, train_out, val_out, train_ratio=0.8):
    """
    Reads the master dataset list, performs a stratified 80/20 split based on class,
    and writes out the train and validation lists.
    """
    if not os.path.exists(input_list):
        print(f"⚠️ Error: Could not find {input_list}")
        return

    with open(input_list, 'r') as f:
        lines = f.readlines()

    # Separate videos by class label (looking at the last character of the line)
    # Format is: folder_path num_frames label
    normal_videos = [line for line in lines if line.strip().endswith(' 0')]
    mi_videos = [line for line in lines if line.strip().endswith(' 1')]

    # Shuffle the lists so the split is random, but set a seed for reproducibility
    random.seed(42) 
    random.shuffle(normal_videos)
    random.shuffle(mi_videos)

    # Calculate 80% cutoff indices
    normal_split_idx = int(len(normal_videos) * train_ratio)
    mi_split_idx = int(len(mi_videos) * train_ratio)

    # Slice the lists
    train_lines = normal_videos[:normal_split_idx] + mi_videos[:mi_split_idx]
    val_lines = normal_videos[normal_split_idx:] + mi_videos[mi_split_idx:]

    # Shuffle the final train/val lists so the model doesn't see all Normal then all MI
    random.shuffle(train_lines)
    random.shuffle(val_lines)

    # Write the training file
    with open(train_out, 'w') as f:
        f.writelines(train_lines)

    # Write the validation file
    with open(val_out, 'w') as f:
        f.writelines(val_lines)

    # Print a clean summary
    print(f"✅ Split Complete!")
    print(f"Total videos processed: {len(lines)}")
    print("-" * 30)
    print(f"📁 Training Set ({train_out}): {len(train_lines)} videos")
    print(f"   - Normal (Class 0): {normal_split_idx}")
    print(f"   - MI (Class 1): {mi_split_idx}")
    print("-" * 30)
    print(f"📁 Validation Set ({val_out}): {len(val_lines)} videos")
    print(f"   - Normal (Class 0): {len(normal_videos) - normal_split_idx}")
    print(f"   - MI (Class 1): {len(mi_videos) - mi_split_idx}")

if __name__ == '__main__':
    # File paths
    INPUT_LIST = "mimic_list.txt"
    TRAIN_OUTPUT = "mimic_train_list.txt"
    VAL_OUTPUT = "mimic_val_list.txt"
    
    create_stratified_split(INPUT_LIST, TRAIN_OUTPUT, VAL_OUTPUT)
