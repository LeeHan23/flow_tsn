import os
import cv2
from pathlib import Path

dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mimic_frames")
target_size = 224

def process_directory(directory):
    print(f"Scanning directory: {directory}")
    path_obj = Path(directory)
    
    # Recursively find all .jpg files in all subfolders
    all_jpgs = list(path_obj.rglob("*.jpg"))
    total_files = len(all_jpgs)
    print(f"Found {total_files} total images. Starting processing...\n")
    
    deleted_flow_count = 0
    processed_rgb_count = 0
    skipped_count = 0

    for i, img_path in enumerate(all_jpgs):
        filename = img_path.name
        
        # Print progress every 5000 images so you know it hasn't frozen
        if i % 5000 == 0 and i > 0:
            print(f"Processed {i}/{total_files} files...")
        
        # 1. DELETE OLD FLOW IMAGES
        # Since we are changing the RGB resolution, old flow math is wrong.
        if filename.startswith("flow_x") or filename.startswith("flow_y"):
            os.remove(img_path)
            deleted_flow_count += 1
            continue
            
        # 2. PROCESS RGB IMAGES IN-PLACE
        if filename.startswith("img_"):
            # Read the image
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            h, w = img.shape[:2]
            
            # Skip if it is somehow already perfectly 224x224
            if h == target_size and w == target_size:
                skipped_count += 1
                continue

            # Calculate padding to make it a perfect square (Letterboxing)
            max_dim = max(h, w)
            top = (max_dim - h) // 2
            bottom = max_dim - h - top
            left = (max_dim - w) // 2
            right = max_dim - w - left
            
            # Apply the black padding
            squared_img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
            
            # Resize down to 224x224
            # cv2.INTER_AREA is specifically the best algorithm for shrinking images
            resized_img = cv2.resize(squared_img, (target_size, target_size), interpolation=cv2.INTER_AREA)
            
            # Overwrite the original file
            cv2.imwrite(str(img_path), resized_img)
            processed_rgb_count += 1

    print("\n=== PREPROCESSING COMPLETE ===")
    print(f"🗑️  Deleted old flow frames: {deleted_flow_count}")
    print(f"✅  Resized & overwritten RGB frames: {processed_rgb_count}")
    print(f"⏭️  Skipped (already 224x224): {skipped_count}")

if __name__ == "__main__":
    process_directory(dataset_path)
