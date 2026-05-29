import cv2
import os
import glob
import numpy as np
from multiprocessing import Pool, cpu_count

# --- CONFIGURATION ---
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(_PROJECT_ROOT, 'mimic_frames')
OUTPUT_ROOT = os.path.join(_PROJECT_ROOT, 'mimic_flow')
BOUND = 20.0  # Standard TSN clipping bound for optical flow

def compute_and_save_flow(args):
    # Unpack the paths
    video_dir, out_dir = args
    
    # Find all RGB frames in the directory, sorted numerically
    frame_paths = sorted(glob.glob(os.path.join(video_dir, 'img_*.jpg')))
    
    if len(frame_paths) < 2:
        return # Skip folders that don't have enough frames

    print(f"Processing: {video_dir} -> {out_dir}")
    
    # 1. Create the output directory if it doesn't exist
    os.makedirs(out_dir, exist_ok=True)
    
    # 2. CLEANUP: Delete any old flow images in this output directory
    old_flows = glob.glob(os.path.join(out_dir, 'flow_*.jpg'))
    for f in old_flows:
        os.remove(f)
        
    # Read the first frame
    prev_frame = cv2.imread(frame_paths[0], cv2.IMREAD_GRAYSCALE)
    
    for i in range(1, len(frame_paths)):
        curr_frame = cv2.imread(frame_paths[i], cv2.IMREAD_GRAYSCALE)
        
        # Calculate Optical Flow (Farneback)
        flow = cv2.calcOpticalFlowFarneback(
            prev_frame, curr_frame, None, 
            pyr_scale=0.5, levels=3, winsize=15, 
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        # Split into X and Y vectors
        flow_x = flow[..., 0]
        flow_y = flow[..., 1]
        
        # TSN standard: Scale flow values from [-BOUND, BOUND] to [0, 255]
        flow_x = np.clip(flow_x, -BOUND, BOUND)
        flow_y = np.clip(flow_y, -BOUND, BOUND)
        
        # --- THE MATH FIX ---
        # Fixed mapping so that -20 maps to 0, 0 maps to 127.5, and 20 maps to 255
        flow_x_img = ((flow_x + BOUND) * (255.0 / (2 * BOUND))).astype(np.uint8)
        flow_y_img = ((flow_y + BOUND) * (255.0 / (2 * BOUND))).astype(np.uint8)
        
        # Save directly to the new OUTPUT_ROOT folder
        x_save_path = os.path.join(out_dir, f'flow_x_{i:05d}.jpg')
        y_save_path = os.path.join(out_dir, f'flow_y_{i:05d}.jpg')
        
        cv2.imwrite(x_save_path, flow_x_img)
        cv2.imwrite(y_save_path, flow_y_img)
        
        # Move to next frame
        prev_frame = curr_frame

if __name__ == '__main__':
    print(f"Scanning {DATASET_ROOT} for folders...")
    
    # Collect all directories and pair them with their target output directories
    tasks = []
    for root, dirs, files in os.walk(DATASET_ROOT):
        # Check if this folder has any jpg images
        if any(f.endswith('.jpg') and f.startswith('img_') for f in files):
            # Figure out the relative path
            rel_path = os.path.relpath(root, DATASET_ROOT)
            
            # Construct the exact matching path in the new mimic_flow directory
            out_dir = os.path.join(OUTPUT_ROOT, rel_path)
            
            # Append as a tuple to our task list
            tasks.append((root, out_dir))
            
    print(f"Found {len(tasks)} video folders. Starting multi-core extraction...")
    
    # Use Multiprocessing to process multiple video folders simultaneously
    num_workers = max(1, cpu_count() - 2) 
    
    with Pool(processes=num_workers) as pool:
        pool.map(compute_and_save_flow, tasks)
            
    print("✅ Optical Flow extraction & replacement complete!")
