import os
import pydicom
import cv2
import glob
import gc  # Added for memory management
from pathlib import Path

def process_specific_folders(folder_label_map, output_base_dir, list_filename):
    """
    Extracts DICOMs from specific absolute paths and generates a TSN-compatible list file.
    Format of list file: <relative_folder_path> <num_frames> <label>
    """
    os.makedirs(output_base_dir, exist_ok=True)
    list_file = open(list_filename, 'w')
    total_processed = 0

    for input_dir, (class_name, label) in folder_label_map.items():
        if not os.path.exists(input_dir):
            print(f"⚠️ Could not find folder: {input_dir}. Skipping...")
            continue
            
        dcm_files = glob.glob(os.path.join(input_dir, '**', '*.dcm'), recursive=True)
        total_files = len(dcm_files)
        print(f"\nFound {total_files} DICOM files in '{input_dir}'. Extracting as class '{class_name}' (Label: {label})...")

        for idx, dicom_path in enumerate(dcm_files, 1):
            video_name = Path(dicom_path).stem
            print(f"  [{idx}/{total_files}] Processing {video_name}...")
            
            relative_out_path = os.path.join(class_name, video_name)
            output_dir = os.path.join(output_base_dir, relative_out_path)
            
            os.makedirs(output_dir, exist_ok=True)
            
            try:
                ds = pydicom.dcmread(dicom_path)
                video_array = ds.pixel_array
                
                # Ensure it's a multi-frame video
                if len(video_array.shape) < 3:
                    print(f"    ⏭️ Skipping {video_name} - not a multi-frame video.")
                    del ds, video_array # Clean up before skipping
                    continue
                    
                num_frames = video_array.shape[0]
                
                # Save each frame
                for i, frame in enumerate(video_array):
                    frame_filename = f"img_{i+1:05d}.jpg" 
                    frame_path = os.path.join(output_dir, frame_filename)
                    
                    if len(frame.shape) == 3 and frame.shape[2] == 3:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        
                    cv2.imwrite(frame_path, frame)
                
                formatted_path = relative_out_path.replace('\\', '/')
                list_file.write(f"{formatted_path} {num_frames} {label}\n")
                total_processed += 1
                
            except Exception as e:
                print(f"    ⚠️ Error reading {video_name}: {e}")
            
            finally:
                # --- CRITICAL FIX FOR MEMORY LEAK ---
                # Delete large variables safely and force Python to free the RAM
                if 'video_array' in locals():
                    del video_array
                if 'ds' in locals():
                    del ds
                gc.collect()

    list_file.close()
    print(f"\n✅ Done! Extracted {total_processed} videos and created '{list_filename}'.")

if __name__ == '__main__':
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

    FOLDERS_TO_PROCESS = {
        os.path.join(PROJECT_ROOT, "a4c_Normal"): ("a4c_Normal", 0),
        os.path.join(PROJECT_ROOT, "a4c_MI"): ("a4c_MI", 1)
    }

    OUTPUT_FRAME_FOLDER = os.path.join(PROJECT_ROOT, "mimic_frames")
    LIST_OUTPUT_NAME = os.path.join(PROJECT_ROOT, "mimic_list.txt")

    process_specific_folders(FOLDERS_TO_PROCESS, OUTPUT_FRAME_FOLDER, LIST_OUTPUT_NAME)
