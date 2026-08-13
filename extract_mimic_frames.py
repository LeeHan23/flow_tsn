import argparse
import os
import pydicom
import cv2
import glob
import gc  # Added for memory management
from pathlib import Path


def _extract_fps(ds):
    """Best-effort acquisition frame rate from DICOM cine metadata; None if
    unavailable. Not consumed downstream yet -- stored in the list file for
    future fps-aware optical-flow-bound work (extract_flow.py's clipping
    bound is currently untuned for non-MIMIC acquisition rates)."""
    for tag in ('CineRate', 'RecommendedDisplayFrameRate'):
        val = ds.get(tag)
        if val:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    frame_time_ms = ds.get('FrameTime')
    if frame_time_ms:
        try:
            ft = float(frame_time_ms)
            if ft > 0:
                return 1000.0 / ft
        except (TypeError, ValueError):
            pass
    return None


def process_specific_folders(folder_label_map, output_base_dir, list_filename,
                              assume_deidentified=True, skip_log_filename=None):
    """
    Extracts DICOMs from specific absolute paths and generates a TSN-compatible list file.
    Format of list file: <relative_folder_path> <num_frames> <label> <fps_or_unknown>

    assume_deidentified: MIMIC-IV-ECHO is already de-identified upstream, so
    this is a no-op guardrail for existing MIMIC usage. This pipeline does
    NOT scrub burned-in pixel-data overlays (patient name/ID/institution text
    some ultrasound vendors bake directly into frames) -- set this False only
    after confirming out-of-band that the source DICOMs are safe to ingest
    as-is (e.g. a separate overlay-redaction step has already run).
    """
    if not assume_deidentified:
        raise RuntimeError(
            "assume_deidentified=False: this pipeline does not scrub burned-in "
            "DICOM pixel-data overlays. Refusing to run. If the source is "
            "confirmed already de-identified (or overlay redaction has been "
            "handled separately), call with assume_deidentified=True.")

    os.makedirs(output_base_dir, exist_ok=True)
    list_file = open(list_filename, 'w')
    skip_log = open(skip_log_filename, 'w', encoding='utf-8') if skip_log_filename else None
    total_processed = 0

    def log_skip(video_name, reason):
        print(f"    ⏭️ Skipping {video_name} - {reason}")
        if skip_log:
            skip_log.write(f"{video_name}\t{reason}\n")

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

                modality = ds.get('Modality')
                if modality is not None and modality != 'US':
                    log_skip(video_name, f"Modality={modality!r}, expected 'US'")
                    del ds
                    continue

                video_array = ds.pixel_array

                # Ensure it's a multi-frame video
                if len(video_array.shape) < 3:
                    log_skip(video_name, "not a multi-frame video (array ndim < 3)")
                    del ds, video_array
                    continue

                num_frames_meta = ds.get('NumberOfFrames')
                if num_frames_meta is not None and int(num_frames_meta) != video_array.shape[0]:
                    log_skip(video_name,
                              f"NumberOfFrames metadata ({num_frames_meta}) != "
                              f"decoded frame count ({video_array.shape[0]})")
                    del ds, video_array
                    continue

                num_frames = video_array.shape[0]
                fps = _extract_fps(ds)

                # Save each frame
                for i, frame in enumerate(video_array):
                    frame_filename = f"img_{i+1:05d}.jpg"
                    frame_path = os.path.join(output_dir, frame_filename)

                    if len(frame.shape) == 3 and frame.shape[2] == 3:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                    cv2.imwrite(frame_path, frame)

                formatted_path = relative_out_path.replace('\\', '/')
                fps_field = f"{fps:.3f}" if fps is not None else "unknown"
                list_file.write(f"{formatted_path} {num_frames} {label} {fps_field}\n")
                total_processed += 1

            except Exception as e:
                log_skip(video_name, f"error reading file: {e}")

            finally:
                # --- CRITICAL FIX FOR MEMORY LEAK ---
                # Delete large variables safely and force Python to free the RAM
                if 'video_array' in locals():
                    del video_array
                if 'ds' in locals():
                    del ds
                gc.collect()

    list_file.close()
    if skip_log:
        skip_log.close()
    print(f"\n✅ Done! Extracted {total_processed} videos and created '{list_filename}'.")

if __name__ == '__main__':
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assume-deidentified', action=argparse.BooleanOptionalAction, default=True,
                    help="default True (no-op for MIMIC, already de-identified upstream). "
                         "Pass --no-assume-deidentified to acknowledge the source isn't "
                         "confirmed de-identified -- also requires --overlay-redaction-ack.")
    p.add_argument('--overlay-redaction-ack', action='store_true', default=False,
                    help='required alongside --no-assume-deidentified: explicit '
                         'acknowledgment that burned-in overlay/PHI scrubbing has been '
                         'handled separately (this pipeline does not do it itself).')
    p.add_argument('--skip-log', default=os.path.join(PROJECT_ROOT, 'extract_skips.log'))
    args = p.parse_args()

    proceed_deidentified = args.assume_deidentified or args.overlay_redaction_ack

    FOLDERS_TO_PROCESS = {
        os.path.join(PROJECT_ROOT, "a4c_Normal"): ("a4c_Normal", 0),
        os.path.join(PROJECT_ROOT, "a4c_MI"): ("a4c_MI", 1)
    }

    OUTPUT_FRAME_FOLDER = os.path.join(PROJECT_ROOT, "mimic_frames")
    LIST_OUTPUT_NAME = os.path.join(PROJECT_ROOT, "mimic_list.txt")

    process_specific_folders(FOLDERS_TO_PROCESS, OUTPUT_FRAME_FOLDER, LIST_OUTPUT_NAME,
                              assume_deidentified=proceed_deidentified,
                              skip_log_filename=args.skip_log)
