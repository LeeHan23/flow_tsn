"""List the DICOMs of a downloaded cohort that wget skipped.

wget -r gives up on a file after repeated server errors and moves on, so a
study can end with a few files missing. Compares a cohort CSV (default
negative_control/cohort.csv) against echo-record-list.csv and the download folder, skips studies a wget
is still working on, and writes one file URL per line to
negative_control/missing_urls.txt.

Run: python3 negative_control_missing.py [cohort.csv]
     e.g. python3 negative_control_missing.py negative_control/training_cohort.csv
Then, once the main download has ended, from /run/media/han/MEEEE:
  xargs -P 4 -n 1 wget -x -c -q < .../negative_control/missing_urls.txt
"""
import csv
import os
import subprocess
import sys

DL = "/run/media/han/MEEEE/physionet.org/files/mimic-iv-echo/1.0.1/"
RECORDS = "/home/han/Downloads/echo-record-list.csv"
URL = "https://physionet.org/files/mimic-iv-echo/1.0.1/"
OUT = "negative_control"


def main():
    cohort = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/cohort.csv"
    studies = {r["study_id"] for r in csv.DictReader(open(cohort))}
    active = subprocess.run(["pgrep", "-af", "^wget"], capture_output=True, text=True).stdout
    missing, n_studies = [], set()
    for r in csv.DictReader(open(RECORDS)):
        s, path = r["study_id"], r["dicom_filepath"]
        if s not in studies or f"s{s}/" in active:
            continue
        if active and not os.path.isdir(DL + os.path.dirname(path)):
            continue                                    # not started yet; the running download will fetch it
        if not os.path.exists(DL + path):
            missing.append(URL + path)
            n_studies.add(s)
    with open(f"{OUT}/missing_urls.txt", "w") as f:
        f.writelines(u + "\n" for u in missing)
    print(f"{len(missing)} missing files in {len(n_studies)} studies -> {OUT}/missing_urls.txt")


if __name__ == "__main__":
    main()
