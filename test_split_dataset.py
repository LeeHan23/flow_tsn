"""Smoke test for split_dataset.py's patient-ID extraction -- no GPU/data needed.
Run: python3 test_split_dataset.py
"""
from split_dataset import get_patient_id


def test_default_regex_matches_mimic_naming():
    line = "a4c_Normal/p16068752_97548164_0047_583 60 0"
    assert get_patient_id(line) == "p16068752"


def test_custom_regex_no_match_raises():
    line = "hospitalB-record-001 60 0"
    try:
        get_patient_id(line, id_regex=r'^(p\d+)_')
        assert False, "expected ValueError for a non-matching regex"
    except ValueError:
        pass


def test_explicit_patient_id_column():
    # path num_frames label patient_id -- column 3 (0-indexed)
    line = "hospitalB-record-001 60 0 patientXYZ"
    assert get_patient_id(line, id_column=3) == "patientXYZ"


def test_explicit_column_out_of_range_raises():
    line = "a4c_Normal/p16068752_97548164_0047_583 60 0"
    try:
        get_patient_id(line, id_column=5)
        assert False, "expected ValueError for an out-of-range column"
    except ValueError:
        pass


if __name__ == "__main__":
    test_default_regex_matches_mimic_naming()
    test_custom_regex_no_match_raises()
    test_explicit_patient_id_column()
    test_explicit_column_out_of_range_raises()
    print("All split_dataset.py smoke tests passed.")
