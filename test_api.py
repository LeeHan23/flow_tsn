"""Smoke test for api.py's inference pipeline -- no HTTP server needed.
Exercises frame->flow->tensor->model end to end with synthetic frames and
checks shapes/ranges. Run: mamba run -n mimic python3 test_api.py
"""
import numpy as np
import torch

import api


def test_letterbox_resize():
    frame = np.random.randint(0, 255, (100, 140, 3), dtype=np.uint8)
    out = api._letterbox_resize(frame)
    assert out.shape == (224, 224, 3), out.shape


def test_segment_starts():
    starts = api._sample_segment_starts(60)
    assert len(starts) == api.NUM_SEGMENTS
    assert all(1 <= s <= 60 for s in starts)


def test_flow_and_fallback():
    frames = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(12)]
    flow_x, flow_y = api._compute_flow(frames)
    assert set(flow_x.keys()) == set(range(1, 12))
    assert flow_x[1].mode == "L" and flow_x[1].size == (224, 224)
    pair = api._load_flow_pair(flow_x, flow_y, 12)  # idx 12 doesn't exist -> falls back to 11
    assert pair[0] is flow_x[11]


def test_full_pipeline_with_real_model():
    model = api.get_model()
    frames = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(20)]
    tensor = api._build_input_tensor(frames, model)
    expected_channels = api.NUM_SEGMENTS * api.NEW_LENGTH * 2
    assert tensor.shape == (1, expected_channels, 224, 224), tensor.shape
    with torch.no_grad():
        score = torch.sigmoid(model(tensor.to(api.DEVICE))).item()
    assert 0.0 <= score <= 1.0


def test_platt_scaling_monotonic_and_matches_precomputed_thresholds():
    assert api._apply_platt(0.1) < api._apply_platt(0.5) < api._apply_platt(0.9)
    assert 0.0 <= api._apply_platt(0.0) <= 1.0
    assert 0.0 <= api._apply_platt(1.0) <= 1.0
    assert api._apply_platt(api.DEFAULT_THRESHOLD) == api.DEFAULT_THRESHOLD_CALIBRATED
    assert api._apply_platt(api.OPTIMAL_THRESHOLD) == api.OPTIMAL_THRESHOLD_CALIBRATED


if __name__ == "__main__":
    test_letterbox_resize()
    test_segment_starts()
    test_flow_and_fallback()
    test_full_pipeline_with_real_model()
    test_platt_scaling_monotonic_and_matches_precomputed_thresholds()
    print("All api.py smoke tests passed.")
