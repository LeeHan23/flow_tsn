"""FastAPI inference service for the Flow-modality TSN_HMCQU model -- this
project's best single-model result (this checkpoint's held-out test AUC
0.8823; seeded-campaign mean 0.8684 +/- 0.0093, n=3 -- see REPORT.md).

Accepts a single echo video (DICOM .dcm, or a standard video file:
mp4/avi/mov/mkv), reproduces the exact preprocessing pipeline used for
training/eval (letterbox-resize to 224x224, Farneback optical flow, TSN's
5-segment sampling), and returns a risk score plus predictions at both the
default (0.5) and Youden's-J optimal (0.7685) thresholds. Both are reported
because this project deliberately does not prescribe one as "the" deployment
default -- see REPORT.md, "Next Training" item 1.

NOT a clinical diagnostic device. Research prototype only.

Run:
    mamba run -n mimic uvicorn api:app --host 0.0.0.0 --port 8000

Interactive docs for webapp developers (Swagger UI):
    http://localhost:8000/docs
"""
import io
import os
import tempfile

import cv2
import numpy as np
import pydicom
import torch
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from models import TSN_HMCQU
from transforms import GroupCenterCrop, GroupNormalize, GroupScale, Stack, ToTorchFormatTensor

CHECKPOINT_PATH = os.environ.get(
    "FLOW_CHECKPOINT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_point", "myrun_flow_es_flow_model_best.pth.tar"),
)
NUM_SEGMENTS = 5
NEW_LENGTH = 5  # Flow's per-segment temporal window, must match models.py TSN_HMCQU
FLOW_BOUND = 20.0  # must match extract_flow.py's Farneback clipping bound
DEFAULT_THRESHOLD = 0.5
OPTIMAL_THRESHOLD = 0.7685  # Youden's-J threshold selected on validation, Run 4 (REPORT.md / grad_cam.py)
THIS_CHECKPOINT_TEST_AUC = 0.8823
SEEDED_MEAN_TEST_AUC = 0.8684
SEEDED_STD_TEST_AUC = 0.0093
SEEDED_N = 3
# Below this, dataset.py's own sampling formula degenerates to all-zero offsets
# (see TSNDataSet._get_val_indices) -- reject rather than silently returning a
# meaningless prediction from 5 duplicate segments.
MIN_FRAMES = NUM_SEGMENTS + NEW_LENGTH

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(
    title="MyHeartRisk Flow Inference API",
    description=(
        "Serves the TSN optical-flow model for MI-vs-Normal echocardiogram risk "
        "scoring. Research prototype -- not a clinical diagnostic device."
    ),
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to the real webapp origin(s) before production use
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None


def get_model() -> TSN_HMCQU:
    global _model
    if _model is None:
        model = TSN_HMCQU(1, NUM_SEGMENTS, "Flow", base_model="resnet101",
                           consensus_type="avg", dropout=0.5, partial_bn=False)
        state_dict = torch.load(CHECKPOINT_PATH, map_location="cpu")["state_dict"]
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        model.eval()
        model.to(DEVICE)
        _model = model
    return _model


def _read_frames_from_dicom(raw_bytes: bytes) -> list[np.ndarray]:
    ds = pydicom.dcmread(io.BytesIO(raw_bytes))
    video = ds.pixel_array
    if video.ndim < 3:
        raise ValueError("DICOM file has no multi-frame pixel data")
    frames = []
    for frame in video:
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            frame = frame[..., :3]
        frames.append(frame)
    return frames


def _read_frames_from_video(raw_bytes: bytes, suffix: str) -> list[np.ndarray]:
    # cv2.VideoCapture needs a real file path, not an in-memory buffer.
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            raise ValueError("Could not decode video file")
        frames = []
        while True:
            ok, frame = cap.read()  # already BGR
            if not ok:
                break
            frames.append(frame)
        cap.release()
    return frames


def _letterbox_resize(frame_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """Matches preprocess_mimic.py: pad to square, then resize with INTER_AREA."""
    h, w = frame_bgr.shape[:2]
    max_dim = max(h, w)
    top = (max_dim - h) // 2
    bottom = max_dim - h - top
    left = (max_dim - w) // 2
    right = max_dim - w - left
    squared = cv2.copyMakeBorder(frame_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return cv2.resize(squared, (size, size), interpolation=cv2.INTER_AREA)


def _compute_flow(frames_bgr: list[np.ndarray]) -> tuple[dict, dict]:
    """Farneback optical flow between consecutive frames, matching extract_flow.py
    exactly (same params/clipping bound). Returns 1-indexed {idx: PIL 'L' image}
    dicts for x/y, where idx i is the flow between frame i-1 and frame i.
    Note: unlike training (which round-trips through JPEG on disk), this stays
    in-memory, so values are marginally higher-fidelity than what the model saw
    during training -- not expected to matter, not corrected for.
    """
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    flow_x, flow_y = {}, {}
    for i in range(1, len(gray)):
        flow = cv2.calcOpticalFlowFarneback(
            gray[i - 1], gray[i], None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        fx = np.clip(flow[..., 0], -FLOW_BOUND, FLOW_BOUND)
        fy = np.clip(flow[..., 1], -FLOW_BOUND, FLOW_BOUND)
        fx_img = ((fx + FLOW_BOUND) * (255.0 / (2 * FLOW_BOUND))).astype(np.uint8)
        fy_img = ((fy + FLOW_BOUND) * (255.0 / (2 * FLOW_BOUND))).astype(np.uint8)
        flow_x[i] = Image.fromarray(fx_img, mode="L")
        flow_y[i] = Image.fromarray(fy_img, mode="L")
    return flow_x, flow_y


def _load_flow_pair(flow_x: dict, flow_y: dict, idx: int) -> list:
    # Mirrors dataset.py's TSNDataSet._load_image fallback: flow only exists up
    # to num_frames-1, so the boundary frame duplicates the previous flow pair.
    if idx not in flow_x:
        idx = max(1, idx - 1)
    return [flow_x[idx], flow_y[idx]]


def _sample_segment_starts(num_frames: int) -> list[int]:
    # Identical formula to dataset.py's TSNDataSet._get_test_indices/_get_val_indices.
    tick = (num_frames - NEW_LENGTH + 1) / float(NUM_SEGMENTS)
    return [int(tick / 2.0 + tick * x) + 1 for x in range(NUM_SEGMENTS)]


def _build_input_tensor(frames_bgr: list[np.ndarray], model: TSN_HMCQU) -> torch.Tensor:
    resized = [_letterbox_resize(f) for f in frames_bgr]
    flow_x, flow_y = _compute_flow(resized)
    num_frames = len(resized)

    images = []
    for start in _sample_segment_starts(num_frames):
        p = start
        for _ in range(NEW_LENGTH):
            images.extend(_load_flow_pair(flow_x, flow_y, p))
            if p < num_frames:
                p += 1

    transform = torchvision.transforms.Compose([
        GroupScale(int(model.crop_size)),
        GroupCenterCrop(model.crop_size),
        Stack(roll=False),
        ToTorchFormatTensor(div=True),
        GroupNormalize(model.input_mean, model.input_std),
    ])
    tensor = transform(images)
    return tensor.unsqueeze(0)


class PredictResponse(BaseModel):
    risk_score: float
    prediction_default_threshold: int
    prediction_optimal_threshold: int
    default_threshold: float = DEFAULT_THRESHOLD
    optimal_threshold: float = OPTIMAL_THRESHOLD
    num_frames_received: int
    disclaimer: str = (
        "Research prototype, not a clinical diagnostic device. "
        "See documentation/REPORT.md for full validation methodology and limitations."
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {
        "modality": "Flow",
        "architecture": "resnet101 (TSN, 5 segments, average consensus)",
        "task": "Binary MI-vs-Normal classification from apical 4-chamber echo video",
        "checkpoint": os.path.basename(CHECKPOINT_PATH),
        "this_checkpoint_test_auc": THIS_CHECKPOINT_TEST_AUC,
        "seeded_mean_test_auc": SEEDED_MEAN_TEST_AUC,
        "seeded_std_test_auc": SEEDED_STD_TEST_AUC,
        "seeded_n": SEEDED_N,
        "default_threshold": DEFAULT_THRESHOLD,
        "optimal_threshold_youdens_j": OPTIMAL_THRESHOLD,
        "threshold_note": (
            "Both operating points are reported; this project deliberately does not "
            "prescribe one as the deployment default -- the sensitivity/specificity "
            "trade-off (missed MI vs. false alarm) is a clinical judgment call. "
            "See REPORT.md, 'Next Training' item 1."
        ),
        "min_frames_required": MIN_FRAMES,
        "disclaimer": "Research prototype, not a clinical diagnostic device.",
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    filename = (file.filename or "").lower()

    try:
        if filename.endswith(".dcm") or file.content_type == "application/dicom":
            frames = _read_frames_from_dicom(raw)
        elif filename.endswith((".mp4", ".avi", ".mov", ".mkv")):
            frames = _read_frames_from_video(raw, os.path.splitext(filename)[1])
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Upload a .dcm DICOM file or a standard video (.mp4/.avi/.mov/.mkv).",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read video/DICOM file: {exc}")

    if len(frames) < MIN_FRAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Video has only {len(frames)} frames; at least {MIN_FRAMES} are needed for a reliable prediction.",
        )

    model = get_model()
    with torch.no_grad():
        tensor = _build_input_tensor(frames, model).to(DEVICE)
        score = torch.sigmoid(model(tensor)).item()

    return PredictResponse(
        risk_score=score,
        prediction_default_threshold=int(score >= DEFAULT_THRESHOLD),
        prediction_optimal_threshold=int(score >= OPTIMAL_THRESHOLD),
        num_frames_received=len(frames),
    )
