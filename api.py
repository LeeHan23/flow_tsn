"""FastAPI inference service for the Flow-modality TSN_HMCQU model -- this
project's best single-model result (this checkpoint, seed 42 of the 3-seed
reproducibility campaign, held-out test AUC 0.8761; seeded-campaign mean
0.8684 +/- 0.0093, n=3 -- see REPORT.md).

Accepts a single echo video (DICOM .dcm, or a standard video file:
mp4/avi/mov/mkv), reproduces the exact preprocessing pipeline used for
training/eval (letterbox-resize to 224x224, Farneback optical flow, TSN's
5-segment sampling), and returns a Platt-calibrated risk score plus
predictions at both the default (0.5) and Youden's-J optimal (0.4137, validation-selected)
thresholds -- both fit on the raw model score, then reported here in the
same calibrated-probability scale as risk_score. Both operating points are
reported because this project deliberately does not prescribe one as "the"
deployment default -- see REPORT.md, "Next Training" item 1.

The raw sigmoid output is not a calibrated probability: training uses a
WeightedRandomSampler to balance classes in every batch, so the raw score
reflects a 50/50 prior rather than this population's true ~85% MI
prevalence (mean raw score 0.70 vs. true prevalence 0.854 on this
checkpoint's own test set). risk_score below is Platt-scaled -- fit via
fit_platt_scaling.py on this checkpoint's validation predictions
(predictions_val_seeded42.csv), verified on its test predictions
(predictions_test_seeded42.csv: Brier 0.143 -> 0.096, AUC unchanged at
0.8761, since Platt scaling is a monotonic transform that doesn't change
ranking or any decision, only what the number means).

NOT a clinical diagnostic device. Research prototype only.

Run:
    mamba run -n mimic uvicorn api:app --host 0.0.0.0 --port 8000

Interactive docs for webapp developers (Swagger UI):
    http://localhost:8000/docs
"""
import hashlib
import io
import logging
import math
import os
import tempfile

import cv2
import numpy as np
import pydicom
import torch
import torchvision
from fastapi import Depends, FastAPI, File, HTTPException, Request, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from PIL import Image
from pydantic import BaseModel

from models import TSN_HMCQU
from transforms import GroupCenterCrop, GroupNormalize, GroupScale, Stack, ToTorchFormatTensor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

CHECKPOINT_PATH = os.environ.get(
    "FLOW_CHECKPOINT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_point", "seeded42_flow_model_best.pth.tar"),
)
NUM_SEGMENTS = 5
NEW_LENGTH = 5  # Flow's per-segment temporal window, must match models.py TSN_HMCQU
FLOW_BOUND = 20.0  # must match extract_flow.py's Farneback clipping bound
DEFAULT_THRESHOLD = 0.5
# Youden's-J on predictions_val_seeded42.csv only (operating_points.py). The
# earlier 0.7057 in LOGS/train_seeded42_autorun.log came from the test set's
# own ROC curve -- that eval ran 2026-07-24, before the leakage fix.
OPTIMAL_THRESHOLD = 0.4137

# Platt scaling: maps the raw sigmoid score to a calibrated probability.
# Fit via fit_platt_scaling.py on predictions_val_seeded42.csv (n=408),
# verified on predictions_test_seeded42.csv (Brier 0.143 -> 0.096, AUC
# unchanged at 0.8761 -- monotonic transform, ranking/decisions untouched).
PLATT_COEF = 4.1965
PLATT_INTERCEPT = -0.6809


def _apply_platt(score: float) -> float:
    return 1.0 / (1.0 + math.exp(-(PLATT_COEF * score + PLATT_INTERCEPT)))


# Calibrated equivalents of the raw-score thresholds above, for display only
# -- the actual decision still compares the raw score to the raw threshold
# (identical outcome, since _apply_platt is monotonic), but every number
# shown to a caller should live on the same calibrated scale as risk_score.
DEFAULT_THRESHOLD_CALIBRATED = _apply_platt(DEFAULT_THRESHOLD)
OPTIMAL_THRESHOLD_CALIBRATED = _apply_platt(OPTIMAL_THRESHOLD)

THIS_CHECKPOINT_TEST_AUC = 0.8761
SEEDED_MEAN_TEST_AUC = 0.8684
SEEDED_STD_TEST_AUC = 0.0093
SEEDED_N = 3
# Below this, dataset.py's own sampling formula degenerates to all-zero offsets
# (see TSNDataSet._get_val_indices) -- reject rather than silently returning a
# meaningless prediction from 5 duplicate segments.
MIN_FRAMES = NUM_SEGMENTS + NEW_LENGTH
# Above this many frames, truncate rather than decoding the whole file into
# memory -- an unbounded upload/frame count is a CPU/memory DoS vector, and
# the model only ever samples NUM_SEGMENTS*NEW_LENGTH frames regardless.
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", 2000))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", 200 * 1024 * 1024))  # 200 MB

# Comma-separated list of allowed webapp origins, e.g. "https://myheartrisk.app".
# Default-deny (empty) rather than "*" -- set this env var before production use.
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]

# Shared-secret API key for /predict and /model-info (/health stays open for
# load-balancer probes). Unset (dev default) disables auth entirely -- set
# the API_KEY env var to require callers to send a matching X-API-Key header.
# A static key is right-sized for a single-model service; a real multi-tenant
# deployment should sit behind a proper auth gateway instead.
API_KEY = os.environ.get("API_KEY")
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(supplied_key: str = Security(_api_key_header)):
    if API_KEY and supplied_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")
    return True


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
    allow_origins=ALLOWED_ORIGINS,  # default-deny; set ALLOWED_ORIGINS env var before production use
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_checkpoint_hash_cache: dict[str, str] = {}


def _checkpoint_sha256() -> str | None:
    """Content hash of the served checkpoint file, for verifying exactly which
    weights a deployed instance is running without a full model registry."""
    if not os.path.isfile(CHECKPOINT_PATH):
        return None
    if CHECKPOINT_PATH not in _checkpoint_hash_cache:
        h = hashlib.sha256()
        with open(CHECKPOINT_PATH, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _checkpoint_hash_cache[CHECKPOINT_PATH] = h.hexdigest()
    return _checkpoint_hash_cache[CHECKPOINT_PATH]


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
    for frame in video[:MAX_FRAMES]:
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
        while len(frames) < MAX_FRAMES:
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
    risk_score: float  # Platt-calibrated probability, not the raw sigmoid output
    prediction_default_threshold: int
    prediction_optimal_threshold: int
    default_threshold: float = DEFAULT_THRESHOLD_CALIBRATED
    optimal_threshold: float = OPTIMAL_THRESHOLD_CALIBRATED
    num_frames_received: int
    disclaimer: str = (
        "Research prototype, not a clinical diagnostic device. "
        "See documentation/REPORT.md for full validation methodology and limitations."
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info", dependencies=[Depends(require_api_key)])
def model_info():
    return {
        "modality": "Flow",
        "architecture": "resnet101 (TSN, 5 segments, average consensus)",
        "task": "Binary MI-vs-Normal classification from apical 4-chamber echo video",
        "checkpoint": os.path.basename(CHECKPOINT_PATH),
        "checkpoint_sha256": _checkpoint_sha256(),
        "this_checkpoint_test_auc": THIS_CHECKPOINT_TEST_AUC,
        "seeded_mean_test_auc": SEEDED_MEAN_TEST_AUC,
        "seeded_std_test_auc": SEEDED_STD_TEST_AUC,
        "seeded_n": SEEDED_N,
        "default_threshold": DEFAULT_THRESHOLD_CALIBRATED,
        "optimal_threshold_youdens_j": OPTIMAL_THRESHOLD_CALIBRATED,
        "threshold_note": (
            "Both operating points are reported; this project deliberately does not "
            "prescribe one as the deployment default -- the sensitivity/specificity "
            "trade-off (missed MI vs. false alarm) is a clinical judgment call. "
            "See REPORT.md, 'Next Training' item 1."
        ),
        "min_frames_required": MIN_FRAMES,
        "disclaimer": "Research prototype, not a clinical diagnostic device.",
    }


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
async def predict(request: Request, file: UploadFile = File(...)):
    content_length = request.headers.get("content-length")
    if content_length is not None and int(content_length) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Upload exceeds max size of {MAX_UPLOAD_BYTES} bytes.")

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Upload exceeds max size of {MAX_UPLOAD_BYTES} bytes.")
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
    calibrated_score = _apply_platt(score)

    # Structured audit line -- deliberately no raw file/pixel content, to
    # avoid incidentally logging PHI into the application log.
    logger.info(
        "predict client=%s filename=%s num_frames=%d raw_score=%.4f risk_score=%.4f "
        "pred_default=%d pred_optimal=%d",
        request.client.host if request.client else "unknown",
        filename, len(frames), score, calibrated_score,
        int(score >= DEFAULT_THRESHOLD), int(score >= OPTIMAL_THRESHOLD),
    )

    return PredictResponse(
        risk_score=calibrated_score,
        prediction_default_threshold=int(score >= DEFAULT_THRESHOLD),
        prediction_optimal_threshold=int(score >= OPTIMAL_THRESHOLD),
        num_frames_received=len(frames),
    )
