"""
=============================================================================
MediaPipe Eyeball Gaze & Head/Neck Pose Tracking Service
=============================================================================
Tracks:
1. Eyeball Gaze Direction (following the exact iris-in-eye ratio algorithm):
   - Left eye landmarks: 33 (outer), 133 (inner), 159 (upper lid), 145 (lower lid), 468 (iris)
   - Right eye landmarks: 362 (inner), 263 (outer), 386 (upper lid), 374 (lower lid), 473 (iris)
   - Classifies: Center, Looking Left, Looking Right, Looking Up, Looking Down
   - Per-session rolling buffer (maxlen=6) for stable gaze & directional counters
2. Head / Neck Pose (3D Yaw, Pitch, Roll in degrees):
   - Computed from MediaPipe FaceLandmarker 4x4 facial transformation matrix
     (or OpenCV solvePnP on 3D face landmarks as fallback)
   - Classifies: Center, Head Turned Left/Right, Head Tilted Up/Down, Neck Tilted Left/Right

Supports both MediaPipe 1.0+ (mp.tasks.vision.FaceLandmarker) and
MediaPipe 0.10.x (mp.solutions.face_mesh.FaceMesh).
=============================================================================
"""

from collections import Counter, deque
import base64
import logging
import math
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger("gaze_service")

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
APP_MODELS_DIR = APP_DIR / "models"
ROOT_MODELS_DIR = PROJECT_ROOT / "models"

FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Gaze deviation thresholds (exact match to specification)
H_THRESHOLD = 0.12
V_THRESHOLD = 0.18
GAZE_BUFFER_LEN = 6
WINDOW_SECONDS = 20.0

# Head / Neck pose deviation thresholds (in degrees)
YAW_THRESHOLD_DEG = 18.0
PITCH_UP_THRESHOLD_DEG = 16.0
PITCH_DOWN_THRESHOLD_DEG = -15.0
ROLL_THRESHOLD_DEG = 16.0

SESSION_TTL_SECONDS = 600.0
MAX_SESSIONS = 1000

_USE_MP_SOLUTIONS = hasattr(mp, "solutions")

# Canonical 3D face model points for OpenCV solvePnP fallback
_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (landmark 1)
        (0.0, -330.0, -65.0),     # Chin (landmark 152)
        (-225.0, 170.0, -135.0),  # Left eye outer corner (landmark 33)
        (225.0, 170.0, -135.0),   # Right eye outer corner (landmark 263)
        (-150.0, -150.0, -125.0), # Left mouth corner (landmark 61)
        (150.0, -150.0, -125.0),  # Right mouth corner (landmark 291)
    ],
    dtype=np.float64,
)

_MODEL_LOCK = threading.RLock()
_LANDMARKER = None
_LANDMARKER_READY = False
_LANDMARKER_ERROR: Optional[str] = None

_SESSION_LOCK = threading.Lock()
_SESSIONS: Dict[str, Dict[str, Any]] = {}


def _resolve_face_landmarker_model_path() -> Path:
    for directory in (APP_MODELS_DIR, ROOT_MODELS_DIR):
        existing = directory / "face_landmarker.task"
        if existing.exists():
            return existing
    APP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = APP_MODELS_DIR / "face_landmarker.task"
    logger.info("Downloading MediaPipe FaceLandmarker model to %s...", target)
    urllib.request.urlretrieve(FACE_LANDMARKER_MODEL_URL, target)
    logger.info("Downloaded MediaPipe FaceLandmarker model successfully.")
    return target


def warmup_gaze_model() -> Dict[str, Any]:
    """Load the MediaPipe FaceLandmarker / FaceMesh model once into memory."""
    global _LANDMARKER, _LANDMARKER_READY, _LANDMARKER_ERROR
    with _MODEL_LOCK:
        if _LANDMARKER is not None and _LANDMARKER_READY:
            return {"mediapipe_gaze": True}

        try:
            if _USE_MP_SOLUTIONS:
                _LANDMARKER = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            else:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                model_path = _resolve_face_landmarker_model_path()
                options = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                    output_facial_transformation_matrixes=True,
                )
                _LANDMARKER = mp_vision.FaceLandmarker.create_from_options(options)

            _LANDMARKER_READY = True
            _LANDMARKER_ERROR = None
            logger.info("MediaPipe Gaze & Neck Pose model loaded successfully.")
        except Exception as exc:
            _LANDMARKER = None
            _LANDMARKER_READY = False
            _LANDMARKER_ERROR = str(exc)
            logger.error("Failed to load MediaPipe Gaze model: %s", exc)

        return {"mediapipe_gaze": _LANDMARKER_READY}


def get_gaze_model_status() -> Dict[str, Any]:
    return {
        "ready": _LANDMARKER_READY,
        "backend": "solutions.face_mesh" if _USE_MP_SOLUTIONS else "tasks.face_landmarker",
        "error": _LANDMARKER_ERROR,
    }


def _decode_base64_bgr(image_b64: str, max_dim: int = 640) -> np.ndarray:
    if not image_b64 or not isinstance(image_b64, str):
        raise ValueError("Empty or invalid base64 image string.")
    payload = image_b64.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    img_bytes = base64.b64decode(payload)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("Could not decode image bytes.")
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(
            img,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return img


def get_gaze_values(landmarks: Any) -> Tuple[float, float]:
    """
    Compute normalized iris horizontal (h_pos) and vertical (v_pos) ratios in [0, 1]
    using the exact MediaPipe eye + iris landmarks (33, 133, 159, 145, 468) and
    averaging with the other eye (362, 263, 386, 374, 473) when available.
    """
    n = len(landmarks)
    h_vals: List[float] = []
    v_vals: List[float] = []

    # Eye 1 (PDF landmarks: 33, 133, 159, 145, iris 468)
    if n > 468:
        left_eye_left = landmarks[33].x
        left_eye_right = landmarks[133].x
        left_iris_x = landmarks[468].x
        eye_width = left_eye_right - left_eye_left
        if abs(eye_width) > 1e-5:
            h_vals.append((left_iris_x - left_eye_left) / eye_width)

        upper_lid = landmarks[159].y
        lower_lid = landmarks[145].y
        left_iris_y = landmarks[468].y
        eye_height = lower_lid - upper_lid
        if abs(eye_height) > 1e-5:
            v_vals.append((left_iris_y - upper_lid) / eye_height)

    # Eye 2 (symmetric pair: 362, 263, 386, 374, iris 473)
    if n > 473:
        right_eye_left = landmarks[362].x
        right_eye_right = landmarks[263].x
        right_iris_x = landmarks[473].x
        r_width = right_eye_right - right_eye_left
        if abs(r_width) > 1e-5:
            h_vals.append((right_iris_x - right_eye_left) / r_width)

        r_upper = landmarks[386].y
        r_lower = landmarks[374].y
        right_iris_y = landmarks[473].y
        r_height = r_lower - r_upper
        if abs(r_height) > 1e-5:
            v_vals.append((right_iris_y - r_upper) / r_height)

    h_pos = float(np.mean(h_vals)) if h_vals else 0.5
    v_pos = float(np.mean(v_vals)) if v_vals else 0.5
    return h_pos, v_pos


def classify_gaze(h_pos: float, v_pos: float) -> Tuple[str, float]:
    """
    Classify eyeball gaze direction relative to center (0.5, 0.5) using
    H_THRESHOLD=0.12 and V_THRESHOLD=0.18.
    Returns (direction_label, confidence_score).
    """
    h_deviation = h_pos - 0.5  # negative = right, positive = left
    v_deviation = v_pos - 0.5  # negative = up, positive = down

    h_strength = abs(h_deviation) / H_THRESHOLD
    v_strength = abs(v_deviation) / V_THRESHOLD

    if h_strength < 1.0 and v_strength < 1.0:
        conf = round(float(np.clip(1.0 - max(h_strength, v_strength) * 0.25, 0.70, 0.99)), 2)
        return "Center", conf

    dominant_strength = max(h_strength, v_strength)
    conf = round(float(np.clip(0.68 + (dominant_strength - 1.0) * 0.22, 0.70, 0.98)), 2)

    if h_strength >= v_strength:
        return ("Looking Right" if h_deviation < 0 else "Looking Left"), conf
    return ("Looking Down" if v_deviation > 0 else "Looking Up"), conf


def _rotation_matrix_to_euler_deg(rot_mat: np.ndarray) -> Tuple[float, float, float]:
    """Convert 3x3 rotation matrix to (yaw, pitch, roll) in degrees."""
    sy = math.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(rot_mat[2, 1], rot_mat[2, 2])
        yaw = math.atan2(-rot_mat[2, 0], sy)
        roll = math.atan2(rot_mat[1, 0], rot_mat[0, 0])
    else:
        pitch = math.atan2(-rot_mat[1, 2], rot_mat[1, 1])
        yaw = math.atan2(-rot_mat[2, 0], sy)
        roll = 0.0
    return (
        round(math.degrees(yaw), 1),
        round(math.degrees(pitch), 1),
        round(math.degrees(roll), 1),
    )


def estimate_neck_head_pose(
    landmarks: Any,
    img_w: int,
    img_h: int,
    transform_matrix: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Estimate 3D Head / Neck orientation (yaw, pitch, roll in degrees) and
    classify direction (Center, Head Turned Left/Right, Head Tilted Up/Down,
    Neck Tilted Left/Right).
    """
    yaw, pitch, roll = 0.0, 0.0, 0.0

    if transform_matrix is not None and transform_matrix.shape == (4, 4):
        rot = transform_matrix[:3, :3].astype(np.float64)
        yaw, pitch, roll = _rotation_matrix_to_euler_deg(rot)
    elif len(landmarks) > 291:
        image_points = np.array(
            [
                (landmarks[1].x * img_w, landmarks[1].y * img_h),
                (landmarks[152].x * img_w, landmarks[152].y * img_h),
                (landmarks[33].x * img_w, landmarks[33].y * img_h),
                (landmarks[263].x * img_w, landmarks[263].y * img_h),
                (landmarks[61].x * img_w, landmarks[61].y * img_h),
                (landmarks[291].x * img_w, landmarks[291].y * img_h),
            ],
            dtype=np.float64,
        )
        focal_length = float(img_w)
        center = (img_w / 2.0, img_h / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        ok, rot_vec, _ = cv2.solvePnP(
            _MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok:
            rot_mat, _ = cv2.Rodrigues(rot_vec)
            yaw, pitch, roll = _rotation_matrix_to_euler_deg(rot_mat)

    # Determine dominant head/neck movement
    yaw_ratio = abs(yaw) / YAW_THRESHOLD_DEG
    pitch_ratio = (
        abs(pitch) / PITCH_UP_THRESHOLD_DEG
        if pitch >= 0
        else abs(pitch) / abs(PITCH_DOWN_THRESHOLD_DEG)
    )
    roll_ratio = abs(roll) / ROLL_THRESHOLD_DEG

    max_ratio = max(yaw_ratio, pitch_ratio, roll_ratio)
    if max_ratio < 1.0:
        direction = "Center"
        deviated = False
        confidence = round(float(np.clip(1.0 - max_ratio * 0.25, 0.75, 0.99)), 2)
    else:
        deviated = True
        confidence = round(float(np.clip(0.72 + (max_ratio - 1.0) * 0.20, 0.74, 0.98)), 2)
        if yaw_ratio >= pitch_ratio and yaw_ratio >= roll_ratio:
            direction = "Head Turned Right" if yaw > 0 else "Head Turned Left"
        elif pitch_ratio >= roll_ratio:
            direction = "Head Tilted Up" if pitch > 0 else "Head Tilted Down"
        else:
            direction = "Neck Tilted Right" if roll > 0 else "Neck Tilted Left"

    return {
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "direction": direction,
        "deviated": deviated,
        "confidence": confidence,
    }


def _update_session_gaze_state(session_id: Optional[str], raw_gaze: str) -> Tuple[str, Dict[str, int]]:
    """
    Maintain per-session rolling gaze buffer (maxlen=6) and directional movement counts
    matching the 20-second summary window design.
    """
    default_counts = {
        "Looking Down": 0,
        "Looking Up": 0,
        "Looking Left": 0,
        "Looking Right": 0,
    }
    if not session_id:
        return raw_gaze, default_counts

    now = time.monotonic()
    with _SESSION_LOCK:
        # Prune expired sessions
        expired = [
            sid for sid, st in _SESSIONS.items()
            if (now - st["last_seen"]) > SESSION_TTL_SECONDS
        ]
        for sid in expired:
            del _SESSIONS[sid]

        if session_id not in _SESSIONS:
            if len(_SESSIONS) >= MAX_SESSIONS:
                oldest = min(_SESSIONS.items(), key=lambda item: item[1]["last_seen"])[0]
                del _SESSIONS[oldest]
            _SESSIONS[session_id] = {
                "buffer": deque(maxlen=GAZE_BUFFER_LEN),
                "counts": dict(default_counts),
                "previous_stable": "Center",
                "window_start": now,
                "last_seen": now,
            }

        state = _SESSIONS[session_id]
        state["last_seen"] = now
        state["buffer"].append(raw_gaze)

        # Since exam snapshots arrive every ~3-5s (not 30fps), report immediate off-center
        # gaze when detected while keeping rolling stable gaze for session analytics.
        stable_gaze = Counter(state["buffer"]).most_common(1)[0][0]
        if raw_gaze != "Center" and state["previous_stable"] == "Center":
            if raw_gaze in state["counts"]:
                state["counts"][raw_gaze] += 1
        elif stable_gaze != "Center" and state["previous_stable"] == "Center":
            if stable_gaze in state["counts"]:
                state["counts"][stable_gaze] += 1
        state["previous_stable"] = raw_gaze

        counts_snapshot = dict(state["counts"])
        return stable_gaze, counts_snapshot


def analyze_gaze_and_neck(
    live_image_base64: str,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Analyze a live exam webcam frame with MediaPipe to determine eyeball gaze
    direction and 3D head/neck movement, returning structured proctoring violations
    and candidate warning text.
    """
    if not _LANDMARKER_READY or _LANDMARKER is None:
        warmup_gaze_model()

    if not _LANDMARKER_READY or _LANDMARKER is None:
        return {
            "success": False,
            "face_detected": False,
            "gaze_direction": "Unknown",
            "stable_gaze": "Unknown",
            "h_pos": 0.5,
            "v_pos": 0.5,
            "head_direction": "Unknown",
            "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "deviated": False},
            "gaze_counts": {"Looking Down": 0, "Looking Up": 0, "Looking Left": 0, "Looking Right": 0},
            "warning_message": None,
            "violations": [],
            "error": _LANDMARKER_ERROR or "MediaPipe gaze model not ready",
        }

    bgr = _decode_base64_bgr(live_image_base64, max_dim=640)
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    landmarks = None
    transform_matrix = None

    with _MODEL_LOCK:
        if _USE_MP_SOLUTIONS:
            results = _LANDMARKER.process(rgb)
            if results and results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = _LANDMARKER.detect(mp_image)
            if result and result.face_landmarks:
                landmarks = result.face_landmarks[0]
            if result and result.facial_transformation_matrixes:
                transform_matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)

    if landmarks is None:
        return {
            "success": True,
            "face_detected": False,
            "gaze_direction": "No Face",
            "stable_gaze": "No Face",
            "h_pos": 0.5,
            "v_pos": 0.5,
            "head_direction": "No Face",
            "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "deviated": False},
            "gaze_counts": {"Looking Down": 0, "Looking Up": 0, "Looking Left": 0, "Looking Right": 0},
            "warning_message": "Face not visible! Please keep your face and eyes on the screen.",
            "violations": [],
        }

    h_pos, v_pos = get_gaze_values(landmarks)
    raw_gaze, gaze_conf = classify_gaze(h_pos, v_pos)
    stable_gaze, gaze_counts = _update_session_gaze_state(session_id, raw_gaze)
    head_pose = estimate_neck_head_pose(landmarks, w, h, transform_matrix=transform_matrix)

    violations: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if raw_gaze != "Center":
        violations.append(
            {
                "eventType": "EYE_GAZE_DEVIATION",
                "severity": "HIGH" if raw_gaze in ("Looking Down", "Looking Left", "Looking Right") else "MEDIUM",
                "confidence": gaze_conf,
                "description": (
                    f"MediaPipe Eye Gaze: Candidate eyeball moved away — {raw_gaze} "
                    f"(H: {h_pos:.2f}, V: {v_pos:.2f}, confidence: {int(round(gaze_conf * 100))}%)."
                ),
            }
        )
        warnings.append(f"Keep your eyes on the screen ({raw_gaze})!")

    if head_pose["deviated"]:
        head_dir = head_pose["direction"]
        head_conf = head_pose["confidence"]
        violations.append(
            {
                "eventType": "HEAD_NECK_MOVEMENT",
                "severity": "HIGH" if abs(head_pose["yaw"]) >= 26.0 or abs(head_pose["pitch"]) >= 22.0 else "MEDIUM",
                "confidence": head_conf,
                "description": (
                    f"MediaPipe Head/Neck Pose: {head_dir} "
                    f"(yaw: {head_pose['yaw']}°, pitch: {head_pose['pitch']}°, roll: {head_pose['roll']}°, "
                    f"confidence: {int(round(head_conf * 100))}%)."
                ),
            }
        )
        warnings.append(f"Don't move your head/neck ({head_dir})!")

    warning_message = " ".join(warnings) if warnings else None

    return {
        "success": True,
        "face_detected": True,
        "gaze_direction": raw_gaze,
        "stable_gaze": stable_gaze,
        "h_pos": round(h_pos, 3),
        "v_pos": round(v_pos, 3),
        "gaze_confidence": gaze_conf,
        "gaze_counts": gaze_counts,
        "head_direction": head_pose["direction"],
        "head_pose": head_pose,
        "warning_message": warning_message,
        "violations": violations,
    }
