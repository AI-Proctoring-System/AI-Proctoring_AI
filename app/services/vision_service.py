# app/services/vision_service.py
from collections import deque
import os
from pathlib import Path
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
APP_MODELS_DIR = APP_DIR / "models"
ROOT_MODELS_DIR = PROJECT_ROOT / "models"

CUSTOM_MODEL_PATH = APP_MODELS_DIR / "best.pt"
YOLO_BASE_MODEL_NAME = os.getenv("YOLO_BASE_MODEL", "yolo11m.pt")

BLAZE_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)

# Custom model (app/models/best.pt) — Audio cheating devices ONLY
CUSTOM_PROHIBITED_CLASSES = {
    5: {"label": "earphone", "min_conf": 0.50, "severity": "HIGH"},
    7: {"label": "headset", "min_conf": 0.50, "severity": "HIGH"},
}

# Pre-trained COCO YOLOv11 — Standard prohibited objects & person counting
COCO_PERSON_CLASS_ID = 0
COCO_PERSON_MIN_CONF = 0.55
MIN_PERSON_AREA_RATIO = 0.03  # Ignore tiny background person detections (< 3% of frame)

COCO_PROHIBITED_CLASSES = {
    67: {"label": "cell phone", "min_conf": 0.35, "severity": "CRITICAL"},
    73: {"label": "book", "min_conf": 0.25, "severity": "HIGH"},
    63: {"label": "laptop", "min_conf": 0.40, "severity": "HIGH"},
}

COCO_TARGET_CLASS_IDS = [COCO_PERSON_CLASS_ID, *COCO_PROHIBITED_CLASSES.keys()]
YOLO_IMGSZ = 640

# MediaPipe Face Detection secondary check
MEDIAPIPE_MIN_CONF = 0.65
MIN_FACE_AREA_RATIO = 0.02  # Ignore small background faces (< 2% of frame)

# Temporal smoothing (in-memory per-session sliding window)
SMOOTHING_WINDOW_SIZE = 3
CONSECUTIVE_DETECTIONS_REQUIRED = 2
SESSION_TTL_SECONDS = 300.0
MAX_TRACKED_SESSIONS = 1000


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid image frame."""


def _resolve_base_model_path(model_name: str) -> str:
    candidate = Path(model_name)
    if candidate.exists():
        return str(candidate)
    for directory in (APP_MODELS_DIR, ROOT_MODELS_DIR):
        local_path = directory / model_name
        if local_path.exists():
            return str(local_path)
    return model_name


def _resolve_blazeface_model_path() -> Path:
    for directory in (APP_MODELS_DIR, ROOT_MODELS_DIR):
        existing = directory / "blaze_face_short_range.tflite"
        if existing.exists():
            return existing
    APP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = APP_MODELS_DIR / "blaze_face_short_range.tflite"
    urllib.request.urlretrieve(BLAZE_FACE_MODEL_URL, target)
    return target


def _load_custom_model() -> YOLO | None:
    if not CUSTOM_MODEL_PATH.is_file():
        import logging
        logging.getLogger("vision_service").warning(
            "Custom audio-device YOLO model not found at %s. "
            "Continuing with base YOLOv11 + MediaPipe only.",
            CUSTOM_MODEL_PATH,
        )
        return None
    return YOLO(str(CUSTOM_MODEL_PATH))


def _load_base_model() -> YOLO:
    return YOLO(_resolve_base_model_path(YOLO_BASE_MODEL_NAME))


_USE_MP_SOLUTIONS = hasattr(mp, "solutions")


def _load_face_detector():
    if _USE_MP_SOLUTIONS:
        return mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=MEDIAPIPE_MIN_CONF,
        )

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = _resolve_blazeface_model_path()
    options = mp_vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        min_detection_confidence=MEDIAPIPE_MIN_CONF,
    )
    return mp_vision.FaceDetector.create_from_options(options)


# Singleton / module-level initialization (loaded ONCE at startup, never per request)
custom_yolo_model = _load_custom_model()
base_yolo_model = _load_base_model()
face_detector = _load_face_detector()

# In-memory temporal smoothing state: session_id -> (last_seen_monotonic, deque[set[str]])
_session_lock = threading.Lock()
_session_history: dict[str, tuple[float, deque[set[str]]]] = {}


def _cleanup_expired_sessions(now: float) -> None:
    expired = [
        sid
        for sid, (last_seen, _) in _session_history.items()
        if (now - last_seen) > SESSION_TTL_SECONDS
    ]
    for sid in expired:
        _session_history.pop(sid, None)

    if len(_session_history) > MAX_TRACKED_SESSIONS:
        oldest = sorted(_session_history.items(), key=lambda item: item[1][0])
        overflow = len(_session_history) - MAX_TRACKED_SESSIONS
        for sid, _ in oldest[:overflow]:
            _session_history.pop(sid, None)


def _apply_temporal_smoothing(session_id: str, raw_violations: list[dict]) -> list[dict]:
    """
    Requires at least 2 consecutive detections of the same violation key within
    a 3-frame per-session sliding window before emitting the violation.
    """
    now = time.monotonic()
    keyed_violations: list[tuple[str, dict]] = []
    current_keys: set[str] = set()

    for violation in raw_violations:
        event_type = violation["eventType"]
        if event_type == "UNAUTHORIZED_OBJECT":
            # Extract label prefix before " (" to match across minor confidence fluctuations
            desc = violation["description"]
            label_part = desc.removeprefix("Prohibited item detected: ").split(" (")[0]
            key = f"{event_type}:{label_part}"
        else:
            key = event_type
        keyed_violations.append((key, violation))
        current_keys.add(key)

    with _session_lock:
        _cleanup_expired_sessions(now)
        entry = _session_history.get(session_id)
        if entry is None:
            window: deque[set[str]] = deque(maxlen=SMOOTHING_WINDOW_SIZE)
        else:
            window = entry[1]

        window.append(current_keys)
        _session_history[session_id] = (now, window)

        if len(window) < CONSECUTIVE_DETECTIONS_REQUIRED:
            confirmed_keys: set[str] = set()
        else:
            recent = list(window)[-CONSECUTIVE_DETECTIONS_REQUIRED:]
            confirmed_keys = set.intersection(*recent)

    return [
        v
        for key, v in keyed_violations
        if key.startswith("UNAUTHORIZED_OBJECT:") or key in confirmed_keys
    ]


def clear_session_history(session_id: str | None = None) -> None:
    """Clears temporal smoothing state for one session or all sessions."""
    with _session_lock:
        if session_id is None:
            _session_history.clear()
        else:
            _session_history.pop(session_id, None)


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise InvalidImageError("Empty image payload.")
    nparr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise InvalidImageError("Invalid or unsupported image data.")
    return frame


def _count_mediapipe_faces(rgb_frame: np.ndarray, width: int, height: int) -> int:
    frame_area = width * height
    valid_face_count = 0

    if _USE_MP_SOLUTIONS:
        face_results = face_detector.process(rgb_frame)
        if face_results.detections:
            for detection in face_results.detections:
                bbox = detection.location_data.relative_bounding_box
                face_w = max(0, int(bbox.width * width))
                face_h = max(0, int(bbox.height * height))
                if (face_w * face_h) / frame_area >= MIN_FACE_AREA_RATIO:
                    valid_face_count += 1
    else:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        face_results = face_detector.detect(mp_image)
        if face_results.detections:
            for detection in face_results.detections:
                bbox = detection.bounding_box
                face_w = max(0, int(bbox.width))
                face_h = max(0, int(bbox.height))
                if (face_w * face_h) / frame_area >= MIN_FACE_AREA_RATIO:
                    valid_face_count += 1

    return valid_face_count


def _box_to_int_list(box) -> list[int]:
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def analyze_frame_bytes(image_bytes: bytes, session_id: str | None = None) -> dict:
    """
    Analyzes a single frame in memory using the dual-model YOLOv11 + MediaPipe pipeline.
    Returns results formatted for NestJS LogAiEventDto.
    """
    frame = _decode_image_bytes(image_bytes)
    height, width, _ = frame.shape
    frame_area = width * height

    detected_objects: list[dict] = []
    raw_violations: list[dict] = []

    # 1. Custom model (app/models/best.pt) — Audio cheating devices ONLY (earphone=5, headset=7)
    if custom_yolo_model is not None:
        custom_min_conf = min(cfg["min_conf"] for cfg in CUSTOM_PROHIBITED_CLASSES.values())
        custom_results = custom_yolo_model.predict(
            source=frame,
            classes=list(CUSTOM_PROHIBITED_CLASSES.keys()),
            imgsz=YOLO_IMGSZ,
            conf=custom_min_conf,
            verbose=False,
        )
        for result in custom_results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cfg = CUSTOM_PROHIBITED_CLASSES.get(cls_id)
                if cfg is None or conf < cfg["min_conf"]:
                    continue
                label = cfg["label"]
                conf_rounded = round(conf, 2)
                detected_objects.append({
                    "label": label,
                    "confidence": conf_rounded,
                    "box": _box_to_int_list(box),
                    "source": "custom",
                })
                raw_violations.append({
                    "eventType": "UNAUTHORIZED_OBJECT",
                    "severity": cfg["severity"],
                    "confidence": conf_rounded,
                    "description": f"Prohibited item detected: {label} ({conf_rounded:.2f})",
                })

    # 2. Pre-trained YOLOv11 (COCO) — person(0), laptop(63), cell phone(67), book(73)
    base_min_conf = min(
        COCO_PERSON_MIN_CONF,
        *(cfg["min_conf"] for cfg in COCO_PROHIBITED_CLASSES.values()),
    )
    base_results = base_yolo_model.predict(
        source=frame,
        classes=COCO_TARGET_CLASS_IDS,
        imgsz=YOLO_IMGSZ,
        conf=base_min_conf,
        verbose=False,
    )

    yolo_persons = 0
    for result in base_results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            coords = _box_to_int_list(box)

            if cls_id == COCO_PERSON_CLASS_ID:
                if conf < COCO_PERSON_MIN_CONF:
                    continue
                box_w = max(0, coords[2] - coords[0])
                box_h = max(0, coords[3] - coords[1])
                if (box_w * box_h) / frame_area >= MIN_PERSON_AREA_RATIO:
                    yolo_persons += 1
                continue

            cfg = COCO_PROHIBITED_CLASSES.get(cls_id)
            if cfg is None or conf < cfg["min_conf"]:
                continue
            label = cfg["label"]
            conf_rounded = round(conf, 2)
            detected_objects.append({
                "label": label,
                "confidence": conf_rounded,
                "box": coords,
                "source": "coco",
            })
            raw_violations.append({
                "eventType": "UNAUTHORIZED_OBJECT",
                "severity": cfg["severity"],
                "confidence": conf_rounded,
                "description": f"Prohibited item detected: {label} ({conf_rounded:.2f})",
            })

    # 3. MediaPipe Face Detection secondary check + combined person count
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mediapipe_faces = _count_mediapipe_faces(rgb_frame, width, height)
    person_count = max(yolo_persons, mediapipe_faces)

    if person_count == 0:
        raw_violations.append({
            "eventType": "NO_PERSON",
            "severity": "CRITICAL",
            "confidence": 0.95,
            "description": "Candidate is absent or no person is visible.",
        })
    elif person_count > 1:
        raw_violations.append({
            "eventType": "MULTIPLE_PERSONS",
            "severity": "HIGH",
            "confidence": 0.90,
            "description": f"Multiple people detected in frame ({person_count} persons).",
        })

    # 4. Optional per-session temporal smoothing
    if session_id:
        violations = _apply_temporal_smoothing(session_id, raw_violations)
    else:
        violations = raw_violations

    return {
        "status": "VIOLATION" if violations else "OK",
        "person_count": person_count,
        "detected_objects": detected_objects,
        "violations": violations,
    }


def detect_objects(image_path: str) -> list:
    """
    Backward-compatible helper: detects prohibited objects from an image file path.
    """
    image_bytes = Path(image_path).read_bytes()
    result = analyze_frame_bytes(image_bytes)
    return result["detected_objects"]


def count_persons(image_path: str) -> int:
    """
    Backward-compatible helper: counts persons in an image file path.
    """
    image_bytes = Path(image_path).read_bytes()
    result = analyze_frame_bytes(image_bytes)
    return result["person_count"]
