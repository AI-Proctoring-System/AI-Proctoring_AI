"""
High-Accuracy Facial Verification & Proctoring Service.

Uses pre-trained state-of-the-art deep learning models:
- Face Detection & 5-Point Landmark Alignment: RetinaFace (with MTCNN fallback)
- Face Recognition Ensemble (512-D L2-normalized embeddings):
    1. ArcFace (ResNet-100 pretrained on MS1MV2)
    2. Facenet512 (Inception-ResNet-v1 pretrained on VGGFace2)
- Anti-Spoofing / Liveness: MiniFASNet (FasNet) + multi-frame micro-motion check
"""

import os
import sys

# Ensure UTF-8 console encoding on Windows so DeepFace logging never hits cp1252 errors
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("PYTHONUTF8", "1")

import base64
import logging
import math
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from deepface import DeepFace

logger = logging.getLogger("face_service")

# ---------------------------------------------------------------------------
# Tuned Decision Thresholds (Cosine Distance on L2-normalized 512-D vectors)
# ---------------------------------------------------------------------------
# ID Card photo vs Live Webcam (accounts for print/lamination/age/lighting domain gap)
ARCFACE_ID_THRESHOLD = 0.76        # Printed/laminated ID vs live webcam (impostors typically > 0.85)
FACENET512_ID_THRESHOLD = 0.54     # Printed/laminated ID vs live webcam (impostors typically > 0.68)

# Live Webcam vs Verified Live Baseline (continuous exam monitoring)
ARCFACE_LIVE_THRESHOLD = 0.64
FACENET512_LIVE_THRESHOLD = 0.42

# Fast primary detector (OpenCV YuNet runs in ~15-30ms on CPU with 5-point landmarks, vs RetinaFace ~3-8s)
PRIMARY_LIVE_DETECTOR = "yunet"
PRIMARY_ID_DETECTOR = "yunet"
FALLBACK_ID_DETECTOR = "retinaface"

# Minimum face detection confidence & size
MIN_ID_FACE_CONFIDENCE = 0.65
MIN_LIVE_FACE_CONFIDENCE = 0.70
MIN_ID_FACE_PIXELS = 28
MIN_LIVE_FACE_PIXELS = 40

# Anti-spoofing threshold (MiniFASNet score in [0, 1])
MIN_ANTISPOOF_SCORE = 0.40

# Thread lock for TensorFlow / Keras inference safety under concurrent requests
_MODEL_LOCK = threading.RLock()
_MODELS_READY = False
_MODEL_STATUS: Dict[str, Any] = {
    "yunet": False,
    "ArcFace": False,
    "Facenet512": False,
    "Fasnet": False,
}


def warmup_models() -> Dict[str, Any]:
    """Pre-load essential pretrained ML models into memory so requests execute quickly."""
    global _MODELS_READY
    with _MODEL_LOCK:
        specs = [
            ("face_detector", PRIMARY_LIVE_DETECTOR),
            ("facial_recognition", "Facenet512"),
            ("facial_recognition", "ArcFace"),
            ("spoofing", "Fasnet"),
        ]
        for task, name in specs:
            if _MODEL_STATUS.get(name):
                continue
            try:
                logger.info("Loading pretrained model: %s (%s)...", name, task)
                DeepFace.build_model(model_name=name, task=task)
                _MODEL_STATUS[name] = True
                logger.info("Loaded pretrained model: %s", name)
            except Exception as exc:
                logger.error("Failed to load model %s (%s): %s", name, task, exc)
                _MODEL_STATUS[name] = False

        _MODELS_READY = bool(
            _MODEL_STATUS.get(PRIMARY_LIVE_DETECTOR)
            and _MODEL_STATUS.get("ArcFace")
            and _MODEL_STATUS.get("Facenet512")
        )
        return dict(_MODEL_STATUS)


def get_model_status() -> Dict[str, Any]:
    """Return readiness of pretrained models."""
    return {
        "ready": _MODELS_READY,
        "models": dict(_MODEL_STATUS),
    }


# ---------------------------------------------------------------------------
# Image Encoding / Decoding & Preprocessing Helpers
# ---------------------------------------------------------------------------

def decode_base64_image(image_b64: str, max_dim: int = 1600) -> np.ndarray:
    """Decode a base64 string or data URL into an OpenCV BGR numpy array."""
    if not image_b64 or not isinstance(image_b64, str):
        raise ValueError("Empty or invalid base64 image string.")

    payload = image_b64.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(payload)
    except Exception as exc:
        raise ValueError(f"Failed to decode base64 image: {exc}") from exc

    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("Decoded bytes could not be parsed as a valid image.")

    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(
            img,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return img


def encode_image_to_data_url(bgr_img: np.ndarray, quality: int = 88, max_dim: int = 512) -> str:
    """Encode an OpenCV BGR image as a JPEG base64 data URL."""
    img = bgr_img
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("Failed to encode image to JPEG.")
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def enhance_id_card_image(bgr_img: np.ndarray) -> np.ndarray:
    """
    Apply LAB-space CLAHE contrast normalization and mild unsharp masking.
    Helps RetinaFace detect small printed/laminated faces under webcam glare.
    """
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Mild unsharp mask to improve edge clarity on printed ID card portraits
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(enhanced, 1.35, gaussian, -0.35, 0)
    return sharpened


def crop_normalized_roi(
    bgr_img: np.ndarray, roi: Optional[Dict[str, float]], pad: float = 0.04
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Crop an image to a normalized ROI {x, y, width, height} in [0, 1]."""
    if not roi:
        return bgr_img, (0, 0)

    h, w = bgr_img.shape[:2]
    x = float(roi.get("x", 0.0))
    y = float(roi.get("y", 0.0))
    rw = float(roi.get("width", 1.0))
    rh = float(roi.get("height", 1.0))

    if rw <= 0.05 or rh <= 0.05:
        return bgr_img, (0, 0)

    x1 = max(0, int(math.floor((x - pad) * w)))
    y1 = max(0, int(math.floor((y - pad) * h)))
    x2 = min(w, int(math.ceil((x + rw + pad) * w)))
    y2 = min(h, int(math.ceil((y + rh + pad) * h)))

    if (x2 - x1) < 60 or (y2 - y1) < 60:
        return bgr_img, (0, 0)

    return bgr_img[y1:y2, x1:x2].copy(), (x1, y1)


def crop_face_with_margin(
    bgr_img: np.ndarray, facial_area: Dict[str, Any], margin: float = 0.28
) -> np.ndarray:
    """Crop a face region with natural portrait padding for display/storage."""
    h, w = bgr_img.shape[:2]
    fx = int(facial_area.get("x", 0))
    fy = int(facial_area.get("y", 0))
    fw = int(facial_area.get("w", 0))
    fh = int(facial_area.get("h", 0))

    pad_x = int(fw * margin)
    pad_y = int(fh * margin)
    x1 = max(0, fx - pad_x)
    y1 = max(0, fy - int(pad_y * 1.15))
    x2 = min(w, fx + fw + pad_x)
    y2 = min(h, fy + fh + pad_y)
    if x2 <= x1 or y2 <= y1:
        return bgr_img
    return bgr_img[y1:y2, x1:x2].copy()


def assess_face_quality(face_bgr: np.ndarray) -> Dict[str, Any]:
    """Evaluate face crop sharpness, brightness, contrast, and resolution."""
    h, w = face_bgr.shape[:2]
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

    # Resize to fixed scale for resolution-invariant sharpness evaluation
    norm_gray = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    warnings: List[str] = []
    if min(w, h) < 48:
        warnings.append("ID photo is small — hold the ID card closer to the camera for higher accuracy.")
    if sharpness < 25.0:
        warnings.append("Image appears slightly blurry — hold steady while capturing.")
    if brightness < 55.0:
        warnings.append("Lighting is dark — move to a brighter area.")
    elif brightness > 225.0:
        warnings.append("Glare or overexposure detected — tilt the ID card slightly away from light.")
    if contrast < 22.0:
        warnings.append("Low contrast detected on face photo.")

    # Composite 0-100 quality score
    sharp_score = min(100.0, (sharpness / 120.0) * 100.0)
    bright_score = max(0.0, 100.0 - abs(brightness - 130.0) * 0.9)
    size_score = min(100.0, (min(w, h) / 112.0) * 100.0)
    overall = round(0.45 * sharp_score + 0.30 * bright_score + 0.25 * size_score, 1)

    return {
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "face_width": int(w),
        "face_height": int(h),
        "score": overall,
        "warnings": warnings,
    }


def _rotate_image(bgr_img: np.ndarray, angle: int) -> np.ndarray:
    if angle == 90:
        return cv2.rotate(bgr_img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(bgr_img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(bgr_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr_img


# ---------------------------------------------------------------------------
# Embedding, Distance & Calibration Math
# ---------------------------------------------------------------------------

def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return vec / norm


def cosine_distance(emb1: List[float], emb2: List[float]) -> float:
    """Compute cosine distance (1 - cosine_similarity) in [0, 2]."""
    v1 = _l2_normalize(np.asarray(emb1, dtype=np.float64))
    v2 = _l2_normalize(np.asarray(emb2, dtype=np.float64))
    sim = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return float(1.0 - sim)


def calibrated_similarity_pct(distance: float, threshold: float) -> float:
    """
    Convert a cosine distance into an intuitive, calibrated 0-100% similarity score:
    - distance == 0.0 -> 100%
    - distance == threshold -> 70%
    - distance >= threshold * 1.65 -> <= 15%
    """
    if distance <= 0.0:
        return 100.0
    if distance <= threshold:
        # Smooth linear-ish mapping from [0, threshold] -> [100, 70]
        score = 100.0 - (distance / threshold) * 30.0
    else:
        # Exponential decay past the decision boundary
        excess = (distance - threshold) / max(0.15, threshold)
        score = 70.0 * math.exp(-2.1 * excess)
    return round(float(np.clip(score, 0.0, 100.0)), 2)


def _compute_embedding_from_aligned_face(face_rgb_float: np.ndarray, model_name: str) -> List[float]:
    """
    Generate an L2-normalized embedding from an already-detected & aligned face image
    returned by DeepFace.extract_faces (which is float64 in [0, 1], RGB).
    """
    face_uint8_bgr = cv2.cvtColor(
        np.clip(face_rgb_float * 255.0, 0, 255).astype(np.uint8),
        cv2.COLOR_RGB2BGR,
    )
    with _MODEL_LOCK:
        reps = DeepFace.represent(
            img_path=face_uint8_bgr,
            model_name=model_name,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
            l2_normalize=True,
        )
    if not reps or "embedding" not in reps[0]:
        raise RuntimeError(f"Failed to compute {model_name} embedding.")
    vec = _l2_normalize(np.asarray(reps[0]["embedding"], dtype=np.float64))
    return [round(float(x), 6) for x in vec.tolist()]


def _extract_faces_safe(
    bgr_img: np.ndarray,
    detector_backend: str = "retinaface",
    anti_spoofing: bool = False,
    align: bool = True,
    expand_percentage: int = 0,
) -> List[Dict[str, Any]]:
    """Run DeepFace.extract_faces under the model lock and return normalized results."""
    with _MODEL_LOCK:
        try:
            faces = DeepFace.extract_faces(
                img_path=bgr_img,
                detector_backend=detector_backend,
                enforce_detection=False,
                align=align,
                expand_percentage=expand_percentage,
                anti_spoofing=anti_spoofing,
            )
        except Exception as exc:
            logger.warning("extract_faces (%s, anti_spoofing=%s) failed: %s", detector_backend, anti_spoofing, exc)
            if anti_spoofing:
                # Retry without anti_spoofing if FasNet encountered an edge-case crop error
                try:
                    faces = DeepFace.extract_faces(
                        img_path=bgr_img,
                        detector_backend=detector_backend,
                        enforce_detection=False,
                        align=align,
                        expand_percentage=expand_percentage,
                        anti_spoofing=False,
                    )
                except Exception as exc2:
                    logger.warning("extract_faces (%s, anti_spoofing=False) retry failed: %s", detector_backend, exc2)
                    return []
            else:
                return []

    valid: List[Dict[str, Any]] = []
    for f in faces or []:
        conf = float(f.get("confidence", 0.0) or 0.0)
        area = f.get("facial_area") or {}
        fw = int(area.get("w", 0))
        fh = int(area.get("h", 0))
        if conf <= 0.0 or fw <= 0 or fh <= 0:
            continue
        valid.append(f)
    return valid


# ---------------------------------------------------------------------------
# Head Pose Estimation from 5-Point Facial Landmarks
# ---------------------------------------------------------------------------

def estimate_head_pose(landmarks: Any) -> Dict[str, Any]:
    """
    Estimate approximate head pose (yaw, pitch, roll in degrees) from
    RetinaFace / facial area landmarks (left_eye, right_eye, nose).
    """
    if isinstance(landmarks, dict):
        left_eye = landmarks.get("left_eye")
        right_eye = landmarks.get("right_eye")
        nose = landmarks.get("nose")
    elif isinstance(landmarks, list) and len(landmarks) >= 3:
        left_eye, right_eye, nose = landmarks[0], landmarks[1], landmarks[2]
    else:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "looking_away": False}

    if not left_eye or not right_eye:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "looking_away": False}

    lx, ly = float(left_eye[0]), float(left_eye[1])
    rx, ry = float(right_eye[0]), float(right_eye[1])

    # Ensure left_eye is the smaller X coordinate in image space
    if lx > rx:
        lx, ly, rx, ry = rx, ry, lx, ly

    dx = max(1.0, rx - lx)
    dy = ry - ly
    roll_deg = math.degrees(math.atan2(dy, dx))

    yaw_deg = 0.0
    pitch_deg = 0.0
    if nose:
        nx, ny = float(nose[0]), float(nose[1])
        eye_mid_x = 0.5 * (lx + rx)
        eye_mid_y = 0.5 * (ly + ry)
        # Normalized horizontal offset of nose relative to eye center
        yaw_ratio = (nx - eye_mid_x) / (0.5 * dx)
        yaw_deg = float(np.clip(yaw_ratio * 45.0, -75.0, 75.0))

        # Typical frontal nose vertical drop below eye line is ~0.48-0.65 * inter-ocular distance
        nose_drop_ratio = (ny - eye_mid_y) / dx
        pitch_deg = float(np.clip((nose_drop_ratio - 0.55) * 70.0, -60.0, 60.0))

    looking_away = abs(yaw_deg) > 36.0 or abs(pitch_deg) > 32.0
    return {
        "yaw": round(yaw_deg, 1),
        "pitch": round(pitch_deg, 1),
        "roll": round(roll_deg, 1),
        "looking_away": looking_away,
    }


# ---------------------------------------------------------------------------
# 1. ID Card Face Extraction Pipeline
# ---------------------------------------------------------------------------

def extract_id_card_face(
    image_base64: str,
    roi: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Detect, align, quality-check, and extract the portrait photo from an ID card
    held up to the webcam (or uploaded), returning the cropped ID face image and
    pretrained ArcFace + Facenet512 512-D embeddings.
    """
    full_img = decode_base64_image(image_base64, max_dim=960)
    cropped_img, _ = crop_normalized_roi(full_img, roi, pad=0.05)

    # Keep cropped ID card bounded for fast CPU RetinaFace inference without losing portrait detail
    ch, cw = cropped_img.shape[:2]
    if max(ch, cw) > 760:
        s = 760.0 / float(max(ch, cw))
        cropped_img = cv2.resize(
            cropped_img,
            (int(round(cw * s)), int(round(ch * s))),
            interpolation=cv2.INTER_AREA,
        )

    # Search order (fast MediaPipe first ~20ms/call, RetinaFace only as fallback):
    # 1) Fast MediaPipe on original -> enhanced -> 90/270 rotations
    # 2) RetinaFace fallback on original -> enhanced if MediaPipe found nothing
    # 3) If ROI was provided and no face was found inside it, fall back to full frame
    candidates_to_try: List[Tuple[str, np.ndarray, str, int]] = [
        ("roi_original_mp", cropped_img, PRIMARY_ID_DETECTOR, 0),
        ("roi_enhanced_mp", enhance_id_card_image(cropped_img), PRIMARY_ID_DETECTOR, 0),
        ("roi_rot90_mp", _rotate_image(cropped_img, 90), PRIMARY_ID_DETECTOR, 90),
        ("roi_rot270_mp", _rotate_image(cropped_img, 270), PRIMARY_ID_DETECTOR, 270),
        ("roi_original_rf", cropped_img, FALLBACK_ID_DETECTOR, 0),
        ("roi_enhanced_rf", enhance_id_card_image(cropped_img), FALLBACK_ID_DETECTOR, 0),
    ]
    if roi is not None:
        full_small = full_img
        fh, fw = full_small.shape[:2]
        if max(fh, fw) > 640:
            s = 640.0 / float(max(fh, fw))
            full_small = cv2.resize(
                full_small,
                (int(round(fw * s)), int(round(fh * s))),
                interpolation=cv2.INTER_AREA,
            )
        candidates_to_try.append(("full_enhanced_mp", enhance_id_card_image(full_small), PRIMARY_ID_DETECTOR, 0))

    best_face: Optional[Dict[str, Any]] = None
    best_source_img: Optional[np.ndarray] = None
    detector_used = PRIMARY_ID_DETECTOR
    rotation_applied = 0
    used_full_fallback = False

    for label, img_variant, backend, angle in candidates_to_try:
        detected = _extract_faces_safe(
            img_variant,
            detector_backend=backend,
            anti_spoofing=False,
            align=True,
            expand_percentage=10,
        )
        qualified = [
            f for f in detected
            if float(f.get("confidence", 0.0)) >= MIN_ID_FACE_CONFIDENCE
            and min(
                int((f.get("facial_area") or {}).get("w", 0)),
                int((f.get("facial_area") or {}).get("h", 0)),
            ) >= MIN_ID_FACE_PIXELS
        ]
        if not qualified:
            continue

        # On an ID card, select the primary portrait face (largest area * confidence).
        # If we fell back to the full webcam frame and there are 2 faces (candidate + ID card),
        # the smaller face is typically the ID card portrait if the candidate's face is also in frame.
        if label.startswith("full_") and len(qualified) >= 2:
            qualified.sort(
                key=lambda f: int(f["facial_area"]["w"]) * int(f["facial_area"]["h"])
            )
            # Pick the smaller clear face (the printed ID portrait) rather than the huge live face
            chosen = qualified[0]
            used_full_fallback = True
        else:
            chosen = max(
                qualified,
                key=lambda f: (
                    int(f["facial_area"]["w"])
                    * int(f["facial_area"]["h"])
                    * float(f.get("confidence", 0.0))
                ),
            )
            used_full_fallback = label.startswith("full_")

        best_face = chosen
        best_source_img = img_variant
        detector_used = backend
        rotation_applied = angle
        break

    if best_face is None or best_source_img is None:
        return {
            "success": False,
            "code": "ID_FACE_NOT_FOUND",
            "message": (
                "Could not detect a clear face photo on the ID card. "
                "Hold the ID card flat inside the frame, reduce glare, and ensure the portrait photo is clearly visible."
            ),
        }

    facial_area = best_face["facial_area"]
    face_confidence = round(float(best_face.get("confidence", 0.0)), 4)

    # Portrait crop for UI display & recruiter audit
    display_crop = crop_face_with_margin(best_source_img, facial_area, margin=0.30)
    quality = assess_face_quality(display_crop)
    if used_full_fallback:
        quality["warnings"].append(
            "ID card was detected outside the guide box. Please confirm the extracted photo is your ID card portrait."
        )

    # Extract high-accuracy 512-D embeddings from the RetinaFace-aligned face
    aligned_face = best_face["face"]
    emb_arcface = _compute_embedding_from_aligned_face(aligned_face, "ArcFace")
    emb_facenet512 = _compute_embedding_from_aligned_face(aligned_face, "Facenet512")

    extracted_face_url = encode_image_to_data_url(display_crop, quality=90, max_dim=320)
    id_card_preview_url = encode_image_to_data_url(cropped_img, quality=80, max_dim=640)

    return {
        "success": True,
        "code": "ID_FACE_EXTRACTED",
        "message": "ID card portrait extracted successfully. Please confirm it looks clear before live verification.",
        "extracted_face_image": extracted_face_url,
        "id_card_preview_image": id_card_preview_url,
        "face_confidence": face_confidence,
        "detector_used": detector_used,
        "rotation_applied": rotation_applied,
        "face_box": {
            "x": int(facial_area.get("x", 0)),
            "y": int(facial_area.get("y", 0)),
            "w": int(facial_area.get("w", 0)),
            "h": int(facial_area.get("h", 0)),
        },
        "quality": quality,
        "embeddings": {
            "arcface": emb_arcface,
            "facenet512": emb_facenet512,
        },
    }


# ---------------------------------------------------------------------------
# 2. Live Face Verification + Anti-Spoofing Pipeline
# ---------------------------------------------------------------------------

def _check_multi_frame_liveness(frames_bgr: List[np.ndarray]) -> Tuple[bool, float]:
    """
    Verify natural micro-motion across sequential webcam frames to block
    frozen-frame or static image injection attacks.
    Returns (passed, motion_score).
    """
    if len(frames_bgr) < 2:
        return True, 1.0

    diffs: List[float] = []
    prev_gray = cv2.resize(
        cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY), (160, 120)
    )
    for frame in frames_bgr[1:]:
        curr_gray = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120)
        )
        diff = float(np.mean(cv2.absdiff(prev_gray, curr_gray)))
        diffs.append(diff)
        prev_gray = curr_gray

    avg_diff = float(np.mean(diffs)) if diffs else 1.0
    # Real live webcams ALWAYS have sensor noise + micro-movement (avg_diff > 0.35)
    # Identical injected static images have avg_diff == 0.0
    passed = avg_diff >= 0.25
    return passed, round(avg_diff, 3)


def verify_id_against_live(
    live_image_base64: str,
    id_embeddings: Optional[Dict[str, List[float]]] = None,
    id_face_image_base64: Optional[str] = None,
    live_frames_base64: Optional[List[str]] = None,
    enforce_liveness: bool = True,
) -> Dict[str, Any]:
    """
    Verify that the live person on camera matches the extracted ID card photo
    using RetinaFace alignment, ArcFace + Facenet512 ensemble, and MiniFASNet
    anti-spoofing + multi-frame liveness checks.
    """
    # Step 1: Ensure we have the ID card reference embeddings
    if id_embeddings and id_embeddings.get("arcface") and id_embeddings.get("facenet512"):
        ref_arc = id_embeddings["arcface"]
        ref_fn = id_embeddings["facenet512"]
    elif id_face_image_base64:
        extracted = extract_id_card_face(id_face_image_base64, roi=None)
        if not extracted.get("success"):
            return {
                "success": False,
                "verified": False,
                "code": "INVALID_REFERENCE_ID",
                "reason": extracted.get("message", "Could not extract face from reference ID image."),
            }
        ref_arc = extracted["embeddings"]["arcface"]
        ref_fn = extracted["embeddings"]["facenet512"]
    else:
        return {
            "success": False,
            "verified": False,
            "code": "MISSING_ID_REFERENCE",
            "reason": "Reference ID card photo or embeddings must be provided.",
        }

    # Step 2: Decode live webcam image(s)
    live_bgr = decode_base64_image(live_image_base64, max_dim=480)
    extra_frames_bgr: List[np.ndarray] = [live_bgr]
    for fb64 in (live_frames_base64 or [])[:2]:
        try:
            extra_frames_bgr.append(decode_base64_image(fb64, max_dim=320))
        except Exception:
            pass

    # Step 3: Detect faces in live webcam frame (fast MediaPipe first, RetinaFace fallback)
    detected = _extract_faces_safe(
        live_bgr,
        detector_backend=PRIMARY_LIVE_DETECTOR,
        anti_spoofing=enforce_liveness,
        align=True,
        expand_percentage=10,
    )
    qualified = [
        f for f in detected
        if float(f.get("confidence", 0.0)) >= MIN_LIVE_FACE_CONFIDENCE
        and min(
            int((f.get("facial_area") or {}).get("w", 0)),
            int((f.get("facial_area") or {}).get("h", 0)),
        ) >= MIN_LIVE_FACE_PIXELS
    ]
    if not qualified:
        detected = _extract_faces_safe(
            live_bgr,
            detector_backend=FALLBACK_ID_DETECTOR,
            anti_spoofing=enforce_liveness,
            align=True,
            expand_percentage=10,
        )
        qualified = [
            f for f in detected
            if float(f.get("confidence", 0.0)) >= MIN_LIVE_FACE_CONFIDENCE
            and min(
                int((f.get("facial_area") or {}).get("w", 0)),
                int((f.get("facial_area") or {}).get("h", 0)),
            ) >= MIN_LIVE_FACE_PIXELS
        ]

    if len(qualified) == 0:
        return {
            "success": True,
            "verified": False,
            "match_passed": False,
            "liveness_passed": False,
            "face_count": 0,
            "similarity_score": 0.0,
            "face_match_confidence": 0.0,
            "code": "NO_FACE_DETECTED",
            "reason": "No face detected in live camera. Please center your face in the oval frame with good lighting.",
        }

    if len(qualified) > 1:
        return {
            "success": True,
            "verified": False,
            "match_passed": False,
            "liveness_passed": False,
            "face_count": len(qualified),
            "similarity_score": 0.0,
            "face_match_confidence": 0.0,
            "code": "MULTIPLE_FACES_DETECTED",
            "reason": f"Detected {len(qualified)} faces in camera. Only the candidate may be present during verification.",
        }

    live_face = qualified[0]
    facial_area = live_face["facial_area"]
    live_crop = crop_face_with_margin(live_bgr, facial_area, margin=0.30)
    live_face_url = encode_image_to_data_url(live_crop, quality=88, max_dim=320)
    head_pose = estimate_head_pose(facial_area)

    # Step 4: Liveness & Anti-Spoofing Verification
    is_real_fasnet = live_face.get("is_real", True)
    antispoof_raw = float(live_face.get("antispoof_score", 0.90) or 0.90)
    motion_passed, motion_score = _check_multi_frame_liveness(extra_frames_bgr)

    if enforce_liveness:
        fasnet_passed = bool(is_real_fasnet) and antispoof_raw >= MIN_ANTISPOOF_SCORE
        liveness_passed = fasnet_passed and motion_passed
    else:
        liveness_passed = True

    # Step 5: Compute Dual-Model Pretrained Embeddings (ArcFace + Facenet512)
    # Also evaluate horizontally flipped live face (flip-TTA) to handle webcam mirroring/asymmetry
    aligned_live = live_face["face"]
    aligned_live_flipped = np.ascontiguousarray(aligned_live[:, ::-1, :])

    live_arc = _compute_embedding_from_aligned_face(aligned_live, "ArcFace")
    live_fn = _compute_embedding_from_aligned_face(aligned_live, "Facenet512")

    dist_arc = cosine_distance(ref_arc, live_arc)
    dist_fn = cosine_distance(ref_fn, live_fn)

    # If either model is borderline, check horizontally flipped live face and take the better match
    if dist_arc > ARCFACE_ID_THRESHOLD * 0.90 or dist_fn > FACENET512_ID_THRESHOLD * 0.90:
        live_arc_flip = _compute_embedding_from_aligned_face(aligned_live_flipped, "ArcFace")
        live_fn_flip = _compute_embedding_from_aligned_face(aligned_live_flipped, "Facenet512")
        dist_arc_flip = cosine_distance(ref_arc, live_arc_flip)
        dist_fn_flip = cosine_distance(ref_fn, live_fn_flip)
        if dist_arc_flip < dist_arc:
            dist_arc = dist_arc_flip
            live_arc = live_arc_flip
        if dist_fn_flip < dist_fn:
            dist_fn = dist_fn_flip
            live_fn = live_fn_flip

    sim_arc = calibrated_similarity_pct(dist_arc, ARCFACE_ID_THRESHOLD)
    sim_fn = calibrated_similarity_pct(dist_fn, FACENET512_ID_THRESHOLD)

    arc_pass = dist_arc <= ARCFACE_ID_THRESHOLD
    fn_pass = dist_fn <= FACENET512_ID_THRESHOLD
    combined_ratio = (
        0.50 * (dist_arc / ARCFACE_ID_THRESHOLD)
        + 0.50 * (dist_fn / FACENET512_ID_THRESHOLD)
    )

    # Balanced cross-domain (ID card vs live webcam) ensemble rule:
    # - Both ArcFace and Facenet512 pass independently, OR
    # - Either model is a strong match and the other does not strongly reject, OR
    # - Combined normalized ratio <= 0.98 with neither model strongly disagreeing
    match_passed = bool(
        (arc_pass and fn_pass)
        or (
            (dist_arc <= ARCFACE_ID_THRESHOLD * 0.88 or dist_fn <= FACENET512_ID_THRESHOLD * 0.85)
            and dist_arc <= ARCFACE_ID_THRESHOLD + 0.08
            and dist_fn <= FACENET512_ID_THRESHOLD + 0.10
        )
        or (
            combined_ratio <= 0.98
            and dist_arc <= ARCFACE_ID_THRESHOLD + 0.06
            and dist_fn <= FACENET512_ID_THRESHOLD + 0.08
        )
    )

    # Weighted calibrated similarity score & overall confidence (0-100)
    similarity_score = round(0.55 * sim_arc + 0.45 * sim_fn, 2)
    det_conf_pct = float(live_face.get("confidence", 0.95)) * 100.0
    face_match_confidence = round(
        float(np.clip(0.85 * similarity_score + 0.15 * det_conf_pct, 0.0, 100.0)),
        2,
    )

    verified = bool(match_passed and liveness_passed)

    if verified:
        code = "IDENTITY_VERIFIED"
        reason = (
            f"Identity verified successfully (Similarity: {similarity_score:.1f}%, "
            f"ArcFace & FaceNet512 ensemble matched, Liveness passed)."
        )
    elif not match_passed:
        code = "IDENTITY_MISMATCH"
        reason = (
            f"Face does not match the ID card photo (Similarity: {similarity_score:.1f}%). "
            "Ensure you are using your own ID card, look straight at the camera, and improve lighting."
        )
    elif not motion_passed:
        code = "LIVENESS_FAILED_STATIC"
        reason = "Static or frozen camera frame detected. Please ensure a live webcam feed is active."
    else:
        code = "LIVENESS_FAILED_SPOOF"
        reason = (
            f"Liveness / anti-spoofing check failed (score: {antispoof_raw * 100:.1f}%). "
            "Please verify with your live face in natural lighting — screens or printed photos are not allowed."
        )

    return {
        "success": True,
        "verified": verified,
        "match_passed": match_passed,
        "liveness_passed": liveness_passed,
        "antispoof_score": round(antispoof_raw * 100.0, 2),
        "motion_score": motion_score,
        "face_count": 1,
        "similarity_score": similarity_score,
        "face_match_confidence": face_match_confidence,
        "code": code,
        "reason": reason,
        "head_pose": head_pose,
        "live_face_image": live_face_url,
        "models": {
            "arcface": {
                "distance": round(dist_arc, 4),
                "threshold": ARCFACE_ID_THRESHOLD,
                "similarity": sim_arc,
                "verified": arc_pass,
            },
            "facenet512": {
                "distance": round(dist_fn, 4),
                "threshold": FACENET512_ID_THRESHOLD,
                "similarity": sim_fn,
                "verified": fn_pass,
            },
        },
        "live_embeddings": {
            "arcface": live_arc,
            "facenet512": live_fn,
        },
    }


# ---------------------------------------------------------------------------
# 3. Continuous Live Exam Proctoring Monitor
# ---------------------------------------------------------------------------

def monitor_exam_frame(
    live_image_base64: str,
    reference_embeddings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Analyze a periodic webcam snapshot during an active exam:
    - Detect missing candidate (NO_FACE_DETECTED)
    - Detect extra people in frame (MULTIPLE_FACES_DETECTED)
    - Re-verify candidate identity against verified live + ID card embeddings (IDENTITY_MISMATCH)
    - Detect sustained head pose deviation (HEAD_POSE_DEVIATION)
    """
    live_bgr = decode_base64_image(live_image_base64, max_dim=480)
    detected = _extract_faces_safe(
        live_bgr,
        detector_backend=PRIMARY_LIVE_DETECTOR,
        anti_spoofing=False,
        align=True,
        expand_percentage=10,
    )
    qualified = [
        f for f in detected
        if float(f.get("confidence", 0.0)) >= 0.70
        and min(
            int((f.get("facial_area") or {}).get("w", 0)),
            int((f.get("facial_area") or {}).get("h", 0)),
        ) >= 36
    ]

    violations: List[Dict[str, Any]] = []

    if len(qualified) == 0:
        violations.append({
            "eventType": "NO_FACE_DETECTED",
            "severity": "HIGH",
            "confidence": 0.95,
            "description": "Candidate face is not visible in the webcam frame during active exam.",
        })
        return {
            "success": True,
            "status": "VIOLATION",
            "face_count": 0,
            "identity_verified": False,
            "similarity_score": 0.0,
            "head_pose": None,
            "violations": violations,
        }

    if len(qualified) > 1:
        violations.append({
            "eventType": "MULTIPLE_FACES_DETECTED",
            "severity": "CRITICAL",
            "confidence": 0.96,
            "description": f"Detected {len(qualified)} people in the camera frame during active exam.",
        })
        return {
            "success": True,
            "status": "VIOLATION",
            "face_count": len(qualified),
            "identity_verified": False,
            "similarity_score": 0.0,
            "head_pose": None,
            "violations": violations,
        }

    live_face = qualified[0]
    head_pose = estimate_head_pose(live_face.get("facial_area") or {})

    # Check head gaze / pose deviation
    if head_pose.get("looking_away"):
        violations.append({
            "eventType": "HEAD_POSE_DEVIATION",
            "severity": "MEDIUM",
            "confidence": 0.85,
            "description": (
                f"Candidate looked away from the screen "
                f"(yaw: {head_pose['yaw']}°, pitch: {head_pose['pitch']}°)."
            ),
        })

    # Re-verify candidate identity against stored embeddings
    identity_verified = True
    similarity_score = 100.0

    if reference_embeddings:
        live_ref_arc = reference_embeddings.get("live_arcface")
        live_ref_fn = reference_embeddings.get("live_facenet512")
        id_ref_arc = reference_embeddings.get("id_arcface")
        id_ref_fn = reference_embeddings.get("id_facenet512")

        aligned_face = live_face["face"]
        curr_arc = _compute_embedding_from_aligned_face(aligned_face, "ArcFace")

        # Fast primary check using ArcFace against live baseline (and ID card fallback)
        d_live_arc = cosine_distance(live_ref_arc, curr_arc) if live_ref_arc else 1.0
        d_id_arc = cosine_distance(id_ref_arc, curr_arc) if id_ref_arc else 1.0

        sim_live = calibrated_similarity_pct(d_live_arc, ARCFACE_LIVE_THRESHOLD) if live_ref_arc else 0.0
        sim_id = calibrated_similarity_pct(d_id_arc, ARCFACE_ID_THRESHOLD) if id_ref_arc else 0.0
        similarity_score = round(max(sim_live, sim_id), 2)

        arc_matched = (
            (live_ref_arc is not None and d_live_arc <= ARCFACE_LIVE_THRESHOLD)
            or (id_ref_arc is not None and d_id_arc <= ARCFACE_ID_THRESHOLD)
        )

        if not arc_matched and (live_ref_fn or id_ref_fn):
            # Confirm potential impersonator with Facenet512 before raising CRITICAL alert!
            curr_fn = _compute_embedding_from_aligned_face(aligned_face, "Facenet512")
            d_live_fn = cosine_distance(live_ref_fn, curr_fn) if live_ref_fn else 1.0
            d_id_fn = cosine_distance(id_ref_fn, curr_fn) if id_ref_fn else 1.0

            fn_matched = (
                (live_ref_fn is not None and d_live_fn <= FACENET512_LIVE_THRESHOLD)
                or (id_ref_fn is not None and d_id_fn <= FACENET512_ID_THRESHOLD)
            )
            sim_fn_best = max(
                calibrated_similarity_pct(d_live_fn, FACENET512_LIVE_THRESHOLD) if live_ref_fn else 0.0,
                calibrated_similarity_pct(d_id_fn, FACENET512_ID_THRESHOLD) if id_ref_fn else 0.0,
            )
            similarity_score = round(0.55 * similarity_score + 0.45 * sim_fn_best, 2)

            if not fn_matched:
                identity_verified = False
                violations.append({
                    "eventType": "IDENTITY_MISMATCH",
                    "severity": "CRITICAL",
                    "confidence": round(float(np.clip(1.0 - (similarity_score / 100.0), 0.5, 0.99)), 2),
                    "description": (
                        f"Person in front of camera does not match verified candidate identity "
                        f"(Similarity: {similarity_score:.1f}%)."
                    ),
                })
        elif not arc_matched:
            identity_verified = False
            violations.append({
                "eventType": "IDENTITY_MISMATCH",
                "severity": "CRITICAL",
                "confidence": round(float(np.clip(1.0 - (similarity_score / 100.0), 0.5, 0.99)), 2),
                "description": (
                    f"Person in front of camera does not match verified candidate identity "
                    f"(Similarity: {similarity_score:.1f}%)."
                ),
            })

    return {
        "success": True,
        "status": "VIOLATION" if violations else "OK",
        "face_count": 1,
        "identity_verified": identity_verified,
        "similarity_score": similarity_score,
        "head_pose": head_pose,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Legacy File-Path Wrappers (preserved for backward compatibility)
# ---------------------------------------------------------------------------

def verify_identity(reference_image_path: str, live_image_path: str) -> Dict[str, Any]:
    """Verifies if the live image file matches the reference ID image file."""
    with open(reference_image_path, "rb") as f1:
        ref_b64 = base64.b64encode(f1.read()).decode("ascii")
    with open(live_image_path, "rb") as f2:
        live_b64 = base64.b64encode(f2.read()).decode("ascii")
    return verify_id_against_live(
        live_image_base64=live_b64,
        id_face_image_base64=ref_b64,
        enforce_liveness=True,
    )


def detect_face(image_path: str) -> Dict[str, Any]:
    """Detects faces in an image file and returns bounding boxes and landmarks."""
    img = cv2.imread(image_path)
    if img is None:
        return {"face_count": 0, "faces": []}
    faces = _extract_faces_safe(img, detector_backend="retinaface", anti_spoofing=False)
    results = []
    for f in faces:
        area = f.get("facial_area") or {}
        results.append({
            "confidence": round(float(f.get("confidence", 0.0)), 4),
            "facial_area": area,
            "head_pose": estimate_head_pose(area),
        })
    return {"face_count": len(results), "faces": results}
