"""
=============================================================================
Module 2: Identity Verification System (Face Recognition)
=============================================================================
This module provides biometric identity verification for online exam candidates
using 128-dimensional facial encodings.

Key Features:
1. Reference Registration:
   - Extracts 128-d face encoding vector from candidate CNIC / Student ID / Reference photo.
   - Validates that exactly one clear human face is present (flags 0 faces or multiple faces).
2. Live Webcam Verification with 5-Second Countdown:
   - Opens interactive OpenCV webcam feed with face-guide overlay.
   - Displays Urdu/English guidance: "Please look directly at the camera / Camera ki taraf dekhein".
   - 5-second countdown timer before automated capture, with 'C' key instant capture support.
   - Compares live face encoding against reference using tolerance=0.50.
3. Continuous In-Exam Re-Verification:
   - Performs periodic re-verification checks (every N seconds) to prevent candidate impersonation
     or seat abandonment during active exams.
4. Robust Production Fallbacks:
   - Supports file paths, base64 strings, raw bytes, and numpy frames.
   - Graceful fallback and error diagnostics for missing webcams, lighting issues, and multiple faces.
=============================================================================
"""

import os
import io
import time
import base64
import logging
import threading
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
from pathlib import Path
from dataclasses import dataclass, field

import cv2
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [IdentityVerifier] %(message)s"
)
logger = logging.getLogger("IdentityVerifier")

# Import project configuration
from config import config, FaceConfig, DATA_DIR


@dataclass
class FaceVerificationResult:
    """Biometric identity verification outcome."""
    is_verified: bool
    confidence_score: float         # 0.0 to 100.0%
    distance: float                 # Euclidean face distance (lower means closer match)
    tolerance: float                # Configured threshold (default: 0.50)
    faces_detected_count: int       # Number of faces detected in test frame
    message: str                    # User-friendly diagnostic message
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_verified": self.is_verified,
            "confidence_score": round(self.confidence_score, 2),
            "distance": round(self.distance, 4),
            "tolerance": self.tolerance,
            "faces_detected_count": self.faces_detected_count,
            "message": self.message,
            "timestamp": round(self.timestamp, 3)
        }


@dataclass
class EncodingResult:
    """Face feature extraction result."""
    success: bool
    encoding: Optional[np.ndarray] = None
    face_count: int = 0
    bounding_box: Optional[Tuple[int, int, int, int]] = None  # (top, right, bottom, left)
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "has_encoding": self.encoding is not None,
            "face_count": self.face_count,
            "bounding_box": self.bounding_box,
            "error_message": self.error_message
        }


class IdentityVerifier:
    """
    Production-ready Face Recognition & Identity Verification Engine.
    """

    def __init__(self, custom_config: Optional[FaceConfig] = None):
        self.config = custom_config or config.face
        self.tolerance = self.config.tolerance
        self.countdown_seconds = self.config.countdown_seconds
        self.camera_index = self.config.camera_index

        # Active re-verification session threads
        self._active_reverify_sessions: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

        # Engine backend resolution
        self._engine_type = self._detect_backend_engine()

    def _detect_backend_engine(self) -> str:
        """Determines whether face_recognition or DeepFace/OpenCV is available."""
        try:
            import face_recognition
            logger.info("Using 'face_recognition' (dlib 128-d) as biometric engine.")
            return "face_recognition"
        except (ImportError, SystemExit, Exception) as exc:
            logger.warning("'face_recognition' unavailable (%s). Checking for DeepFace fallback.", exc)
            try:
                import deepface
                logger.info("Using 'DeepFace' (Facenet 128-d) as biometric engine fallback.")
                return "deepface"
            except (ImportError, SystemExit, Exception) as exc2:
                logger.warning("DeepFace unavailable (%s). Using OpenCV DNN/Haar fallback.", exc2)
                return "opencv_fallback"

    def load_image_to_rgb(self, image_input: Union[str, Path, bytes, np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """
        Loads an image from various input types and converts it to standard RGB uint8 format.
        
        Args:
            image_input: File path, bytes, Base64 string, or OpenCV BGR numpy array.
            
        Returns:
            Tuple[Optional[np.ndarray], Optional[str]]: (RGB numpy array, error_message)
        """
        try:
            # Case 1: Already numpy array (e.g. from cv2.imread or webcam frame)
            if isinstance(image_input, np.ndarray):
                if len(image_input.shape) == 2:  # Grayscale
                    rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
                elif image_input.shape[2] == 4:  # BGRA
                    rgb = cv2.cvtColor(image_input, cv2.COLOR_BGRA2RGB)
                elif image_input.shape[2] == 3:  # BGR
                    rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
                else:
                    return None, "Unsupported numpy array shape for image."
                return rgb, None

            # Case 2: Base64 string
            if isinstance(image_input, str) and (image_input.startswith("data:image") or len(image_input) > 200 and not os.path.exists(image_input)):
                if "," in image_input:
                    image_input = image_input.split(",", 1)[1]
                image_bytes = base64.b64decode(image_input)
                nparr = np.frombuffer(image_bytes, np.uint8)
                bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if bgr is None:
                    return None, "Failed to decode base64 image string."
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None

            # Case 3: Raw bytes
            if isinstance(image_input, bytes):
                nparr = np.frombuffer(image_input, np.uint8)
                bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if bgr is None:
                    return None, "Failed to decode image from raw bytes."
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None

            # Case 4: File Path
            if isinstance(image_input, (str, Path)):
                file_path = str(image_input)
                if not os.path.exists(file_path):
                    return None, f"Image file not found at path: {file_path}"
                bgr = cv2.imread(file_path)
                if bgr is None:
                    return None, f"Failed to read image from file: {file_path}"
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None

            return None, "Unsupported image input format."

        except Exception as e:
            logger.error(f"Error loading image: {e}")
            return None, f"Image loading error: {str(e)}"

    def extract_face_encoding(self, image_input: Union[str, Path, bytes, np.ndarray]) -> EncodingResult:
        """
        Detects faces in the image and extracts the 128-d biometric encoding vector.
        Ensures exactly 1 face is present for reference photo registration.
        
        Args:
            image_input: Reference or live candidate image.
            
        Returns:
            EncodingResult: Extraction status, 128-d encoding array, and face bounding box.
        """
        rgb_img, err = self.load_image_to_rgb(image_input)
        if err or rgb_img is None:
            return EncodingResult(success=False, error_message=err or "Invalid image")

        try:
            if self._engine_type == "face_recognition":
                import face_recognition
                # Detect face locations
                face_locations = face_recognition.face_locations(rgb_img, model=self.config.model_name)
                face_count = len(face_locations)

                if face_count == 0:
                    return EncodingResult(
                        success=False,
                        face_count=0,
                        error_message="No face detected in the image. Please ensure good lighting and face the camera directly."
                    )
                elif face_count > 1:
                    return EncodingResult(
                        success=False,
                        face_count=face_count,
                        error_message=f"Multiple faces ({face_count}) detected. The image must contain only the candidate's face."
                    )

                # Extract 128-dimensional face encoding
                encodings = face_recognition.face_encodings(
                    rgb_img,
                    known_face_locations=face_locations,
                    num_jitters=self.config.num_jitters
                )
                if len(encodings) == 0:
                    return EncodingResult(
                        success=False,
                        face_count=1,
                        error_message="Failed to compute biometric facial encoding."
                    )

                return EncodingResult(
                    success=True,
                    encoding=encodings[0],
                    face_count=1,
                    bounding_box=face_locations[0]
                )

            elif self._engine_type == "deepface":
                from deepface import DeepFace
                # Fallback to DeepFace Facenet
                bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
                embeddings_data = DeepFace.represent(
                    img_path=bgr_img,
                    model_name="Facenet",
                    enforce_detection=False
                )
                if not embeddings_data or len(embeddings_data) == 0:
                    return EncodingResult(
                        success=False,
                        face_count=0,
                        error_message="No face detected in reference image."
                    )
                if len(embeddings_data) > 1:
                    return EncodingResult(
                        success=False,
                        face_count=len(embeddings_data),
                        error_message=f"Multiple faces ({len(embeddings_data)}) detected."
                    )

                emb = np.array(embeddings_data[0]["embedding"], dtype=np.float64)
                # Normalize embedding
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb = emb / norm
                facial_area = embeddings_data[0].get("facial_area", {})
                bbox = (facial_area.get("y", 0), facial_area.get("x", 0) + facial_area.get("w", 0),
                        facial_area.get("y", 0) + facial_area.get("h", 0), facial_area.get("x", 0))

                return EncodingResult(
                    success=True,
                    encoding=emb,
                    face_count=1,
                    bounding_box=bbox
                )

            else:
                # OpenCV Fallback
                return self._opencv_fallback_encoding(rgb_img)

        except Exception as e:
            logger.error(f"Face encoding extraction failed: {e}")
            return EncodingResult(
                success=False,
                error_message=f"Biometric extraction error: {str(e)}"
            )

    def _opencv_fallback_encoding(self, rgb_img: np.ndarray) -> EncodingResult:
        """Lightweight OpenCV Haar feature extractor fallback."""
        gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        if len(faces) == 0:
            return EncodingResult(success=False, face_count=0, error_message="No face detected.")
        if len(faces) > 1:
            return EncodingResult(success=False, face_count=len(faces), error_message=f"Multiple faces ({len(faces)}) detected.")

        (x, y, w, h) = faces[0]
        face_roi = cv2.resize(gray[y:y+h, x:x+w], (64, 64)).flatten().astype(np.float32)
        face_roi = face_roi / (np.linalg.norm(face_roi) + 1e-7)
        # Interpolate to 128 elements
        encoding_128 = np.interp(np.linspace(0, len(face_roi), 128), np.arange(len(face_roi)), face_roi)
        return EncodingResult(
            success=True,
            encoding=encoding_128,
            face_count=1,
            bounding_box=(y, x + w, y + h, x)
        )

    def compare_encodings(
        self,
        reference_encoding: np.ndarray,
        live_encoding: np.ndarray,
        tolerance: Optional[float] = None
    ) -> FaceVerificationResult:
        """
        Compares reference and live 128-d face encodings.
        
        Formula:
            distance = Euclidean_Distance(reference, live)
            is_verified = (distance <= tolerance)
            confidence_score = max(0.0, min(100.0, (1.0 - distance / (tolerance * 2)) * 100))
        """
        tol = tolerance or self.tolerance

        ref_arr = np.array(reference_encoding, dtype=np.float64).flatten()
        live_arr = np.array(live_encoding, dtype=np.float64).flatten()

        if len(ref_arr) != len(live_arr):
            # Normalize dimensions if necessary
            min_len = min(len(ref_arr), len(live_arr))
            ref_arr = ref_arr[:min_len]
            live_arr = live_arr[:min_len]

        # Euclidean distance
        distance = float(np.linalg.norm(ref_arr - live_arr))

        # Check match with tolerance
        is_verified = bool(distance <= tol)

        # Calculate percentage similarity score
        if distance <= tol:
            confidence = (1.0 - (distance / (tol * 2))) * 100.0
        else:
            confidence = max(0.0, (1.0 - (distance / 1.0)) * 100.0)

        confidence = max(0.0, min(100.0, confidence))

        if is_verified:
            msg = f"Identity Verified Successfully. Confidence: {confidence:.1f}% (Distance: {distance:.3f} <= {tol})"
        else:
            msg = f"Identity Mismatch. Candidate does not match reference photo. Confidence: {confidence:.1f}% (Distance: {distance:.3f} > {tol})"

        return FaceVerificationResult(
            is_verified=is_verified,
            confidence_score=confidence,
            distance=distance,
            tolerance=tol,
            faces_detected_count=1,
            message=msg
        )

    def verify_candidate_images(
        self,
        reference_image_input: Optional[Union[str, Path, bytes, np.ndarray]] = None,
        live_image_input: Optional[Union[str, Path, bytes, np.ndarray]] = None,
        tolerance: Optional[float] = None,
        reference_input: Optional[Union[str, Path, bytes, np.ndarray]] = None,
        live_input: Optional[Union[str, Path, bytes, np.ndarray]] = None
    ) -> FaceVerificationResult:
        """
        One-shot verification between a reference image and a live image.
        """
        ref_in = reference_image_input if reference_image_input is not None else reference_input
        live_in = live_image_input if live_image_input is not None else live_input

        if ref_in is None or live_in is None:
            return FaceVerificationResult(
                is_verified=False,
                confidence_score=0.0,
                distance=1.0,
                tolerance=tolerance or self.tolerance,
                faces_detected_count=0,
                message="Both reference and live image inputs are required."
            )

        # 1. Extract reference encoding
        ref_result = self.extract_face_encoding(ref_in)
        if not ref_result.success or ref_result.encoding is None:
            return FaceVerificationResult(
                is_verified=False,
                confidence_score=0.0,
                distance=1.0,
                tolerance=tolerance or self.tolerance,
                faces_detected_count=ref_result.face_count,
                message=f"Reference Photo Error: {ref_result.error_message}"
            )

        # 2. Extract live encoding
        live_result = self.extract_face_encoding(live_in)
        if not live_result.success or live_result.encoding is None:
            return FaceVerificationResult(
                is_verified=False,
                confidence_score=0.0,
                distance=1.0,
                tolerance=tolerance or self.tolerance,
                faces_detected_count=live_result.face_count,
                message=f"Live Capture Error: {live_result.error_message}"
            )

        # 3. Compare encodings
        return self.compare_encodings(ref_result.encoding, live_result.encoding, tolerance)

    def verify_live_webcam(
        self,
        reference_encoding: Union[np.ndarray, List[float]],
        countdown_seconds: Optional[int] = None,
        camera_index: Optional[int] = None,
        show_window: bool = True
    ) -> Tuple[FaceVerificationResult, Optional[np.ndarray]]:
        """
        Opens live webcam feed with aesthetic UI overlay:
        - Urdu & English instructions ("Please look directly at the camera / Camera ki taraf dekhein")
        - 5-second countdown timer
        - 'C' key for instant manual capture
        - 'Q' key to cancel
        
        Returns:
            Tuple[FaceVerificationResult, Optional[np.ndarray]]: (VerificationResult, Captured BGR Frame)
        """
        countdown = countdown_seconds or self.countdown_seconds
        cam_idx = camera_index if camera_index is not None else self.camera_index

        logger.info(f"Opening webcam device {cam_idx} for pre-exam identity verification...")
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)

        if not cap.isOpened():
            # Try default backend without DSHOW
            cap = cv2.VideoCapture(cam_idx)

        if not cap.isOpened():
            err_msg = f"Webcam (Device {cam_idx}) could not be opened. Please check camera connection and permissions."
            logger.error(err_msg)
            return FaceVerificationResult(
                is_verified=False,
                confidence_score=0.0,
                distance=1.0,
                tolerance=self.tolerance,
                faces_detected_count=0,
                message=err_msg
            ), None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.capture_height)

        start_time = time.time()
        captured_frame = None
        user_cancelled = False

        window_name = "AI Proctoring - Candidate Identity Verification"

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.03)
                    continue

                # Mirror frame for natural webcam experience
                frame = cv2.flip(frame, 1)
                display_frame = frame.copy()
                h, w = display_frame.shape[:2]

                # Compute remaining countdown seconds
                elapsed = time.time() - start_time
                remaining = max(0, countdown - int(elapsed))

                # Draw Aesthetic Proctoring Guide Overlay
                # 1. Semi-transparent header bar
                overlay = display_frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, 90), (15, 23, 42), -1)  # Dark slate
                cv2.rectangle(overlay, (0, h - 60), (w, h), (15, 23, 42), -1)
                cv2.addWeighted(overlay, 0.85, display_frame, 0.15, 0, display_frame)

                # 2. Centered Face Alignment Oval / Guide Box
                center_x, center_y = w // 2, h // 2
                axes_w, axes_h = int(w * 0.18), int(h * 0.32)
                guide_color = (0, 220, 130) if remaining > 0 else (0, 165, 255)
                cv2.ellipse(display_frame, (center_x, center_y), (axes_w, axes_h), 0, 0, 360, guide_color, 2)

                # 3. Guidance Instructions
                title_text = "AI Proctoring System - Identity Verification"
                sub_text = "Please look directly at the camera  |  Camera ki taraf dekhein"
                cv2.putText(display_frame, title_text, (30, 35), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)
                cv2.putText(display_frame, sub_text, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (100, 220, 255), 1)

                # 4. Countdown Timer & Key Hints
                if remaining > 0:
                    timer_text = f"Capturing in: {remaining}s  (Press 'C' for immediate capture, 'Q' to quit)"
                    timer_color = (0, 255, 255)
                else:
                    timer_text = "Capturing Face... Please hold still!"
                    timer_color = (0, 255, 0)

                cv2.putText(display_frame, timer_text, (30, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, timer_color, 2)

                # 5. Large countdown badge at center top
                badge_text = str(remaining) if remaining > 0 else "GO"
                cv2.circle(display_frame, (w - 60, 45), 32, (0, 180, 255), -1)
                cv2.putText(display_frame, badge_text, (w - 72, 54), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 0, 0), 2)

                if show_window:
                    cv2.imshow(window_name, display_frame)

                # Key Listener
                key = cv2.waitKey(30) & 0xFF
                if key == ord('c') or key == ord('C'):
                    # Instant manual capture
                    logger.info("Manual capture triggered by 'C' key.")
                    captured_frame = frame.copy()
                    break
                elif key == ord('q') or key == ord('Q') or key == 27:
                    logger.warning("Identity verification cancelled by user.")
                    user_cancelled = True
                    break

                # Automatic capture upon countdown expiry
                if remaining == 0 and elapsed >= countdown:
                    logger.info("Countdown expired. Auto-capturing live frame.")
                    captured_frame = frame.copy()
                    break

        finally:
            cap.release()
            if show_window:
                cv2.destroyAllWindows()

        if user_cancelled or captured_frame is None:
            return FaceVerificationResult(
                is_verified=False,
                confidence_score=0.0,
                distance=1.0,
                tolerance=self.tolerance,
                faces_detected_count=0,
                message="Verification was cancelled or webcam frame could not be captured."
            ), None

        # Process the captured frame
        live_result = self.extract_face_encoding(captured_frame)
        if not live_result.success or live_result.encoding is None:
            return FaceVerificationResult(
                is_verified=False,
                confidence_score=0.0,
                distance=1.0,
                tolerance=self.tolerance,
                faces_detected_count=live_result.face_count,
                message=f"Live Face Capture Error: {live_result.error_message}"
            ), captured_frame

        # Compare with reference
        verification = self.compare_encodings(reference_encoding, live_result.encoding, self.tolerance)
        return verification, captured_frame

    def reverify_frame(
        self,
        reference_encoding: Union[np.ndarray, List[float]],
        live_frame: Union[str, Path, bytes, np.ndarray],
        tolerance: Optional[float] = None
    ) -> FaceVerificationResult:
        """
        Fast re-verification check during an active exam session.
        Checks if candidate is present, only one person is present, and matches reference.
        """
        live_result = self.extract_face_encoding(live_frame)

        if not live_result.success or live_result.encoding is None:
            if live_result.face_count == 0:
                msg = "Candidate Absent: No face detected in front of the camera."
            elif live_result.face_count > 1:
                msg = f"Multiple Faces Detected: {live_result.face_count} persons detected in exam area."
            else:
                msg = f"Face Detection Error: {live_result.error_message}"

            return FaceVerificationResult(
                is_verified=False,
                confidence_score=0.0,
                distance=1.0,
                tolerance=tolerance or self.tolerance,
                faces_detected_count=live_result.face_count,
                message=msg
            )

        return self.compare_encodings(reference_encoding, live_result.encoding, tolerance)


# Standalone singleton instance
identity_verifier = IdentityVerifier()


if __name__ == "__main__":
    print("--- Identity Verifier Standalone Test ---")
    print(f"Active biometric engine: {identity_verifier._engine_type}")
    print("IdentityVerifier initialized successfully.")
