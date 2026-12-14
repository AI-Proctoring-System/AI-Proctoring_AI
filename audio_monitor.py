"""
=============================================================================
Module 1: Audio Monitoring System (Google YAMNet)
=============================================================================
This module provides real-time and on-demand audio classification for online
exam proctoring using Google's pretrained YAMNet deep neural network model.

Key Features & Specifications:
1. Google Pretrained YAMNet Model:
   - Loaded once as an in-memory singleton.
   - Evaluates audio sampled strictly at 16 kHz mono float32 [-1.0, 1.0].
   - Classifies across 521 AudioSet sound categories.
2. Smart Audio Event Categorization:
   - Potentially Suspicious Categories:
     * Human Voices (Speech, Conversation, Whispering, Shouting, Screaming, Laughter)
     * Door & Physical Intrusion Events (Door, Sliding door, Doorbell, Knock, Slam, Cupboard, Drawer)
   - Normal Environmental Noise (Ignored / Suppressed):
     * Mechanical fans, Air conditioning, Road traffic, Dogs barking, Typing, Silence
3. False-Positive Reduction Pipeline:
   - Configurable dual-thresholds (Speech: 0.35, Whisper: 0.25, Door: 0.30, Background: 0.20).
   - Background dominance filtering (suppresses weak acoustic artifacts when fans/traffic/AC dominate).
   - Temporal Chunk Merging: Combines consecutive speech chunks into a single sustained event with
     accurate duration (e.g. 3 consecutive seconds -> 1 event with duration: 3.0s) avoiding duplicate alerts.
4. Standardized JSON Output Schema:
   - Returns structured dict with module, detected_class, confidence, event_type, is_suspicious,
     timestamp (ISO-8601), duration, and risk_weight (0).
5. Thread-Safe Live Streaming:
   - Near-real-time 1-second microphone chunk recording via `sounddevice`.
   - Sliding 10-second aggregate summary reporting.
   - Graceful hardware fallback when microphone is unavailable.
=============================================================================
"""

import os
import csv
import time
import logging
import threading
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional, Any, Callable, Set
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [AudioMonitor] %(message)s"
)
logger = logging.getLogger("AudioMonitor")

# Import project configuration
from config import config, AudioConfig, DATA_DIR


@dataclass
class StructuredAudioEvent:
    """Standardized Audio Event format matching project specifications."""
    module: str = "audio_monitoring"
    detected_class: str = "Silence"
    confidence: float = 0.0
    event_type: str = "normal_sound"       # "human_voice", "door_event", "normal_sound", "environmental_noise"
    is_suspicious: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    duration: float = 1.0
    risk_weight: int = 0                   # Always 0 (risk calculated by Behaviour Risk Engine)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module": self.module,
            "detected_class": self.detected_class,
            "confidence": round(float(self.confidence), 4),
            "event_type": self.event_type,
            "is_suspicious": self.is_suspicious,
            "timestamp": self.timestamp,
            "duration": round(float(self.duration), 2),
            "risk_weight": self.risk_weight
        }


@dataclass
class SoundEvent:
    """Represents a single detected sound class in an audio chunk (for backwards compatibility)."""
    class_name: str
    confidence: float
    is_critical: bool
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "is_critical": self.is_critical,
            "timestamp": round(self.timestamp, 3)
        }


@dataclass
class ChunkClassificationResult:
    """Result of classifying a 1-second audio chunk."""
    timestamp: float
    duration_seconds: float
    critical_events: List[SoundEvent]
    normal_events: List[SoundEvent]
    top_prediction: Tuple[str, float]
    has_critical_sound: bool
    structured_event: Optional[StructuredAudioEvent] = None
    top_predictions: List[Tuple[str, float]] = field(default_factory=list)
    is_flagged_for_alert: bool = False

    def to_dict(self) -> Dict[str, Any]:
        res = {
            "timestamp": round(self.timestamp, 3),
            "duration_seconds": self.duration_seconds,
            "has_critical_sound": self.has_critical_sound,
            "is_flagged_for_alert": self.is_flagged_for_alert,
            "top_prediction": {
                "class_name": self.top_prediction[0],
                "confidence": round(float(self.top_prediction[1]), 4)
            },
            "top_predictions": [
                {"class_name": name, "confidence": round(float(score), 4)}
                for name, score in self.top_predictions
            ],
            "critical_events": [e.to_dict() for e in self.critical_events],
            "normal_events": [e.to_dict() for e in self.normal_events]
        }
        if self.structured_event:
            res["structured_event"] = self.structured_event.to_dict()
        return res


@dataclass
class TenSecondSummaryReport:
    """Aggregated summary report generated every 10 seconds."""
    session_id: str
    window_start_time: float
    window_end_time: float
    duration_seconds: float
    chunks_analyzed: int
    critical_event_counts: Dict[str, int]
    normal_event_counts: Dict[str, int]
    total_critical_events: int
    is_suspicious: bool
    alert_messages: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "window_start_time": round(self.window_start_time, 3),
            "window_end_time": round(self.window_end_time, 3),
            "duration_seconds": round(self.duration_seconds, 2),
            "chunks_analyzed": self.chunks_analyzed,
            "critical_event_counts": self.critical_event_counts,
            "normal_event_counts": self.normal_event_counts,
            "total_critical_events": self.total_critical_events,
            "is_suspicious": self.is_suspicious,
            "alert_messages": self.alert_messages
        }


class AudioMonitor:
    """
    Production-grade Audio Monitor using Google's pretrained YAMNet model for
    real-time candidate audio monitoring, acoustic anomaly detection, and
    false-positive suppression during online assessments.
    """

    _model = None
    _class_names: List[str] = []
    _speech_class_indices: Set[int] = set()
    _door_class_indices: Set[int] = set()
    _ringtone_class_indices: Set[int] = set()
    _media_class_indices: Set[int] = set()
    _normal_class_indices: Set[int] = set()
    _critical_class_indices: Set[int] = set()

    def __init__(self, custom_config: Optional[AudioConfig] = None):
        """Initializes the AudioMonitor, category mappings, and pretrained model."""
        self.config = custom_config or config.audio
        self.sample_rate = self.config.sample_rate
        self.chunk_duration = self.config.chunk_duration_seconds
        
        # Thresholds
        self.speech_threshold = self.config.speech_threshold
        self.whisper_threshold = self.config.whisper_threshold
        self.door_threshold = self.config.door_threshold
        self.ringtone_threshold = self.config.ringtone_threshold
        self.media_threshold = self.config.media_threshold
        self.background_threshold = self.config.background_threshold
        self.critical_threshold = self.config.critical_threshold
        self.normal_threshold = self.config.normal_threshold

        # Active monitoring session states & temporal merger state
        self._active_sessions: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

        # Session-level temporal speech tracking for false-positive reduction & event merging
        self._temporal_state: Dict[str, Dict[str, Any]] = {}

        # Load class map and model
        self._load_class_map()
        self._load_yamnet_model()

    def _load_class_map(self) -> None:
        """Loads the 521 YAMNet sound class names from CSV and builds category indices."""
        if AudioMonitor._class_names:
            self.class_names = AudioMonitor._class_names
            self.speech_class_indices = AudioMonitor._speech_class_indices
            self.door_class_indices = AudioMonitor._door_class_indices
            self.ringtone_class_indices = AudioMonitor._ringtone_class_indices
            self.media_class_indices = AudioMonitor._media_class_indices
            self.normal_class_indices = AudioMonitor._normal_class_indices
            self.critical_class_indices = AudioMonitor._critical_class_indices
            return

        class_map_file = self.config.class_map_path
        if not os.path.exists(class_map_file):
            logger.warning(f"Class map not found at {class_map_file}. Using built-in fallback mappings.")
            self.class_names = self._get_fallback_class_names()
        else:
            names = []
            with open(class_map_file, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    names.append(row["display_name"])
            self.class_names = names

        speech_set = {s.lower() for s in self.config.suspicious_speech_classes}
        door_set = {d.lower() for d in self.config.suspicious_door_classes}
        ringtone_set = {r.lower() for r in self.config.suspicious_ringtone_classes}
        media_set = {m.lower() for m in self.config.suspicious_media_classes}
        normal_set = {n.lower() for n in self.config.normal_background_classes}
        critical_kw = [kw.lower() for kw in self.config.critical_keywords]

        speech_indices = set()
        door_indices = set()
        ringtone_indices = set()
        media_indices = set()
        normal_indices = set()
        critical_indices = set()

        for idx, name in enumerate(self.class_names):
            name_lower = name.lower()
            if name_lower in speech_set:
                speech_indices.add(idx)
            if name_lower in door_set:
                door_indices.add(idx)
            if name_lower in ringtone_set:
                ringtone_indices.add(idx)
            if name_lower in media_set:
                media_indices.add(idx)
            if name_lower in normal_set:
                normal_indices.add(idx)
            for kw in critical_kw:
                if kw in name_lower or name_lower in kw:
                    critical_indices.add(idx)
                    break

        AudioMonitor._class_names = self.class_names
        AudioMonitor._speech_class_indices = speech_indices
        AudioMonitor._door_class_indices = door_indices
        AudioMonitor._ringtone_class_indices = ringtone_indices
        AudioMonitor._media_class_indices = media_indices
        AudioMonitor._normal_class_indices = normal_indices
        AudioMonitor._critical_class_indices = critical_indices

        self.speech_class_indices = speech_indices
        self.door_class_indices = door_indices
        self.ringtone_class_indices = ringtone_indices
        self.media_class_indices = media_indices
        self.normal_class_indices = normal_indices
        self.critical_class_indices = critical_indices

        logger.info(
            f"Loaded {len(self.class_names)} YAMNet classes: "
            f"{len(speech_indices)} speech, {len(door_indices)} door, "
            f"{len(ringtone_indices)} ringtone, {len(media_indices)} media, "
            f"{len(normal_indices)} ignored background."
        )

    def _load_yamnet_model(self) -> None:
        """Loads the pretrained YAMNet model from TensorFlow Hub once into memory."""
        if AudioMonitor._model is not None:
            self.model = AudioMonitor._model
            return

        try:
            import tensorflow as tf
            import tensorflow_hub as hub

            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
            tf.get_logger().setLevel('ERROR')

            logger.info("Loading Google YAMNet model from TensorFlow Hub...")
            model = hub.load(self.config.model_handle)
            AudioMonitor._model = model
            self.model = model
            logger.info("YAMNet model loaded successfully into memory (Singleton).")
        except Exception as e:
            logger.error(f"Failed to load YAMNet model from TF Hub: {e}. Falling back to heuristic mode.")
            self.model = None

    def _get_fallback_class_names(self) -> List[str]:
        """Provides fallback classes if CSV file is unreachable."""
        return [
            "Speech", "Child speech, kid speaking", "Conversation", "Narration, monologue",
            "Whispering", "Laughter", "Snicker", "Screaming", "Door", "Knock", "Doorbell",
            "Slam", "Cupboard open or close", "Drawer open or close", "Silence", "Music",
            "Cough", "Throat-clearing", "Typing", "Computer keyboard", "Background noise",
            "Mechanical fan", "Air conditioning", "Traffic noise, roadway noise", "Dog", "Bark"
        ]

    def is_critical_class(self, class_name: str) -> bool:
        """Checks if a given class name falls into critical categories (backwards compatibility)."""
        name_lower = class_name.lower()
        for kw in self.config.critical_keywords:
            if kw.lower() in name_lower or name_lower in kw.lower():
                return True
        return False

    def is_speech_class(self, class_name: str) -> bool:
        """Checks if class name belongs to human speech or vocal categories."""
        return class_name.lower() in {s.lower() for s in self.config.suspicious_speech_classes}

    def is_door_class(self, class_name: str) -> bool:
        """Checks if class name belongs to door or physical entry categories."""
        return class_name.lower() in {d.lower() for d in self.config.suspicious_door_classes}

    def is_ringtone_class(self, class_name: str) -> bool:
        """Checks if class name belongs to mobile ringtone, telephone, or alarm categories."""
        return class_name.lower() in {r.lower() for r in self.config.suspicious_ringtone_classes}

    def is_media_class(self, class_name: str) -> bool:
        """Checks if class name belongs to music, songs, TV, or radio playback categories."""
        return class_name.lower() in {m.lower() for m in self.config.suspicious_media_classes}

    def is_normal_background_class(self, class_name: str) -> bool:
        """Checks if class name belongs to normal ambient / background categories (birds, animals, street/vendors, appliances)."""
        return class_name.lower() in {n.lower() for n in self.config.normal_background_classes}

    def preprocess_audio(self, audio_data: np.ndarray, input_sample_rate: int = 16000) -> np.ndarray:
        """
        Validates, normalizes, and resamples audio data strictly to 16 kHz mono float32 [-1.0, 1.0].
        Gracefully handles multi-channel, empty, or invalid data.
        """
        if not isinstance(audio_data, np.ndarray):
            try:
                audio_data = np.array(audio_data, dtype=np.float32)
            except Exception:
                return np.zeros(0, dtype=np.float32)

        # Empty array check
        if audio_data.size == 0:
            return np.zeros(0, dtype=np.float32)

        # Convert multi-channel / stereo to mono by averaging channels
        if audio_data.ndim > 1:
            if audio_data.shape[1] > 1:
                audio_data = np.mean(audio_data, axis=1)
            else:
                audio_data = audio_data.flatten()
        else:
            audio_data = audio_data.flatten()

        # Handle different integer dtypes by converting to [-1.0, 1.0] float32
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        elif audio_data.dtype == np.int32:
            audio_data = audio_data.astype(np.float32) / 2147483648.0
        elif audio_data.dtype == np.uint8:
            audio_data = (audio_data.astype(np.float32) - 128.0) / 128.0
        else:
            audio_data = audio_data.astype(np.float32)

        # Replace NaNs or Infs with 0
        if np.isnan(audio_data).any() or np.isinf(audio_data).any():
            audio_data = np.nan_to_num(audio_data, nan=0.0, posinf=0.0, neginf=0.0)

        # Resample to 16 kHz if necessary
        if input_sample_rate != self.sample_rate and len(audio_data) > 0:
            try:
                import librosa
                audio_data = librosa.resample(
                    audio_data,
                    orig_sr=input_sample_rate,
                    target_sr=self.sample_rate
                )
            except Exception as e:
                logger.warning(f"Librosa resampling failed: {e}. Using linear interpolation.")
                target_length = int(len(audio_data) * (self.sample_rate / input_sample_rate))
                if target_length > 0:
                    audio_data = np.interp(
                        np.linspace(0, len(audio_data), target_length, endpoint=False),
                        np.arange(len(audio_data)),
                        audio_data
                    ).astype(np.float32)

        # Normalize volume to avoid extreme clipping
        max_val = np.max(np.abs(audio_data)) if len(audio_data) > 0 else 0.0
        if max_val > 1.0:
            audio_data = audio_data / max_val

        return audio_data

    def classify_chunk(
        self,
        audio_data: np.ndarray,
        input_sample_rate: int = 16000,
        session_id: Optional[str] = None
    ) -> ChunkClassificationResult:
        """
        Classifies an audio chunk with YAMNet, applies false-positive reduction,
        categorizes suspicious vs. normal environmental sound, and returns structured results.

        Args:
            audio_data (np.ndarray): Audio waveform.
            input_sample_rate (int): Sample rate of the input audio.
            session_id (Optional[str]): Optional session ID for temporal speech merging.

        Returns:
            ChunkClassificationResult: Structured classification details and standardized event.
        """
        waveform = self.preprocess_audio(audio_data, input_sample_rate)
        now_ts = time.time()
        iso_timestamp = datetime.now(timezone.utc).isoformat()
        duration = len(waveform) / float(self.sample_rate) if self.sample_rate > 0 else 1.0

        # Handle empty chunk
        if len(waveform) == 0:
            empty_event = StructuredAudioEvent(
                module="audio_monitoring",
                detected_class="Silence",
                confidence=1.0,
                event_type="normal_sound",
                is_suspicious=False,
                timestamp=iso_timestamp,
                duration=0.0,
                risk_weight=0
            )
            return ChunkClassificationResult(
                timestamp=now_ts,
                duration_seconds=0.0,
                critical_events=[],
                normal_events=[],
                top_prediction=("Silence", 1.0),
                has_critical_sound=False,
                structured_event=empty_event,
                top_predictions=[("Silence", 1.0)],
                is_flagged_for_alert=False
            )

        # Check RMS energy: if audio is pure acoustic silence, skip heavy model inference
        rms_energy = float(np.sqrt(np.mean(waveform ** 2)))
        if rms_energy < self.config.energy_threshold_rms:
            silence_event = StructuredAudioEvent(
                module="audio_monitoring",
                detected_class="Silence",
                confidence=0.98,
                event_type="normal_sound",
                is_suspicious=False,
                timestamp=iso_timestamp,
                duration=duration,
                risk_weight=0
            )
            # Reset temporal speech tracker for this session if silent
            if session_id:
                self._reset_temporal_state(session_id)

            return ChunkClassificationResult(
                timestamp=now_ts,
                duration_seconds=duration,
                critical_events=[],
                normal_events=[SoundEvent(class_name="Silence", confidence=0.98, is_critical=False, timestamp=now_ts)],
                top_prediction=("Silence", 0.98),
                has_critical_sound=False,
                structured_event=silence_event,
                top_predictions=[("Silence", 0.98)],
                is_flagged_for_alert=False
            )

        # Run YAMNet inference
        scores_mean = None
        if self.model is not None:
            try:
                import tensorflow as tf
                scores, embeddings, spectrogram = self.model(waveform)
                scores_mean = tf.reduce_mean(scores, axis=0).numpy()
            except Exception as e:
                logger.error(f"YAMNet inference error: {e}")
                scores_mean = None

        if scores_mean is None:
            scores_mean = self._heuristic_fallback_classification(waveform)

        num_classes = min(len(scores_mean), len(self.class_names))

        # Top 5 predictions across all 521 classes
        top_indices = np.argsort(scores_mean[:num_classes])[::-1]
        top_predictions = [(self.class_names[i], float(scores_mean[i])) for i in top_indices[:5]]
        top_class_name, top_score = top_predictions[0]

        # Scan for speech, door, ringtone, media, and normal background events
        speech_events: List[Tuple[str, float]] = []
        door_events: List[Tuple[str, float]] = []
        ringtone_events: List[Tuple[str, float]] = []
        media_events: List[Tuple[str, float]] = []
        background_events: List[Tuple[str, float]] = []
        critical_events: List[SoundEvent] = []
        normal_events: List[SoundEvent] = []

        for idx in range(num_classes):
            score = float(scores_mean[idx])
            name = self.class_names[idx]

            # Categorize (normal background check first for explicitly ignored birds/animals/street/vendors)
            if idx in self.normal_class_indices or self.is_normal_background_class(name):
                if score >= self.background_threshold:
                    background_events.append((name, score))
            elif idx in self.ringtone_class_indices or self.is_ringtone_class(name):
                if score >= self.ringtone_threshold:
                    ringtone_events.append((name, score))
            elif idx in self.door_class_indices or self.is_door_class(name):
                if score >= self.door_threshold:
                    door_events.append((name, score))
            elif idx in self.speech_class_indices or self.is_speech_class(name):
                threshold = self.whisper_threshold if "whisper" in name.lower() else self.speech_threshold
                if score >= threshold:
                    speech_events.append((name, score))
            elif idx in self.media_class_indices or self.is_media_class(name):
                if score >= self.media_threshold:
                    media_events.append((name, score))

            # Backwards compatibility lists
            is_crit = idx in self.critical_class_indices or self.is_critical_class(name)
            if is_crit and score >= self.critical_threshold:
                critical_events.append(SoundEvent(class_name=name, confidence=score, is_critical=True, timestamp=now_ts))
            elif not is_crit and score >= self.normal_threshold:
                normal_events.append(SoundEvent(class_name=name, confidence=score, is_critical=False, timestamp=now_ts))

        speech_events.sort(key=lambda x: x[1], reverse=True)
        door_events.sort(key=lambda x: x[1], reverse=True)
        ringtone_events.sort(key=lambda x: x[1], reverse=True)
        media_events.sort(key=lambda x: x[1], reverse=True)
        background_events.sort(key=lambda x: x[1], reverse=True)
        critical_events.sort(key=lambda x: x.confidence, reverse=True)
        normal_events.sort(key=lambda x: x.confidence, reverse=True)

        # -----------------------------------------------------------------
        # False-Positive Reduction & Suspiciousness Evaluation
        # -----------------------------------------------------------------
        is_suspicious = False
        is_flagged = False
        event_type = "normal_sound"
        selected_class = top_class_name
        selected_confidence = top_score
        event_duration = duration

        # Check if normal environmental noise (birds, animals, fan, AC, traffic, street vendors) is dominant
        background_dominant = False
        if background_events and self.config.suppress_when_background_dominant:
            top_bg_name, top_bg_score = background_events[0]
            if self.is_normal_background_class(top_class_name):
                background_dominant = True
            elif speech_events and (top_bg_score > speech_events[0][1] * 1.4):
                background_dominant = True
            elif media_events and (top_bg_score > media_events[0][1] * 1.4):
                background_dominant = True

        # Priority: 1) Mobile ringtone/alarm, 2) Door sound, 3) Human voice/speech, 4) Media/music/song
        if ringtone_events and not (background_dominant and ringtone_events[0][1] < 0.45):
            best_ring_name, best_ring_score = ringtone_events[0]
            selected_class = best_ring_name
            selected_confidence = best_ring_score
            event_type = "mobile_ringtone"
            is_suspicious = True
            is_flagged = best_ring_score >= self.ringtone_threshold

            if session_id:
                self._reset_temporal_state(session_id)

        elif door_events and not (background_dominant and door_events[0][1] < 0.45):
            best_door_name, best_door_score = door_events[0]
            selected_class = best_door_name
            selected_confidence = best_door_score
            event_type = "door_event"
            is_suspicious = True
            is_flagged = best_door_score >= self.door_threshold

            if session_id:
                self._reset_temporal_state(session_id)

        elif speech_events and not (background_dominant and speech_events[0][1] < 0.60):
            best_speech_name, best_speech_score = speech_events[0]
            selected_class = best_speech_name
            selected_confidence = best_speech_score
            event_type = "human_voice"
            is_suspicious = True

            # Temporal chunk merger for speech alerts
            if session_id:
                is_flagged, merged_duration = self._process_temporal_speech(
                    session_id, best_speech_name, best_speech_score, duration
                )
                event_duration = merged_duration
            else:
                is_flagged = (
                    best_speech_score >= self.config.high_confidence_immediate_flag or
                    best_speech_score >= self.speech_threshold
                )

        elif media_events and not (background_dominant and media_events[0][1] < 0.55):
            best_media_name, best_media_score = media_events[0]
            selected_class = best_media_name
            selected_confidence = best_media_score
            event_type = "media_playback"
            is_suspicious = True
            is_flagged = best_media_score >= self.media_threshold

            if session_id:
                self._reset_temporal_state(session_id)

        elif background_events:
            # Normal environmental sound (birds, animals, fan, AC, traffic, street vendors)
            best_bg_name, best_bg_score = background_events[0]
            selected_class = best_bg_name
            selected_confidence = best_bg_score
            event_type = "environmental_noise"
            is_suspicious = False
            is_flagged = False

            if session_id:
                self._reset_temporal_state(session_id)

        else:
            is_suspicious = False
            is_flagged = False
            event_type = "normal_sound"

            if session_id:
                self._reset_temporal_state(session_id)

        # Build Standardized JSON Output
        structured_event = StructuredAudioEvent(
            module="audio_monitoring",
            detected_class=selected_class,
            confidence=selected_confidence,
            event_type=event_type,
            is_suspicious=is_suspicious,
            timestamp=iso_timestamp,
            duration=event_duration,
            risk_weight=0
        )

        return ChunkClassificationResult(
            timestamp=now_ts,
            duration_seconds=duration,
            critical_events=critical_events,
            normal_events=normal_events,
            top_prediction=(top_class_name, top_score),
            has_critical_sound=len(critical_events) > 0 or is_suspicious,
            structured_event=structured_event,
            top_predictions=top_predictions,
            is_flagged_for_alert=is_flagged
        )

    def _process_temporal_speech(
        self,
        session_id: str,
        speech_class: str,
        confidence: float,
        chunk_duration: float
    ) -> Tuple[bool, float]:
        """
        Merges consecutive 1-second speech chunks into a single extended event.
        Requires repeated detections or high confidence before triggering suspicious alert.
        """
        state = self._temporal_state.get(session_id, {
            "consecutive_speech_chunks": 0,
            "accumulated_duration": 0.0,
            "classes": [],
            "confidences": []
        })

        state["consecutive_speech_chunks"] += 1
        state["accumulated_duration"] += chunk_duration
        state["classes"].append(speech_class)
        state["confidences"].append(confidence)
        self._temporal_state[session_id] = state

        chunks_count = state["consecutive_speech_chunks"]
        total_duration = state["accumulated_duration"]

        # Flag if consecutive chunks threshold met or high immediate confidence
        should_flag = (
            chunks_count >= self.config.consecutive_chunks_required or
            confidence >= self.config.high_confidence_immediate_flag or
            total_duration >= self.config.min_speech_duration_to_flag
        )

        return should_flag, total_duration

    def _reset_temporal_state(self, session_id: str) -> None:
        """Resets the consecutive speech tracking state when silence or background sound occurs."""
        if session_id in self._temporal_state:
            self._temporal_state[session_id] = {
                "consecutive_speech_chunks": 0,
                "accumulated_duration": 0.0,
                "classes": [],
                "confidences": []
            }

    def _heuristic_fallback_classification(self, waveform: np.ndarray) -> np.ndarray:
        """Simulates scores based on signal RMS energy if model is offline."""
        num_classes = len(self.class_names)
        scores = np.zeros(num_classes, dtype=np.float32)
        rms = float(np.sqrt(np.mean(waveform ** 2))) if len(waveform) > 0 else 0.0

        if rms < 0.01:
            if "Silence" in self.class_names:
                scores[self.class_names.index("Silence")] = 0.95
        elif rms > 0.15:
            if "Speech" in self.class_names:
                scores[self.class_names.index("Speech")] = 0.45
            if "Knock" in self.class_names:
                scores[self.class_names.index("Knock")] = 0.35
        else:
            if "Background noise" in self.class_names:
                scores[self.class_names.index("Background noise")] = 0.40
            elif "Mechanical fan" in self.class_names:
                scores[self.class_names.index("Mechanical fan")] = 0.40
        return scores

    def record_and_classify_chunk(
        self,
        duration: Optional[float] = None,
        session_id: Optional[str] = None
    ) -> ChunkClassificationResult:
        """
        Records a 1-second audio chunk directly from the active microphone
        using `sounddevice` and performs immediate classification.
        """
        duration = duration or self.chunk_duration
        num_samples = int(duration * self.sample_rate)

        try:
            import sounddevice as sd
            audio_chunk = sd.rec(
                num_samples,
                samplerate=self.sample_rate,
                channels=self.config.channels,
                dtype=self.config.audio_dtype
            )
            sd.wait()
            return self.classify_chunk(audio_chunk.flatten(), self.sample_rate, session_id=session_id)
        except Exception as e:
            logger.error(f"Failed to record from microphone via sounddevice: {e}")
            now = time.time()
            iso_timestamp = datetime.now(timezone.utc).isoformat()
            fallback_event = StructuredAudioEvent(
                module="audio_monitoring",
                detected_class="Microphone Unavailable",
                confidence=0.0,
                event_type="hardware_error",
                is_suspicious=False,
                timestamp=iso_timestamp,
                duration=duration,
                risk_weight=0
            )
            return ChunkClassificationResult(
                timestamp=now,
                duration_seconds=duration,
                critical_events=[],
                normal_events=[],
                top_prediction=("Microphone Unavailable", 0.0),
                has_critical_sound=False,
                structured_event=fallback_event,
                top_predictions=[("Microphone Unavailable", 0.0)],
                is_flagged_for_alert=False
            )

    def start_monitoring(
        self,
        session_id: str,
        attempt_id: Optional[str] = None,
        auth_token: Optional[str] = None,
        on_summary_callback: Optional[Callable[[TenSecondSummaryReport], None]] = None,
        on_critical_callback: Optional[Callable[[SoundEvent, str], None]] = None,
        on_structured_event_callback: Optional[Callable[[Dict[str, Any], str], None]] = None
    ) -> bool:
        """
        Starts a background monitoring thread for an exam session.
        Continuously records 1-second chunks, applies false positive reduction,
        merges continuous speech, and publishes 10-second summaries.
        """
        with self._lock:
            if session_id in self._active_sessions and self._active_sessions[session_id]["is_running"]:
                logger.warning(f"Session {session_id} is already actively monitoring audio.")
                return True

            stop_event = threading.Event()
            session_data = {
                "session_id": session_id,
                "attempt_id": attempt_id,
                "auth_token": auth_token,
                "is_running": True,
                "stop_event": stop_event,
                "on_summary_callback": on_summary_callback,
                "on_critical_callback": on_critical_callback,
                "on_structured_event_callback": on_structured_event_callback,
                "chunk_history": [],
                "flagged_events": [],
                "summaries": [],
                "thread": None,
                "start_time": time.time()
            }

            thread = threading.Thread(
                target=self._monitoring_worker,
                args=(session_data,),
                name=f"AudioMonitorWorker-{session_id}",
                daemon=True
            )
            session_data["thread"] = thread
            self._active_sessions[session_id] = session_data
            self._reset_temporal_state(session_id)
            thread.start()
            logger.info(f"Started real-time YAMNet audio monitoring for session: {session_id}")
            return True

    def _monitoring_worker(self, session_data: Dict[str, Any]) -> None:
        """Worker thread loop recording 1s chunks and computing 10s summaries."""
        session_id = session_data["session_id"]
        stop_event: threading.Event = session_data["stop_event"]
        chunk_buffer: List[ChunkClassificationResult] = []
        window_start_time = time.time()

        while not stop_event.is_set():
            try:
                # 1. Record and classify 1-second chunk
                chunk_result = self.record_and_classify_chunk(session_id=session_id)
                chunk_buffer.append(chunk_result)
                session_data["chunk_history"].append(chunk_result)

                # 2. Check if chunk produced a flagged suspicious event (after false-positive filters)
                if chunk_result.is_flagged_for_alert and chunk_result.structured_event:
                    event_dict = chunk_result.structured_event.to_dict()
                    session_data["flagged_events"].append(event_dict)

                    # Trigger structured event callback (e.g. for backend telemetry)
                    if session_data["on_structured_event_callback"]:
                        try:
                            session_data["on_structured_event_callback"](event_dict, session_id)
                        except Exception as cb_err:
                            logger.error(f"Error in on_structured_event_callback: {cb_err}")

                    # Backwards compatibility critical callback
                    if chunk_result.critical_events and session_data["on_critical_callback"]:
                        for critical_event in chunk_result.critical_events:
                            try:
                                session_data["on_critical_callback"](critical_event, session_id)
                            except Exception as cb_err:
                                logger.error(f"Error in on_critical_callback: {cb_err}")

                # 3. Check if 10-second summary interval reached
                current_time = time.time()
                elapsed_window = current_time - window_start_time

                if elapsed_window >= self.config.summary_interval_seconds or len(chunk_buffer) >= 10:
                    summary = self._generate_10s_summary(session_id, chunk_buffer, window_start_time, current_time)
                    session_data["summaries"].append(summary)

                    if session_data["on_summary_callback"]:
                        try:
                            session_data["on_summary_callback"](summary)
                        except Exception as cb_err:
                            logger.error(f"Error in on_summary_callback: {cb_err}")

                    # Reset buffer for next 10-second cycle
                    chunk_buffer = []
                    window_start_time = current_time

            except Exception as e:
                logger.error(f"Error in audio monitoring loop for {session_id}: {e}")
                time.sleep(1.0)

    def _generate_10s_summary(
        self,
        session_id: str,
        chunk_buffer: List[ChunkClassificationResult],
        start_time: float,
        end_time: float
    ) -> TenSecondSummaryReport:
        """Aggregates chunk classifications into a 10-second window summary report."""
        critical_counts: Dict[str, int] = {}
        normal_counts: Dict[str, int] = {}
        alerts: List[str] = []
        total_critical = 0

        for chunk in chunk_buffer:
            seen_in_chunk = set()
            # If chunk flagged suspicious structured event
            if chunk.is_flagged_for_alert and chunk.structured_event:
                cname = chunk.structured_event.detected_class
                critical_counts[cname] = critical_counts.get(cname, 0) + 1
                total_critical += 1
            else:
                for crit in chunk.critical_events:
                    if crit.class_name not in seen_in_chunk:
                        critical_counts[crit.class_name] = critical_counts.get(crit.class_name, 0) + 1
                        seen_in_chunk.add(crit.class_name)
                        total_critical += 1

            for norm in chunk.normal_events:
                normal_counts[norm.class_name] = normal_counts.get(norm.class_name, 0) + 1

        is_suspicious = total_critical >= self.config.max_critical_events_per_window

        if is_suspicious:
            for sound_name, count in critical_counts.items():
                alerts.append(f"Suspicious audio event: '{sound_name}' detected {count} time(s) in 10s window.")

        return TenSecondSummaryReport(
            session_id=session_id,
            window_start_time=start_time,
            window_end_time=end_time,
            duration_seconds=end_time - start_time,
            chunks_analyzed=len(chunk_buffer),
            critical_event_counts=critical_counts,
            normal_event_counts=normal_counts,
            total_critical_events=total_critical,
            is_suspicious=is_suspicious,
            alert_messages=alerts
        )

    def stop_monitoring(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Safely stops the active monitoring thread and compiles session final stats."""
        with self._lock:
            if session_id not in self._active_sessions:
                logger.warning(f"Cannot stop: Session {session_id} not found.")
                return None

            session_data = self._active_sessions[session_id]
            session_data["is_running"] = False
            session_data["stop_event"].set()

        thread = session_data.get("thread")
        if thread and thread.is_alive():
            thread.join(timeout=2.0)

        total_duration = time.time() - session_data["start_time"]
        summaries = session_data["summaries"]
        total_critical = sum(s.total_critical_events for s in summaries)
        total_chunks = len(session_data["chunk_history"])
        flagged_events = session_data.get("flagged_events", [])

        self._reset_temporal_state(session_id)

        logger.info(
            f"Stopped audio monitoring for {session_id}. "
            f"Analyzed {total_chunks} chunks ({len(flagged_events)} flagged alerts) over {total_duration:.1f}s."
        )

        return {
            "session_id": session_id,
            "total_duration_seconds": round(total_duration, 2),
            "total_chunks_analyzed": total_chunks,
            "total_flagged_alerts": len(flagged_events),
            "flagged_events": flagged_events,
            "total_summaries_generated": len(summaries),
            "total_critical_events": total_critical,
            "summaries": [s.to_dict() for s in summaries]
        }

    def get_latest_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves the latest 10-second summary for an active session."""
        with self._lock:
            session_data = self._active_sessions.get(session_id)
            if not session_data or not session_data["summaries"]:
                return None
            return session_data["summaries"][-1].to_dict()

    def get_session_history(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves complete chunk and summary history for a session."""
        with self._lock:
            session_data = self._active_sessions.get(session_id)
            if not session_data:
                return None
            return {
                "session_id": session_id,
                "is_running": session_data["is_running"],
                "total_chunks": len(session_data["chunk_history"]),
                "flagged_events_count": len(session_data.get("flagged_events", [])),
                "summaries": [s.to_dict() for s in session_data["summaries"]]
            }


# Standalone singleton instance
audio_monitor = AudioMonitor()


if __name__ == "__main__":
    print("--- Audio Monitor Standalone Initialized ---")
    print(f"Loaded {len(audio_monitor.class_names)} classes.")
    print("Recording and classifying a test 1-second chunk from microphone...")
    res = audio_monitor.record_and_classify_chunk()
    print(f"Top prediction: {res.top_prediction[0]} ({res.top_prediction[1]:.3f})")
    if res.structured_event:
        print(f"Structured event: {res.structured_event.to_dict()}")
