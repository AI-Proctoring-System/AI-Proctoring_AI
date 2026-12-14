"""
=============================================================================
AI Proctoring System - Configuration Module
=============================================================================
Centralized settings and configuration parameters for Audio Monitoring (YAMNet),
Identity Verification (Face Recognition), Proctoring Engine Orchestration,
and FastAPI backend communication.
=============================================================================
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Set


# Base Directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
TEMP_DIR = BASE_DIR / "temp"

# Ensure runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class AudioConfig:
    """Configuration settings for YAMNet Audio Monitoring."""
    
    # Audio recording settings
    sample_rate: int = 16000               # YAMNet strictly requires 16 kHz sample rate
    chunk_duration_seconds: float = 1.0    # Duration of each audio chunk in seconds
    channels: int = 1                      # Mono recording
    audio_dtype: str = "float32"           # Float32 normalized between [-1.0, 1.0]
    
    # Analysis & Reporting intervals
    summary_interval_seconds: float = 10.0 # Time window for aggregate summary report
    
    # Detection Thresholds (Configurable)
    speech_threshold: float = 0.35         # Minimum confidence for speech / conversation detection
    whisper_threshold: float = 0.25        # Minimum confidence for whispering detection
    door_threshold: float = 0.30           # Minimum confidence for door / knock / slam detection
    background_threshold: float = 0.20     # Minimum confidence for normal ambient noise detection
    critical_threshold: float = 0.03       # Backwards compatibility sensitivity threshold
    normal_threshold: float = 0.20         # Backwards compatibility normal sound threshold
    
    # False-positive reduction parameters
    min_speech_duration_to_flag: float = 1.5   # Seconds of speech needed before triggering suspicious alert
    consecutive_chunks_required: int = 2       # Consecutive chunks required if confidence is moderate
    high_confidence_immediate_flag: float = 0.70  # Single chunk immediately flags if confidence exceeds this
    suppress_when_background_dominant: bool = True # Suppress low-confidence speech if background noise is dominant
    energy_threshold_rms: float = 0.005        # RMS energy threshold to filter digital / ambient silence
    
    # AudioSet Exact Class Categories for Suspicious vs Normal Sounds
    suspicious_speech_classes: List[str] = field(default_factory=lambda: [
        "Speech",
        "Child speech, kid speaking",
        "Conversation",
        "Narration, monologue",
        "Babbling",
        "Shout",
        "Yell",
        "Children shouting",
        "Screaming",
        "Whispering",
        "Laughter",
        "Baby laughter",
        "Giggle",
        "Snicker",
        "Belly laugh",
        "Chuckle, chortle"
    ])
    
    suspicious_door_classes: List[str] = field(default_factory=lambda: [
        "Door",
        "Sliding door",
        "Doorbell",
        "Ding-dong",
        "Knock",
        "Slam",
        "Cupboard open or close",
        "Drawer open or close"
    ])
    
    normal_background_classes: List[str] = field(default_factory=lambda: [
        "Mechanical fan",
        "Air conditioning",
        "Traffic noise, roadway noise",
        "Motor vehicle (road)",
        "Car",
        "Bus",
        "Truck",
        "Dog",
        "Bark",
        "Yip",
        "Howl",
        "Bow-wow",
        "Growling",
        "Whimper (dog)",
        "Animal",
        "Domestic animals, pets",
        "Cat",
        "Silence",
        "White noise",
        "Pink noise",
        "Static",
        "Hum",
        "Vibration",
        "Computer keyboard",
        "Typing",
        "Background noise",
        "Environmental noise"
    ])
    
    # Critical sound keywords targeted for proctoring alerts (backwards compatibility)
    critical_keywords: List[str] = field(default_factory=lambda: [
        "Knock",
        "Door",
        "Slam",
        "Speech",
        "Cupboard",
        "Cupboard open/close",
        "Cupboard open or close",
        "Conversation",
        "Whispering",
        "Drawer open or close",
        "Doorbell",
        "Laughter",
        "Screaming",
        "Snicker",
        "Chatter",
        "Yell",
        "Shout",
        "Cheering"
    ])
    
    # Model configuration
    model_handle: str = "https://tfhub.dev/google/yamnet/1"
    class_map_path: Path = DATA_DIR / "yamnet_class_map.csv"
    
    # Anomaly sensitivity
    max_critical_events_per_window: int = 2  # Max acceptable critical events before triggering suspicious flag



@dataclass
class FaceConfig:
    """Configuration settings for Face Recognition & Identity Verification."""
    
    # Biometric Matching Threshold
    tolerance: float = 0.50                # Face recognition tolerance (0.5 = high accuracy threshold)
    model_name: str = "hog"                # "hog" (CPU fast) or "cnn" (GPU accurate)
    num_jitters: int = 1                   # Number of times to resample face for encoding
    
    # Live Camera & Countdown settings
    countdown_seconds: int = 5             # Countdown in seconds before auto-capture
    camera_index: int = 0                  # Default webcam device index
    capture_width: int = 1280              # Camera frame width
    capture_height: int = 720              # Camera frame height
    
    # Re-verification settings
    reverification_interval_seconds: float = 15.0  # Interval for periodic exam checks
    max_consecutive_absent_checks: int = 3         # Alert if candidate absent for N checks
    
    # Storage
    reference_storage_dir: Path = DATA_DIR / "reference_photos"


@dataclass
class ServerConfig:
    """FastAPI Server & ASP.NET Backend integration configurations."""
    
    host: str = os.getenv("AI_SERVER_HOST", "0.0.0.0")
    port: int = int(os.getenv("AI_SERVER_PORT", "8000"))
    reload: bool = False
    cors_origins: List[str] = field(default_factory=lambda: [
        "http://localhost:3000",
        "http://localhost:5000",
        "http://localhost:5001",
        "https://localhost:7001",
        "http://localhost:5173",
        "*"
    ])
    api_prefix: str = "/api"


@dataclass
class BackendConfig:
    """Configuration for communicating with the NestJS Proctoring Backend."""
    
    api_base_url: str = os.getenv("BACKEND_API_URL", "http://localhost:5000")
    telemetry_ai_path: str = "/telemetry/{attempt_id}/ai"
    request_timeout_seconds: float = 5.0
    enabled: bool = os.getenv("BACKEND_TELEMETRY_ENABLED", "true").lower() == "true"


@dataclass
class ProctoringConfig:
    """Master configuration for Proctoring Engine."""
    
    audio: AudioConfig = field(default_factory=AudioConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)


# Global default configuration instance
config = ProctoringConfig()
