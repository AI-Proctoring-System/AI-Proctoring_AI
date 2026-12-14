"""
=============================================================================
Audio Monitoring API Router (Google YAMNet)
=============================================================================
Exposes REST endpoints for Audio Chunk Classification, Live Microphone Monitoring,
10-Second Summary Status Querying, and Category/Threshold inspection.
=============================================================================
"""

import sys
import io
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from pydantic import BaseModel, Field
import numpy as np

# Ensure root AI folder is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import config
from audio_monitor import audio_monitor, ChunkClassificationResult

router = APIRouter(
    prefix="/api/audio",
    tags=["Audio Monitoring (YAMNet)"]
)


# =========================================================================
# Pydantic Schemas
# =========================================================================

class StartMonitoringRequest(BaseModel):
    session_id: str = Field(..., description="Unique exam session ID to bind audio monitoring to")
    attempt_id: Optional[str] = Field(None, description="Optional exam attempt ID for NestJS telemetry forwarding")
    auth_token: Optional[str] = Field(None, description="Optional candidate JWT auth token")


class StopMonitoringRequest(BaseModel):
    session_id: str = Field(..., description="Exam session ID to terminate audio monitoring for")


class RawAudioPayloadRequest(BaseModel):
    session_id: Optional[str] = Field(None, description="Optional session ID for temporal speech merging")
    audio_samples: List[float] = Field(..., description="1-second audio samples array (float32 [-1.0, 1.0])")
    sample_rate: int = Field(16000, description="Sampling rate (default: 16000)")


# =========================================================================
# API Endpoints
# =========================================================================

@router.get(
    "/categories",
    summary="Get configured sound categories and detection thresholds",
    response_description="Active category lists and threshold parameters"
)
async def get_audio_categories():
    """
    Returns configured AudioSet categories distinguishing suspicious human voices and
    door intrusion sounds from normal environmental noise (fans, AC, traffic, dogs barking).
    """
    return {
        "success": True,
        "sample_rate": config.audio.sample_rate,
        "thresholds": {
            "speech_threshold": config.audio.speech_threshold,
            "whisper_threshold": config.audio.whisper_threshold,
            "door_threshold": config.audio.door_threshold,
            "ringtone_threshold": config.audio.ringtone_threshold,
            "media_threshold": config.audio.media_threshold,
            "background_threshold": config.audio.background_threshold,
            "min_speech_duration_to_flag": config.audio.min_speech_duration_to_flag,
            "consecutive_chunks_required": config.audio.consecutive_chunks_required
        },
        "suspicious_categories": {
            "human_voice": config.audio.suspicious_speech_classes,
            "door_events": config.audio.suspicious_door_classes,
            "mobile_ringtone": config.audio.suspicious_ringtone_classes,
            "media_playback": config.audio.suspicious_media_classes
        },
        "normal_background_categories": config.audio.normal_background_classes
    }


@router.post(
    "/analyze-chunk-file",
    summary="Classify a 1-second audio chunk from an uploaded file (WAV/MP3)",
    response_description="Structured classification with suspicious status and confidence"
)
async def analyze_audio_chunk_file(
    audio_file: UploadFile = File(..., description="1-second audio file segment"),
    sample_rate: int = Form(16000, description="Target sample rate")
):
    """
    Classifies an uploaded audio file segment using YAMNet.
    Applies false-positive reduction, background suppression, and returns standardized output.
    """
    try:
        audio_bytes = await audio_file.read()
        if not audio_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded audio file is empty."
            )

        try:
            import soundfile as sf
            data, sr = sf.read(io.BytesIO(audio_bytes), dtype='float32')
        except Exception:
            import librosa
            data, sr = librosa.load(io.BytesIO(audio_bytes), sr=sample_rate, mono=True)

        result: ChunkClassificationResult = audio_monitor.classify_chunk(data, input_sample_rate=sr)

        return {
            "success": True,
            "classification": result.to_dict(),
            "event": result.structured_event.to_dict() if result.structured_event else None,
            "is_suspicious": result.structured_event.is_suspicious if result.structured_event else False,
            "is_flagged": result.is_flagged_for_alert
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio classification failed: {str(e)}"
        )


@router.post(
    "/analyze-chunk-raw",
    summary="Classify raw float32 audio samples array via JSON",
    response_description="Classification results and standardized audio event"
)
async def analyze_audio_chunk_raw(payload: RawAudioPayloadRequest):
    """
    Accepts raw floating point audio samples from client microphone buffer.
    """
    try:
        audio_array = np.array(payload.audio_samples, dtype=np.float32)
        result: ChunkClassificationResult = audio_monitor.classify_chunk(
            audio_data=audio_array,
            input_sample_rate=payload.sample_rate,
            session_id=payload.session_id
        )

        return {
            "success": True,
            "classification": result.to_dict(),
            "event": result.structured_event.to_dict() if result.structured_event else None,
            "is_suspicious": result.structured_event.is_suspicious if result.structured_event else False,
            "is_flagged": result.is_flagged_for_alert
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Raw audio analysis error: {str(e)}"
        )


@router.post(
    "/start-monitoring",
    summary="Start live microphone monitoring thread for a session",
    response_description="Confirmation of active monitoring"
)
async def start_live_audio_monitoring(payload: StartMonitoringRequest):
    """
    Spawns real-time sounddevice recording and YAMNet evaluation in background.
    Automatically generates tumbling 10-second summary reports and suppresses false positives.
    """
    try:
        started = audio_monitor.start_monitoring(
            session_id=payload.session_id,
            attempt_id=payload.attempt_id,
            auth_token=payload.auth_token
        )
        return {
            "success": started,
            "session_id": payload.session_id,
            "attempt_id": payload.attempt_id,
            "message": "Live YAMNet audio monitoring started successfully."
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start audio monitor: {str(e)}"
        )


@router.post(
    "/stop-monitoring",
    summary="Stop live microphone monitoring and return session audio summary",
    response_description="Aggregate audio summary and statistics"
)
async def stop_live_audio_monitoring(payload: StopMonitoringRequest):
    """
    Terminates the live recording thread for the session and returns
    full breakdown of all 10-second window reports and critical sound counts.
    """
    try:
        stats = audio_monitor.stop_monitoring(session_id=payload.session_id)
        if stats is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No active audio monitoring session found for ID: {payload.session_id}"
            )

        return {
            "success": True,
            "session_id": payload.session_id,
            "audio_statistics": stats
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to stop audio monitor: {str(e)}"
        )


@router.get(
    "/status/{session_id}",
    summary="Get latest 10-second audio summary report for an active session",
    response_description="Latest 10-second window summary"
)
async def get_audio_session_status(session_id: str):
    """
    Retrieves the most recent 10-second summary report (critical events count,
    normal sounds count, and suspicious flag) for the specified session.
    """
    summary = audio_monitor.get_latest_summary(session_id)
    if summary is None:
        return {
            "success": True,
            "session_id": session_id,
            "has_summary": False,
            "message": "No 10-second summary generated yet or session inactive."
        }

    return {
        "success": True,
        "session_id": session_id,
        "has_summary": True,
        "latest_summary": summary
    }
