"""
=============================================================================
Audio Service Wrapper
=============================================================================
Provides clean interface for audio processing, voice activity, and YAMNet
sound classification.
=============================================================================
"""

import sys
from pathlib import Path
from typing import Dict, Any, Union
import numpy as np

# Ensure root directory in path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio_monitor import audio_monitor, ChunkClassificationResult


def classify_audio(audio_data: Union[np.ndarray, str, Path], sample_rate: int = 16000) -> Dict[str, Any]:
    """
    Classifies an audio segment using Google's pretrained YAMNet model.
    """
    if isinstance(audio_data, (str, Path)):
        import soundfile as sf
        waveform, sr = sf.read(str(audio_data), dtype='float32')
        result: ChunkClassificationResult = audio_monitor.classify_chunk(waveform, input_sample_rate=sr)
    else:
        result: ChunkClassificationResult = audio_monitor.classify_chunk(audio_data, input_sample_rate=sample_rate)

    return result.to_dict()


def start_session_audio_monitoring(session_id: str) -> bool:
    """
    Starts background live microphone monitoring for a proctoring session.
    """
    return audio_monitor.start_monitoring(session_id)


def stop_session_audio_monitoring(session_id: str) -> Dict[str, Any]:
    """
    Stops background live microphone monitoring for a proctoring session.
    """
    return audio_monitor.stop_monitoring(session_id) or {}


def get_latest_session_audio_summary(session_id: str) -> Dict[str, Any]:
    """
    Retrieves the most recent 10-second summary report for a session.
    """
    return audio_monitor.get_latest_summary(session_id) or {}
