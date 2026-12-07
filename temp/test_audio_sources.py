import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import soundfile as sf
from scipy import signal
from audio_monitor import audio_monitor

def test_door():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    audio = np.zeros(sr, dtype=np.float32)
    for knock_time in [0.2, 0.45, 0.7]:
        k_idx = int(knock_time * sr)
        k_len = int(0.06 * sr)
        kt = t[:k_len]
        rap = (np.sin(2 * np.pi * 175 * kt) * np.exp(-kt * 45) +
               0.5 * np.sin(2 * np.pi * 320 * kt) * np.exp(-kt * 60) +
               0.3 * np.random.normal(0, 1, k_len) * np.exp(-kt * 100))
        audio[k_idx:k_idx + k_len] += rap
    
    res = audio_monitor.classify_chunk(audio, sr)
    print("DOOR / KNOCK RESULT:")
    print("Top 5:", res.top_predictions)
    print("Critical events:", [e.to_dict() for e in res.critical_events])
    print("Structured event:", res.structured_event.to_dict() if res.structured_event else None)

def test_dog():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    audio = np.zeros(sr, dtype=np.float32)
    for b_time in [0.2, 0.6]:
        b_idx = int(b_time * sr)
        b_len = int(0.22 * sr)
        bt = t[:b_len]
        pitch = 480 - 100 * (bt / 0.22)
        env = (np.sin(np.pi * bt / 0.22) ** 1.8)
        sig = (0.7 * np.sin(2 * np.pi * pitch * bt) +
               0.5 * np.sin(2 * np.pi * (2 * pitch) * bt) +
               0.3 * np.sin(2 * np.pi * (3 * pitch) * bt) +
               0.2 * np.random.normal(0, 0.5, b_len)) * env
        audio[b_idx:b_idx + b_len] += sig
    res = audio_monitor.classify_chunk(audio, sr)
    print("\nDOG BARK RESULT:")
    print("Top 5:", res.top_predictions)
    print("Structured event:", res.structured_event.to_dict() if res.structured_event else None)

test_door()
test_dog()
