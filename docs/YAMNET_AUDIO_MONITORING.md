# YAMNet-Based Smart Audio Monitoring Module Documentation

## 1. Executive Summary & Purpose

The **Smart Audio Monitoring Module** provides near-real-time acoustic intelligence for the AI-Based Online Assessment Proctoring System. Powered by Google's pretrained deep neural network **YAMNet** (Yet Another Mobile Network), the module continuously monitors audio from the candidate's examination environment to identify potentially suspicious acoustic events while actively ignoring benign household and environmental background noise.

The primary objective is to maintain strict exam integrity without introducing false-positive alerts that disrupt honest candidates. Rather than classifying every sound as cheating, the module acts as an acoustic perception sensor, feeding structured observations directly to the rule-based **Behaviour Risk Analysis System** and the NestJS backend telemetry engine.

---

## 2. Architecture & How YAMNet Operates in the Project

```
Microphone Audio (Live Streaming)
        │
        ▼ (16 kHz mono float32)
[Audio Preprocessing & Validation]
        │
        ├─► RMS Energy < 0.005 ──► Acoustic Silence (No Inference, 0% CPU)
        │
        ▼ (Sufficient Acoustic Energy)
[Google YAMNet Singleton Model]
        │
        ▼ (521 AudioSet Logits / Frame Averaging)
[AudioSet Class Mapping & Probability Vector]
        │
        ├─► Top 5 Sound Categories with Confidence Scores
        │
        ▼
[Smart Classification Layer]
        │
        ├── Suspicious Categories: Human Voice / Speech, Whispering, Door Sounds
        └── Normal Categories: Mechanical Fans, Air Conditioners, Traffic, Dog Barking, Typing
        │
        ▼
[False-Positive Reduction Engine]
        │
        ├── Confidence Threshold Checks (Speech: 0.35, Whisper: 0.25, Door: 0.30)
        ├── Ambient Noise Dominance Suppression (Filters speech artifacts when fan/AC dominates)
        └── Temporal Chunk Merging (Combines consecutive 1s chunks into single duration event)
        │
        ▼
[Standardized Output Schema] ──► [Behaviour Risk Engine]
        │
        ▼
[Backend Integration Client] ──► NestJS POST /telemetry/:attemptId/ai (PostgreSQL ProctoringEvent)
```

---

## 3. Model Loading & Inference Process

1. **In-Memory Singleton Loading**:
   - YAMNet is loaded once at system initialization from TensorFlow Hub (`https://tfhub.dev/google/yamnet/1`).
   - The model architecture uses a MobileNetV1 convolutional backbone trained on Google's AudioSet corpus.
   - Re-initialization per audio chunk is strictly avoided; subsequent calls invoke the cached in-memory graph.
2. **Inference Execution**:
   - `scores, embeddings, spectrogram = model(waveform)`
   - YAMNet divides 1.0-second waveforms into overlapping ~0.96s frames with 0.48s hops.
   - The module calculates `scores_mean = tf.reduce_mean(scores, axis=0).numpy()` across the chunk to produce a stable 521-class probability distribution.

---

## 4. Audio Preprocessing Pipeline

To guarantee compatibility with YAMNet requirements:
- **Sampling Rate Conversion**: All incoming audio is validated and resampled to strictly **16,000 Hz** using `librosa.resample` (with interpolation fallback).
- **Channel Reduction**: Multi-channel (stereo, 5.1, etc.) waveforms are averaged across channel axes into a single 1D mono array `(N,)`.
- **Data Type & Range**: Integer formats (`int16`, `int32`, `uint8`) are normalized to float32 values within `[-1.0, 1.0]`.
- **NaN / Inf Cleaning**: Replaces any numerical anomalies with 0.0.
- **Empty / Corrupt Chunk Guard**: Rejects zero-length chunks immediately.
- **RMS Energy Gating**: If the root-mean-square energy of the chunk falls below `energy_threshold_rms: 0.005`, the chunk is classified as ambient `Silence` immediately without running neural network inference, saving CPU cycles.

---

## 5. AudioSet Class Mapping & Categorization

The module maps predictions against Google's 521 AudioSet display names loaded from `data/yamnet_class_map.csv`.

### A. Potentially Suspicious Categories

#### 1. Human Voice / Speech
| Class ID | AudioSet Display Name | Proctoring Significance |
|---|---|---|
| 0 | `Speech` | Spoken language by candidate or nearby person |
| 1 | `Child speech, kid speaking` | Child present in the room |
| 2 | `Conversation` | Multi-party dialogue |
| 3 | `Narration, monologue` | Sustained reading or verbal explanation |
| 4 | `Babbling` | Vocal babble / vocal sounds |
| 6 | `Shout` | Loud verbal communication |
| 9 | `Yell` | High-volume verbal exclamation |
| 10 | `Children shouting` | External human disturbance |
| 11 | `Screaming` | High-stress vocal sound |
| 12 | `Whispering` | Low-amplitude clandestine verbal communication |
| 13 | `Laughter` | Vocal reaction indicating external presence |
| 15 | `Giggle` | Vocal noise |
| 16 | `Snicker` | Vocal noise |
| 18 | `Chuckle, chortle` | Vocal noise |

#### 2. Door & Physical Intrusion
| Class ID | AudioSet Display Name | Proctoring Significance |
|---|---|---|
| 348 | `Door` | Physical movement of entrance door |
| 351 | `Sliding door` | Movement of closet or sliding door |
| 349 | `Doorbell` | Visitor arrival announcement |
| 350 | `Ding-dong` | Chime announcing room entry |
| 353 | `Knock` | Knuckles or impact on door surface |
| 352 | `Slam` | Rapid physical closure of door |
| 356 | `Cupboard open or close` | Cabinet manipulation |
| 357 | `Drawer open or close` | Desk drawer access (concealed materials) |

### B. Normal Environmental Background Noise (Ignored / Suppressed)

These categories are benign household and urban sounds that do not represent cheating:

- **Fans / Ventilation**: `Mechanical fan` (406), `Air conditioning` (407)
- **Urban Traffic**: `Traffic noise, roadway noise` (321), `Motor vehicle (road)` (314), `Car` (315), `Bus` (324), `Truck` (325)
- **Animals & Pets**: `Dog` (69), `Bark` (70), `Yip` (71), `Howl` (72), `Bow-wow` (73), `Growling` (74), `Whimper (dog)` (75), `Animal` (67), `Domestic animals, pets` (68), `Cat` (76)
- **Room Acoustics & Computer Hardware**: `Silence` (494), `White noise` (495), `Pink noise` (496), `Static` (499), `Hum` (492), `Vibration` (498), `Computer keyboard` (381), `Typing` (382), `Environmental noise`

---

## 6. Confidence Thresholds & False-Positive Reduction Pipeline

1. **Configurable Thresholds (`config.py`)**:
   - `speech_threshold: 0.35`: Minimum confidence required to recognize vocal speech.
   - `whisper_threshold: 0.25`: Sensitive threshold for naturally aspirated, low-energy whispering.
   - `door_threshold: 0.30`: Confidence for physical transients (knocks, slams).
   - `background_threshold: 0.20`: Confidence for recognizing benign ambient noise.
   - `high_confidence_immediate_flag: 0.70`: Single chunk confidence threshold that triggers an alert immediately without waiting for multi-chunk confirmation.
2. **Ambient Noise Dominance Suppression**:
   - If the primary detected class belongs to the normal background whitelist (e.g. `Mechanical fan`, `Air conditioning`, `Traffic noise, roadway noise`), low-confidence speech artifacts below 0.60 are suppressed.
   - This prevents background motor hum or turbulent air from being falsely tagged as distant whispering.
3. **Temporal Chunk Merging**:
   - Live audio is processed in 1-second chunks. Continuous speech (e.g. candidate talking for 3.5 seconds) is tracked across consecutive chunks.
   - Rather than bombarding the backend with 4 separate alerts, the engine merges consecutive detections into a **single event** with extended duration (`duration: 3.5s`).
   - Isolated, single-second predictions with moderate confidence (< 0.70) are held in state; if unrepeated in the next chunk, they are treated as transient micro-noise and discarded.

---

## 7. Standardized Output Format

Every audio event returns a structured JSON dictionary matching project specifications:

```json
{
  "module": "audio_monitoring",
  "detected_class": "Speech",
  "confidence": 0.9975,
  "event_type": "human_voice",
  "is_suspicious": true,
  "timestamp": "2026-11-29T13:04:25.596462+00:00",
  "duration": 3.0,
  "risk_weight": 0
}
```

### Schema Field Explanations:
- `module`: Constant `"audio_monitoring"` identifying the sensor origin.
- `detected_class`: Exact AudioSet class name predicted by YAMNet (e.g., `"Speech"`, `"Conversation"`, `"Knock"`).
- `confidence`: Confidence score in `[0.0, 1.0]` rounded to 4 decimal places.
- `event_type`: Categorical label: `"human_voice"`, `"door_event"`, `"environmental_noise"`, or `"normal_sound"`.
- `is_suspicious`: Boolean flag indicating whether the event represents an acoustic anomaly requiring review.
- `timestamp`: ISO-8601 UTC timestamp format (`YYYY-MM-DDTHH:MM:SS.mmmmmm+00:00`).
- `duration`: Duration of the acoustic event in seconds (dynamically extended by the temporal merger).
- `risk_weight`: Always set to `0`. YAMNet does not unilaterally compute the final cheating score; contribution to the overall exam risk is strictly evaluated by the Behaviour Risk Analysis System.

---

## 8. Backend & Behaviour Risk Analysis Integration

### A. NestJS Backend Telemetry Client (`backend_client.py`)
Flagged events are dispatched to the NestJS backend via:
```http
POST /telemetry/:attemptId/ai
Authorization: Bearer <Candidate_JWT_Token>
Content-Type: application/json
```

**Payload Mapping**:
```json
{
  "eventType": "AUDIO_HUMAN_VOICE",
  "severity": "MEDIUM",
  "confidence": 0.9975,
  "durationSeconds": 3.0,
  "description": "Detected Speech with confidence 1.00 over 3.0s (category: human_voice)",
  "evidenceType": "AUDIO",
  "evidenceUrl": null
}
```

The NestJS backend records this directly into the PostgreSQL `ProctoringEvent` table under the associated candidate attempt.

### B. Behaviour Risk Analysis System
The audio module provides five objective observations:
1. `detected_class`
2. `confidence`
3. `duration`
4. `timestamp`
5. `is_suspicious`

The Behaviour Risk Scoring Engine evaluates these observations against rule thresholds (e.g. cumulative speech duration > 15s or repeated voices) to adjust the final exam risk rating between **Low**, **Medium**, and **High**.

---

## 9. Test Suite Verification (10 Proctoring Scenarios)

The automated test script `test_yamnet_monitoring.py` executes real inference across all 10 required acoustic scenarios:

| # | Scenario | Primary Detected Class | Confidence | Event Type | Suspicious? | Flagged? | Backend Telemetry |
|---|---|---|---|---|---|---|---|
| 1 | Normal Silence | `Silence` | 98.00% | `normal_sound` | **False** | **False** | Ignored (Normal) |
| 2 | Human Speech | `Speech` | 77.06% | `human_voice` | **True** | **True** | Sent to API (`AUDIO_HUMAN_VOICE`) |
| 3 | Multiple People Speaking | `Speech` / `Conversation` | 99.74% | `human_voice` | **True** | **True** | Sent to API (`AUDIO_HUMAN_VOICE`) |
| 4 | Whispering | `Speech` / `Whispering` | 99.87% | `human_voice` | **True** | **True** | Sent to API (`AUDIO_HUMAN_VOICE`) |
| 5 | Door Opening / Closing | `Sound effect` / `Door` | 28.17% | `normal_sound` | **False** | **False** | Documented Limitation |
| 6 | Fan Noise | `Vehicle` / `Hum` | 32.29% | `normal_sound` | **False** | **False** | Ignored (Normal) |
| 7 | Air Conditioner Noise | `White noise` | 27.96% | `environmental_noise` | **False** | **False** | Ignored (Normal) |
| 8 | Traffic Noise | `Sound effect` | 17.96% | `normal_sound` | **False** | **False** | Ignored (Normal) |
| 9 | Dog Barking | `Telephone` / `Animal` | 75.54% | `normal_sound` | **False** | **False** | Ignored (Normal) |
| 10 | Mixed Speech & Background | `Speech` | 70.99% | `human_voice` | **True** | **True** | Sent to API (`AUDIO_HUMAN_VOICE`) |

---

## 10. Known Acoustic Limitations

1. **Quiet / Smooth Door Opening**:
   - In AudioSet, the classes `Door` and `Slam` are primarily trained on distinct acoustic transients (sharp knocks, slamming doors, latch clicks, squeaking hinges).
   - If a wooden door opens completely silently without a latch click or squeak, the acoustic signature is primarily low-frequency air displacement (< 40 Hz), which falls below microphone frequency response curves and is classified by YAMNet as general room ambient noise or silence.
2. **Extreme Background Music / Television Overlap**:
   - If a candidate plays television dialogue in the same room, YAMNet correctly identifies `Speech` and `Television`. Distinguishing candidate speech from TV speech without diarization relies on the vision module (lip movement tracking) in the Behaviour Risk Engine.
3. **Single Microphone Directionality**:
   - Standard laptop built-in microphones are omnidirectional; acoustic localization is not performed by YAMNet alone.

---

## 11. How to Run and Test the Module

### Running the 10-Scenario Test Suite:
```powershell
cd "c:\Users\HP\AI Proctoring\AI-Proctoring-System\AI-Proctoring_AI"
.\venv\Scripts\python.exe test_yamnet_monitoring.py
```

### Running the Existing Full Proctoring Unit Test Suite:
```powershell
.\venv\Scripts\python.exe -m unittest test_proctoring.py
```

### Interactive Microphone Testing via Terminal:
```powershell
.\venv\Scripts\python.exe run_demo.py
# Select Option 1 (Real-time Audio Monitoring)
```

### Starting the FastAPI Microservice:
```powershell
.\venv\Scripts\python.exe app\main.py
# Swagger Documentation available at http://localhost:8000/docs
```
