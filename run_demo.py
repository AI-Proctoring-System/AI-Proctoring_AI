"""
=============================================================================
Interactive Terminal Runner for AI Proctoring Models
=============================================================================
Quickly test and run individual AI models or full proctoring from the terminal:
1. Audio Monitoring (YAMNet microphone test)
2. Identity Verification (Webcam with 5-second countdown)
3. Full Proctoring Session (Pre-exam face check + Exam Audio Monitoring)
4. Start FastAPI Server
=============================================================================
"""

import sys
import time
import os
from pathlib import Path
import cv2

# Set path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio_monitor import audio_monitor
from identity_verification import identity_verifier
from proctoring_engine import proctoring_engine


def run_audio_monitoring_demo():
    print("\n" + "="*60)
    print(">>> 1. REAL-TIME AUDIO MONITORING (Google YAMNet)")
    print("="*60)
    print("Recording 1-second audio chunk from your microphone...")
    print("Please make some sound (e.g. speak, tap desk, or stay silent)...")
    
    result = audio_monitor.record_and_classify_chunk(duration=1.0)
    
    print("\n--- Audio Analysis Result ---")
    print(f"Top Sound Category: {result.top_prediction[0]} (Confidence: {result.top_prediction[1]*100:.1f}%)")
    if result.structured_event:
        print(f"Classification Event Type: {result.structured_event.event_type}")
        print(f"Is Suspicious: {result.structured_event.is_suspicious}")
        print(f"Flagged for Review: {'YES [ALERT]' if result.is_flagged_for_alert else 'NO (Normal/Suppressed)'}")
        print(f"Structured JSON Output:\n{result.structured_event.to_dict()}")
    
    if result.top_predictions:
        print("\n[TOP YAMNet PREDICTIONS]:")
        for name, score in result.top_predictions[:5]:
            print(f"  - {name:<30}: Confidence = {score*100:.1f}%")
        
    if result.critical_events:
        print("\n[CRITICAL SOUNDS DETECTED]:")
        for event in result.critical_events:
            print(f"  - {event.class_name}: Confidence = {event.confidence:.3f}")


def run_identity_verification_demo():
    print("\n" + "="*60)
    print(">>> 2. IDENTITY VERIFICATION (Face Recognition & 5s Countdown)")
    print("="*60)
    print("Step 1: Capturing Reference Photo (Candidate Registration)...")
    print("Webcam will open. Look at the camera and wait 5 seconds (or press 'C' to capture).")
    
    # Capture Reference photo using webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Please verify camera permissions.")
        return
        
    print("Opening camera for Reference Photo capture...")
    time.sleep(1)
    ret, ref_frame = cap.read()
    cap.release()
    
    if not ret or ref_frame is None:
        print("[ERROR] Failed to capture reference photo.")
        return
        
    ref_res = identity_verifier.extract_face_encoding(ref_frame)
    if not ref_res.success or ref_res.encoding is None:
        print(f"[ERROR] Reference Photo: {ref_res.error_message}")
        return
        
    print("[SUCCESS] Reference Face Encoding Generated (128-d vector).")
    
    # Step 2: Live Verification with 5s countdown
    print("\nStep 2: Starting Pre-Exam Live Verification with 5-second countdown...")
    print("Look at the camera window that opens. Press 'C' to capture early or wait for countdown.")
    
    ver_res, _ = identity_verifier.verify_live_webcam(
        reference_encoding=ref_res.encoding,
        countdown_seconds=5,
        camera_index=0,
        show_window=True
    )
    
    print("\n--- Biometric Verification Outcome ---")
    print(f"Verified: {ver_res.is_verified}")
    print(f"Confidence Score: {ver_res.confidence_score:.1f}%")
    print(f"Face Distance: {ver_res.distance:.4f} (Tolerance: {ver_res.tolerance})")
    print(f"Message: {ver_res.message}")


def run_full_proctoring_demo():
    print("\n" + "="*60)
    print(">>> 3. FULL EXAM PROCTORING SESSION DEMO")
    print("="*60)
    session_id = f"demo_session_{int(time.time())}"
    candidate_id = "STD-001"
    candidate_name = "Candidate 1"
    
    print(f"Initializing exam session '{session_id}' for {candidate_name}...")
    
    # 1. Capture reference frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return
    ret, ref_frame = cap.read()
    cap.release()
    
    if not ret:
        print("[ERROR] Camera frame capture failed.")
        return
        
    init_res = proctoring_engine.initialize_session(
        session_id=session_id,
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        reference_image=ref_frame
    )
    if not init_res.get("success", False):
        print(f"[ERROR] Session Init Failed: {init_res.get('error')}")
        return
        
    print("[OK] Candidate Registered.")
    
    # 2. Live verification
    print("Running Pre-Exam Face Verification (5s countdown)...")
    ver = proctoring_engine.verify_candidate_live(session_id, use_interactive_webcam=True, countdown_seconds=5)
    if not ver.get("success", False):
        print(f"[FAILED] Verification Failed: {ver.get('message')}")
        return
        
    print("[OK] Identity Verified.")
    
    # 3. Start Exam & Audio Monitor
    print("\nStarting Active Exam Proctoring (Monitoring audio for 12 seconds)...")
    proctoring_engine.start_exam(session_id)
    
    for i in range(12, 0, -1):
        print(f"Exam in progress... {i} seconds remaining (speak or make sound to test alerts)")
        time.sleep(1)
        
    # 4. Stop Exam & Generate Report
    print("\nStopping Exam and compiling final report...")
    report = proctoring_engine.stop_exam(session_id)
    
    print("\n" + "="*60)
    print(">>> FINAL PROCTORING REPORT")
    print("="*60)
    print(f"Session ID: {report['session_id']}")
    print(f"Candidate: {report['candidate_name']} ({report['candidate_id']})")
    print(f"Status: {report['status']}")
    print(f"Duration: {report['duration_seconds']}s")
    print(f"Integrity Score: {report['integrity_score']} / 100.0")
    print(f"Cheating Risk Level: {report['risk_level']}")
    print(f"Total Incidents: {report['summary']['total_incidents']}")
    print(f"Audio Critical Events: {report['summary']['audio_critical_events_count']}")


def main():
    print("""
=============================================================================
   AI Proctoring System - Terminal Interactive Launcher
=============================================================================
Select an option:
  [1] Run Automated Test Suite (Fast unit tests of all models)
  [2] Test Audio Monitoring (YAMNet Live Microphone Classification)
  [3] Test Identity Verification (Live Webcam with 5s Countdown)
  [4] Test Full Proctoring Engine (Identity Check + Audio Monitoring Exam)
  [5] Start FastAPI Server (for ASP.NET Backend API integration)
  [0] Exit
=============================================================================
""")
    choice = input("Enter choice (0-5): ").strip()
    
    if choice == "1":
        import subprocess
        subprocess.run([sys.executable, "test_proctoring.py"])
    elif choice == "2":
        run_audio_monitoring_demo()
    elif choice == "3":
        run_identity_verification_demo()
    elif choice == "4":
        run_full_proctoring_demo()
    elif choice == "5":
        import subprocess
        print("Starting FastAPI Server at http://127.0.0.1:8000 ... (Press Ctrl+C to stop)")
        subprocess.run([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"])
    elif choice == "0":
        print("Exiting.")
    else:
        print("Invalid choice.")


if __name__ == "__main__":
    main()
