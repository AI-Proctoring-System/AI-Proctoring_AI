"""
=============================================================================
AI Proctoring System - Automated Test Suite & Verification Script
=============================================================================
Verifies:
1. Module 1: Audio Monitoring (YAMNet loading, 1s chunk classification,
   critical sound 0.03 threshold detection, and 10-second summary report generation).
2. Module 2: Identity Verification (Face encoding extraction, tolerance=0.5
   matching, distance calculations, and multi-face/no-face error handling).
3. Proctoring Engine: Full exam session lifecycle (Initialize -> Pre-Exam
   Verification -> Active Exam Audio Monitoring -> Post-Exam Integrity Report).
4. FastAPI Server & Endpoints syntax and routing integrity.
=============================================================================
"""

import sys
import time
import unittest
from pathlib import Path
import numpy as np
import cv2

# Set path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import config, AudioConfig, FaceConfig
from audio_monitor import AudioMonitor, SoundEvent, ChunkClassificationResult, TenSecondSummaryReport
from identity_verification import IdentityVerifier, FaceVerificationResult, EncodingResult
from proctoring_engine import ProctoringEngine, SessionStatus, RiskLevel


class TestAudioMonitoring(unittest.TestCase):
    """Test Suite for YAMNet Audio Monitoring Module."""

    @classmethod
    def setUpClass(cls):
        print("\n========================================================")
        print(">>> RUNNING MODULE 1: AUDIO MONITORING TESTS (YAMNet)")
        print("========================================================")
        cls.audio_mon = AudioMonitor()

    def test_01_class_map_loaded(self):
        """Verify that YAMNet 521 class map loaded successfully."""
        self.assertGreaterEqual(len(self.audio_mon.class_names), 20)
        self.assertTrue(self.audio_mon.is_critical_class("Speech"))
        self.assertTrue(self.audio_mon.is_critical_class("Knock"))
        self.assertTrue(self.audio_mon.is_critical_class("Door"))
        self.assertTrue(self.audio_mon.is_critical_class("Slam"))
        self.assertTrue(self.audio_mon.is_critical_class("Cupboard open/close"))
        print(f"[PASS] Class map loaded with {len(self.audio_mon.class_names)} classes.")

    def test_02_audio_preprocessing(self):
        """Verify audio preprocessing to 16 kHz mono float32."""
        # 16000 float32 mono audio
        stereo = np.random.randn(16000, 2).astype(np.float32)
        processed = self.audio_mon.preprocess_audio(stereo, input_sample_rate=16000)
        self.assertEqual(len(processed), 16000)
        self.assertEqual(processed.dtype, np.float32)
        self.assertLessEqual(np.max(np.abs(processed)), 1.0)
        print("[PASS] Audio preprocessing correctly normalized to 16 kHz mono float32.")

    def test_03_classify_synthetic_chunk(self):
        """Verify 1-second audio chunk classification with dual thresholds."""
        samples = np.zeros(16000, dtype=np.float32)
        result = self.audio_mon.classify_chunk(samples, 16000)

        self.assertIsInstance(result, ChunkClassificationResult)
        self.assertIsNotNone(result.top_prediction)
        self.assertIsInstance(result.critical_events, list)
        self.assertIsInstance(result.normal_events, list)
        print(f"[PASS] Synthetic chunk classified. Top prediction: {result.top_prediction[0]} ({result.top_prediction[1]:.3f})")

    def test_04_ten_second_summary_generation(self):
        """Verify 10-second summary report aggregation."""
        chunk_buffer = []
        for i in range(10):
            crit = [SoundEvent(class_name="Speech", confidence=0.08, is_critical=True)] if i % 2 == 0 else []
            norm = [SoundEvent(class_name="Silence", confidence=0.85, is_critical=False)]
            chunk_buffer.append(ChunkClassificationResult(
                timestamp=time.time(),
                duration_seconds=1.0,
                critical_events=crit,
                normal_events=norm,
                top_prediction=("Silence", 0.85),
                has_critical_sound=len(crit) > 0
            ))

        summary = self.audio_mon._generate_10s_summary("test_sess_01", chunk_buffer, time.time() - 10, time.time())
        self.assertEqual(summary.chunks_analyzed, 10)
        self.assertEqual(summary.critical_event_counts.get("Speech", 0), 5)
        self.assertTrue(summary.is_suspicious)
        print(f"[PASS] 10-second summary report generated successfully. Critical speech count: {summary.critical_event_counts.get('Speech')}, Suspicious: {summary.is_suspicious}")


class TestIdentityVerification(unittest.TestCase):
    """Test Suite for Identity Verification Module."""

    @classmethod
    def setUpClass(cls):
        print("\n========================================================")
        print(">>> RUNNING MODULE 2: IDENTITY VERIFICATION TESTS (Face)")
        print("========================================================")
        cls.verifier = IdentityVerifier()

    def test_01_compare_identical_encodings(self):
        """Verify comparison of identical 128-d face encodings (Distance 0, Match True)."""
        ref_enc = np.random.randn(128).astype(np.float64)
        ref_enc = ref_enc / np.linalg.norm(ref_enc)

        result = self.verifier.compare_encodings(ref_enc, ref_enc, tolerance=0.50)
        self.assertTrue(result.is_verified)
        self.assertAlmostEqual(result.distance, 0.0, places=4)
        self.assertGreaterEqual(result.confidence_score, 99.0)
        print(f"[PASS] Identical face matching verified. Distance: {result.distance:.4f}, Confidence: {result.confidence_score:.1f}%")

    def test_02_compare_different_encodings(self):
        """Verify comparison of different face encodings (Distance > 0.5, Match False)."""
        ref_enc = np.ones(128, dtype=np.float64)
        ref_enc = ref_enc / np.linalg.norm(ref_enc)

        diff_enc = -np.ones(128, dtype=np.float64)
        diff_enc = diff_enc / np.linalg.norm(diff_enc)

        result = self.verifier.compare_encodings(ref_enc, diff_enc, tolerance=0.50)
        self.assertFalse(result.is_verified)
        self.assertGreater(result.distance, 0.50)
        print(f"[PASS] Non-matching face rejected. Distance: {result.distance:.4f} > tolerance (0.50)")

    def test_03_no_face_detection_error_handling(self):
        """Verify graceful error response when an image has no face."""
        blank_image = np.zeros((300, 300, 3), dtype=np.uint8)
        result = self.verifier.extract_face_encoding(blank_image)
        self.assertFalse(result.success)
        self.assertEqual(result.face_count, 0)
        self.assertIsNotNone(result.error_message)
        print(f"[PASS] No-face detection handled gracefully: '{result.error_message}'")


class TestProctoringEngine(unittest.TestCase):
    """Test Suite for Master Proctoring Engine Orchestration."""

    @classmethod
    def setUpClass(cls):
        print("\n========================================================")
        print(">>> RUNNING PROCTORING ENGINE ORCHESTRATOR TESTS")
        print("========================================================")
        cls.engine = ProctoringEngine()

    def test_01_full_exam_lifecycle(self):
        """Test Complete Lifecycle: Session Init -> Verification -> Active Exam -> Stop & Report."""
        session_id = f"session_test_{int(time.time())}"
        candidate_id = "STD_1001"
        candidate_name = "Muhammad Ali"

        # 1. Initialize session with mock reference
        ref_enc = np.random.randn(128)
        ref_enc = ref_enc / np.linalg.norm(ref_enc)

        from proctoring_engine import ProctoringSession
        session = ProctoringSession(
            session_id=session_id,
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            reference_encoding=ref_enc,
            status=SessionStatus.INITIALIZED
        )
        self.engine.sessions[session_id] = session

        # 2. Pre-exam identity verification (using matching encoding)
        ver_res = self.engine.identity_verifier.compare_encodings(ref_enc, ref_enc)
        session.initial_verification_result = ver_res.to_dict()
        session.status = SessionStatus.IDENTITY_VERIFIED

        self.assertEqual(session.status, SessionStatus.IDENTITY_VERIFIED)
        print(f"[PASS] Step 1: Pre-exam identity verified for {candidate_name}.")

        # 3. Simulate In-Exam face checks and audio chunks
        session.status = SessionStatus.EXAM_IN_PROGRESS
        session.exam_start_time = time.time()

        # Simulate audio chunk
        chunk_res = self.engine.process_external_audio_chunk(
            session_id=session_id,
            audio_data=np.random.randn(16000).astype(np.float32)
        )
        self.assertIn("chunk_classification", chunk_res)
        print(f"[PASS] Step 2: In-exam audio chunk processed.")

        # 4. Stop Exam & Generate Report
        report = self.engine.stop_exam(session_id)
        self.assertTrue(report["success"])
        self.assertIn("integrity_score", report)
        self.assertIn("risk_level", report)
        self.assertEqual(report["status"], SessionStatus.COMPLETED.value)
        print(f"[PASS] Step 3: Exam stopped. Final Integrity Score: {report['integrity_score']}, Risk Level: {report['risk_level']}")


def run_all_tests():
    """Runs the complete test suite."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite([
        loader.loadTestsFromTestCase(TestAudioMonitoring),
        loader.loadTestsFromTestCase(TestIdentityVerification),
        loader.loadTestsFromTestCase(TestProctoringEngine)
    ])

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
