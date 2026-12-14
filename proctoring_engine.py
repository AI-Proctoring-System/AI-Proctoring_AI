"""
=============================================================================
Main Proctoring Engine Orchestrator
=============================================================================
Coordinates pre-exam identity verification and real-time in-exam audio &
face monitoring. Acts as the central integration layer between AI models
and the ASP.NET Core backend.

Workflow:
1. Pre-Exam Phase (Registration & Verification):
   - Registers candidate reference photo (CNIC/ID card/Profile).
   - Performs live identity verification (5-second countdown or live capture).
   - Confirms candidate eligibility before allowing exam start.
2. Active Exam Phase (Proctoring & Monitoring):
   - Starts real-time YAMNet Audio Monitoring on background thread.
   - Collects 10-second summary reports and critical sound alert callbacks.
   - Performs on-demand or periodic face re-verification checks.
   - Logs all suspicious incidents (Audio anomalies, Impersonation, Candidate absent).
3. Post-Exam Phase (Final Assessment & Report):
   - Gracefully terminates audio stream and monitoring threads.
   - Calculates comprehensive integrity score and cheating risk rating.
   - Produces detailed JSON incident log for ASP.NET Core backend.
=============================================================================
"""

import os
import time
import json
import logging
import threading
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [ProctoringEngine] %(message)s"
)
logger = logging.getLogger("ProctoringEngine")

# Import Modules & Config
from config import config, ProctoringConfig, LOGS_DIR
from audio_monitor import AudioMonitor, audio_monitor, SoundEvent, TenSecondSummaryReport, StructuredAudioEvent
from identity_verification import IdentityVerifier, identity_verifier, FaceVerificationResult
from backend_client import backend_client


class SessionStatus(str, Enum):
    INITIALIZED = "INITIALIZED"
    IDENTITY_VERIFIED = "IDENTITY_VERIFIED"
    IDENTITY_FAILED = "IDENTITY_FAILED"
    EXAM_IN_PROGRESS = "EXAM_IN_PROGRESS"
    COMPLETED = "COMPLETED"
    TERMINATED = "TERMINATED"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass
class IncidentLog:
    """Represents a proctoring anomaly or alert event during exam."""
    timestamp: float
    incident_type: str       # "AUDIO_CRITICAL", "FACE_ABSENT", "FACE_MISMATCH", "MULTIPLE_FACES"
    severity: str            # "INFO", "WARNING", "CRITICAL"
    details: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "incident_type": self.incident_type,
            "severity": self.severity,
            "details": self.details,
            "metadata": self.metadata
        }


@dataclass
class ProctoringSession:
    """Represents an individual student's exam proctoring session."""
    session_id: str
    candidate_id: str
    candidate_name: str
    created_at: float = field(default_factory=time.time)
    status: SessionStatus = SessionStatus.INITIALIZED
    
    # Backend Telemetry Integration
    attempt_id: Optional[str] = None
    auth_token: Optional[str] = None
    
    # Biometric Reference
    reference_encoding: Optional[np.ndarray] = None
    initial_verification_result: Optional[Dict[str, Any]] = None
    
    # Exam Timers
    exam_start_time: Optional[float] = None
    exam_end_time: Optional[float] = None
    
    # Incident & Monitoring Data
    incidents: List[IncidentLog] = field(default_factory=list)
    audio_summaries: List[Dict[str, Any]] = field(default_factory=list)
    flagged_audio_events: List[Dict[str, Any]] = field(default_factory=list)
    reverification_checks: List[Dict[str, Any]] = field(default_factory=list)
    consecutive_absent_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        duration = 0.0
        if self.exam_start_time:
            end = self.exam_end_time or time.time()
            duration = end - self.exam_start_time

        return {
            "session_id": self.session_id,
            "candidate_id": self.candidate_id,
            "candidate_name": self.candidate_name,
            "attempt_id": self.attempt_id,
            "status": self.status.value,
            "created_at": round(self.created_at, 3),
            "exam_start_time": round(self.exam_start_time, 3) if self.exam_start_time else None,
            "exam_end_time": round(self.exam_end_time, 3) if self.exam_end_time else None,
            "duration_seconds": round(duration, 2),
            "initial_verification": self.initial_verification_result,
            "total_incidents": len(self.incidents),
            "total_audio_summaries": len(self.audio_summaries),
            "total_flagged_audio_events": len(self.flagged_audio_events),
            "total_face_reverifications": len(self.reverification_checks)
        }


class ProctoringEngine:
    """
    Main Orchestrator coordinating Identity Verification and Audio Monitoring.
    """

    def __init__(
        self,
        audio_mon: Optional[AudioMonitor] = None,
        identity_ver: Optional[IdentityVerifier] = None,
        custom_config: Optional[ProctoringConfig] = None
    ):
        self.config = custom_config or config
        self.audio_monitor = audio_mon or audio_monitor
        self.identity_verifier = identity_ver or identity_verifier

        self.sessions: Dict[str, ProctoringSession] = {}
        self._lock = threading.Lock()

    # =========================================================================
    # Phase 1: Pre-Exam Registration & Identity Verification
    # =========================================================================

    def initialize_session(
        self,
        session_id: str,
        candidate_id: str,
        candidate_name: str,
        reference_image: Union[str, Path, bytes, np.ndarray],
        attempt_id: Optional[str] = None,
        auth_token: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Initializes a candidate session and registers the reference face encoding.
        
        Args:
            session_id: Unique exam session identifier.
            candidate_id: Student/Candidate ID.
            candidate_name: Student full name.
            reference_image: CNIC / Student Card / Profile photo.
            attempt_id: Optional exam attempt ID for backend telemetry.
            auth_token: Optional JWT token for backend API authentication.
            
        Returns:
            Dict containing initialization status and biometric encoding confirmation.
        """
        with self._lock:
            # 1. Extract 128-d reference face encoding
            encoding_res = self.identity_verifier.extract_face_encoding(reference_image)

            if not encoding_res.success or encoding_res.encoding is None:
                logger.error(f"Failed to register reference face for {candidate_name}: {encoding_res.error_message}")
                return {
                    "success": False,
                    "session_id": session_id,
                    "status": SessionStatus.INITIALIZED.value,
                    "error": encoding_res.error_message,
                    "message": f"Reference Photo Registration Failed: {encoding_res.error_message}"
                }

            session = ProctoringSession(
                session_id=session_id,
                candidate_id=candidate_id,
                candidate_name=candidate_name,
                attempt_id=attempt_id,
                auth_token=auth_token,
                reference_encoding=encoding_res.encoding,
                status=SessionStatus.INITIALIZED
            )
            self.sessions[session_id] = session

            logger.info(f"Initialized session {session_id} for {candidate_name} ({candidate_id}). Reference face registered.")
            return {
                "success": True,
                "session_id": session_id,
                "candidate_id": candidate_id,
                "candidate_name": candidate_name,
                "status": SessionStatus.INITIALIZED.value,
                "message": "Candidate reference face registered successfully. Ready for identity verification."
            }

    def verify_candidate_live(
        self,
        session_id: str,
        live_image: Optional[Union[str, Path, bytes, np.ndarray]] = None,
        use_interactive_webcam: bool = False,
        countdown_seconds: int = 5
    ) -> Dict[str, Any]:
        """
        Performs pre-exam identity verification by comparing live capture against registered reference.
        
        Supports both:
        - Interactive webcam with 5-second countdown on-screen UI (use_interactive_webcam=True).
        - Direct image payload from ASP.NET backend or frontend (live_image provided).
        """
        with self._lock:
            session = self.sessions.get(session_id)
            if not session:
                return {"success": False, "error": f"Session {session_id} not found."}
            if session.reference_encoding is None:
                return {"success": False, "error": "No reference face registered for this session."}
            ref_encoding = session.reference_encoding

        # 1. Perform Verification
        verification_result: FaceVerificationResult
        captured_frame = None

        if use_interactive_webcam or live_image is None:
            # Interactive webcam mode with 5s countdown
            verification_result, captured_frame = self.identity_verifier.verify_live_webcam(
                reference_encoding=ref_encoding,
                countdown_seconds=countdown_seconds
            )
        else:
            # Non-interactive / API mode with provided image
            verification_result = self.identity_verifier.reverify_frame(
                reference_encoding=ref_encoding,
                live_frame=live_image
            )

        with self._lock:
            session.initial_verification_result = verification_result.to_dict()
            if verification_result.is_verified:
                session.status = SessionStatus.IDENTITY_VERIFIED
                logger.info(f"Session {session_id} Identity Verified: {verification_result.confidence_score:.1f}% match.")
            else:
                session.status = SessionStatus.IDENTITY_FAILED
                logger.warning(f"Session {session_id} Identity Verification Failed: {verification_result.message}")

            # Log incident if verification failed
            if not verification_result.is_verified:
                session.incidents.append(IncidentLog(
                    timestamp=time.time(),
                    incident_type="INITIAL_VERIFICATION_FAILED",
                    severity="CRITICAL",
                    details=verification_result.message,
                    metadata=verification_result.to_dict()
                ))

        return {
            "success": verification_result.is_verified,
            "session_id": session_id,
            "status": session.status.value,
            "verification": verification_result.to_dict(),
            "message": verification_result.message
        }

    # =========================================================================
    # Phase 2: Active Exam Audio & Periodic Face Proctoring
    # =========================================================================

    def start_exam(
        self,
        session_id: str,
        attempt_id: Optional[str] = None,
        auth_token: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Starts active exam proctoring:
        - Validates that candidate identity was verified.
        - Spawns background YAMNet audio monitor with false-positive reduction.
        - Changes session status to EXAM_IN_PROGRESS.
        - Dispatches flagged telemetry events to the NestJS backend.
        """
        with self._lock:
            session = self.sessions.get(session_id)
            if not session:
                return {"success": False, "error": f"Session {session_id} not found."}
            if session.status != SessionStatus.IDENTITY_VERIFIED:
                return {
                    "success": False,
                    "error": f"Cannot start exam. Candidate identity is not verified (Current Status: {session.status.value})."
                }

            if attempt_id:
                session.attempt_id = attempt_id
            if auth_token:
                session.auth_token = auth_token

            session.status = SessionStatus.EXAM_IN_PROGRESS
            session.exam_start_time = time.time()

        # Define callbacks for real-time audio alerts and 10s summaries
        def on_summary_received(summary: TenSecondSummaryReport):
            with self._lock:
                sess = self.sessions.get(session_id)
                if sess:
                    sess.audio_summaries.append(summary.to_dict())
                    if summary.is_suspicious:
                        for msg in summary.alert_messages:
                            sess.incidents.append(IncidentLog(
                                timestamp=summary.window_end_time,
                                incident_type="AUDIO_CRITICAL",
                                severity="WARNING",
                                details=msg,
                                metadata=summary.to_dict()
                            ))

        def on_critical_sound_detected(event: SoundEvent, sess_id: str):
            with self._lock:
                sess = self.sessions.get(sess_id)
                if sess:
                    sess.incidents.append(IncidentLog(
                        timestamp=event.timestamp,
                        incident_type="AUDIO_CRITICAL_EVENT",
                        severity="WARNING",
                        details=f"Critical sound detected: '{event.class_name}' with confidence {event.confidence:.3f}",
                        metadata=event.to_dict()
                    ))

        def on_structured_audio_event(event_dict: Dict[str, Any], sess_id: str):
            with self._lock:
                sess = self.sessions.get(sess_id)
                if sess:
                    sess.flagged_audio_events.append(event_dict)
                    evt_type = event_dict.get("event_type", "suspicious")
                    cname = event_dict.get("detected_class", "Audio Event")
                    conf = event_dict.get("confidence", 0.0)
                    dur = event_dict.get("duration", 1.0)

                    sess.incidents.append(IncidentLog(
                        timestamp=time.time(),
                        incident_type=f"AUDIO_{evt_type.upper()}",
                        severity="WARNING" if evt_type == "human_voice" else "INFO",
                        details=f"Flagged audio event: '{cname}' (confidence: {conf:.2f}, duration: {dur:.1f}s)",
                        metadata=event_dict
                    ))

                    # Send to backend if attempt_id is available
                    if sess.attempt_id:
                        backend_client.send_ai_event(
                            attempt_id=sess.attempt_id,
                            audio_event=event_dict,
                            auth_token=sess.auth_token
                        )

        # Start live audio monitoring
        self.audio_monitor.start_monitoring(
            session_id=session_id,
            attempt_id=session.attempt_id,
            auth_token=session.auth_token,
            on_summary_callback=on_summary_received,
            on_critical_callback=on_critical_sound_detected,
            on_structured_event_callback=on_structured_audio_event
        )

        logger.info(f"Exam monitoring started for session: {session_id} (Attempt ID: {session.attempt_id})")
        return {
            "success": True,
            "session_id": session_id,
            "attempt_id": session.attempt_id,
            "status": SessionStatus.EXAM_IN_PROGRESS.value,
            "exam_start_time": round(session.exam_start_time, 3),
            "message": "Exam started. Real-time YAMNet Audio Monitoring active."
        }

    def reverify_candidate_in_exam(
        self,
        session_id: str,
        live_frame: Union[str, Path, bytes, np.ndarray]
    ) -> Dict[str, Any]:
        """
        Executes a periodic re-verification check during an active exam.
        Flags candidate substitution, seat absence, or multiple persons.
        """
        with self._lock:
            session = self.sessions.get(session_id)
            if not session:
                return {"success": False, "error": f"Session {session_id} not found."}
            if session.reference_encoding is None:
                return {"success": False, "error": "Reference encoding missing."}
            ref_encoding = session.reference_encoding

        result = self.identity_verifier.reverify_frame(ref_encoding, live_frame)

        with self._lock:
            check_data = result.to_dict()
            session.reverification_checks.append(check_data)

            # Analyze anomalies
            if not result.is_verified:
                if result.faces_detected_count == 0:
                    session.consecutive_absent_count += 1
                    severity = "CRITICAL" if session.consecutive_absent_count >= self.config.face.max_consecutive_absent_checks else "WARNING"
                    incident_type = "CANDIDATE_ABSENT"
                elif result.faces_detected_count > 1:
                    session.consecutive_absent_count = 0
                    severity = "CRITICAL"
                    incident_type = "MULTIPLE_FACES_DETECTED"
                else:
                    session.consecutive_absent_count = 0
                    severity = "CRITICAL"
                    incident_type = "CANDIDATE_MISMATCH_SUBSTITUTION"

                session.incidents.append(IncidentLog(
                    timestamp=time.time(),
                    incident_type=incident_type,
                    severity=severity,
                    details=result.message,
                    metadata=check_data
                ))
            else:
                session.consecutive_absent_count = 0

        return {
            "success": result.is_verified,
            "session_id": session_id,
            "result": check_data,
            "message": result.message
        }

    def process_external_audio_chunk(
        self,
        session_id: str,
        audio_data: np.ndarray,
        sample_rate: int = 16000
    ) -> Dict[str, Any]:
        """
        Allows processing of audio chunks transmitted over API/WebSocket from client.
        Applies false positive reduction and dispatches to backend if flagged.
        """
        chunk_result = self.audio_monitor.classify_chunk(audio_data, sample_rate, session_id=session_id)

        with self._lock:
            session = self.sessions.get(session_id)
            if session:
                if chunk_result.is_flagged_for_alert and chunk_result.structured_event:
                    event_dict = chunk_result.structured_event.to_dict()
                    session.flagged_audio_events.append(event_dict)
                    evt_type = chunk_result.structured_event.event_type
                    cname = chunk_result.structured_event.detected_class
                    conf = chunk_result.structured_event.confidence
                    dur = chunk_result.structured_event.duration

                    session.incidents.append(IncidentLog(
                        timestamp=chunk_result.timestamp,
                        incident_type=f"AUDIO_{evt_type.upper()}",
                        severity="WARNING" if evt_type == "human_voice" else "INFO",
                        details=f"Flagged audio event: '{cname}' (confidence: {conf:.2f}, duration: {dur:.1f}s)",
                        metadata=event_dict
                    ))

                    if session.attempt_id:
                        backend_client.send_ai_event(
                            attempt_id=session.attempt_id,
                            audio_event=event_dict,
                            auth_token=session.auth_token
                        )
                elif chunk_result.has_critical_sound:
                    for crit in chunk_result.critical_events:
                        session.incidents.append(IncidentLog(
                            timestamp=chunk_result.timestamp,
                            incident_type="AUDIO_CRITICAL_EVENT",
                            severity="WARNING",
                            details=f"Critical sound detected: '{crit.class_name}' ({crit.confidence:.3f})",
                            metadata=crit.to_dict()
                        ))

        return {
            "session_id": session_id,
            "chunk_classification": chunk_result.to_dict()
        }

    # =========================================================================
    # Phase 3: Post-Exam Summary & Final Reporting
    # =========================================================================

    def stop_exam(self, session_id: str) -> Dict[str, Any]:
        """
        Stops active exam proctoring, terminates audio monitoring, and computes
        the final proctoring report with integrity score and cheating risk level.
        """
        # Stop audio monitoring thread
        audio_stats = self.audio_monitor.stop_monitoring(session_id)

        with self._lock:
            session = self.sessions.get(session_id)
            if not session:
                return {"success": False, "error": f"Session {session_id} not found."}

            session.status = SessionStatus.COMPLETED
            session.exam_end_time = time.time()

            report = self._calculate_final_report(session, audio_stats)

        # Save report JSON to disk for audit
        self._save_session_report(session_id, report)

        logger.info(f"Exam stopped for session {session_id}. Risk level: {report['risk_level']}")
        return report

    def _calculate_final_report(
        self,
        session: ProctoringSession,
        audio_stats: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Calculates cheating risk score, integrity metrics, and compiles JSON report."""
        duration = 0.0
        if session.exam_start_time and session.exam_end_time:
            duration = session.exam_end_time - session.exam_start_time

        # Calculate incident breakdown
        critical_incidents = [inc for inc in session.incidents if inc.severity == "CRITICAL"]
        warning_incidents = [inc for inc in session.incidents if inc.severity == "WARNING"]

        total_audio_critical = sum(
            1 for inc in session.incidents if "AUDIO" in inc.incident_type
        )
        total_face_violations = sum(
            1 for inc in session.incidents if "FACE" in inc.incident_type or "CANDIDATE" in inc.incident_type
        )

        # Calculate Integrity Score (100 is pristine, deduct penalties)
        penalty = (len(critical_incidents) * 20.0) + (len(warning_incidents) * 5.0)
        integrity_score = max(0.0, round(100.0 - penalty, 1))

        # Determine Risk Level
        if integrity_score >= 85.0 and len(critical_incidents) == 0:
            risk_level = RiskLevel.LOW.value
        elif integrity_score >= 60.0 and len(critical_incidents) <= 2:
            risk_level = RiskLevel.MEDIUM.value
        else:
            risk_level = RiskLevel.HIGH.value

        return {
            "success": True,
            "session_id": session.session_id,
            "candidate_id": session.candidate_id,
            "candidate_name": session.candidate_name,
            "status": session.status.value,
            "duration_seconds": round(duration, 2),
            "integrity_score": integrity_score,
            "risk_level": risk_level,
            "summary": {
                "total_incidents": len(session.incidents),
                "critical_incidents_count": len(critical_incidents),
                "warning_incidents_count": len(warning_incidents),
                "audio_critical_events_count": total_audio_critical,
                "face_violations_count": total_face_violations,
                "reverification_checks_performed": len(session.reverification_checks)
            },
            "audio_statistics": audio_stats or {},
            "incident_timeline": [inc.to_dict() for inc in session.incidents],
            "initial_verification": session.initial_verification_result
        }

    def _save_session_report(self, session_id: str, report: Dict[str, Any]) -> None:
        """Persists the session report JSON to the logs directory."""
        try:
            report_file = LOGS_DIR / f"proctoring_report_{session_id}_{int(time.time())}.json"
            with open(report_file, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            logger.info(f"Saved session report to {report_file}")
        except Exception as e:
            logger.error(f"Failed to save report to file: {e}")

    def get_session_status(self, session_id: str) -> Dict[str, Any]:
        """Returns live status and metrics for a given session."""
        with self._lock:
            session = self.sessions.get(session_id)
            if not session:
                return {"success": False, "error": f"Session {session_id} not found."}

            latest_audio_summary = self.audio_monitor.get_latest_summary(session_id)
            session_dict = session.to_dict()
            session_dict["latest_audio_summary"] = latest_audio_summary
            return {"success": True, "session": session_dict}


# Standalone singleton instance
proctoring_engine = ProctoringEngine()


if __name__ == "__main__":
    print("--- Proctoring Engine Orchestrator Initialized ---")
    print(f"Active sessions: {len(proctoring_engine.sessions)}")
