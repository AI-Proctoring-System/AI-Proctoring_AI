"""
=============================================================================
Proctoring Orchestrator API Router
=============================================================================
Provides end-to-end exam session lifecycle endpoints for the ASP.NET Core
backend:
1. Initialize Session & Register Reference Face
2. Pre-Exam Live Identity Verification (Countdown / Direct Capture)
3. Start Active Exam Proctoring (Audio Monitoring + Violation Logging)
4. In-Exam Periodic Candidate Re-Verification
5. Stop Exam & Generate Comprehensive Integrity Report
=============================================================================
"""

import sys
from pathlib import Path
from typing import Optional, List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from pydantic import BaseModel, Field

# Ensure root AI folder is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from proctoring_engine import proctoring_engine

router = APIRouter(
    prefix="/api/proctoring",
    tags=["Proctoring Engine Orchestrator"]
)


# =========================================================================
# Pydantic Schemas
# =========================================================================

class InitSessionJsonRequest(BaseModel):
    session_id: str = Field(..., description="Unique Exam Session ID")
    candidate_id: str = Field(..., description="Student / Candidate ID")
    candidate_name: str = Field(..., description="Student Full Name")
    reference_image_base64: str = Field(..., description="Candidate CNIC / ID Reference photo (Base64)")


class VerifyLiveJsonRequest(BaseModel):
    session_id: str = Field(..., description="Exam Session ID")
    live_image_base64: Optional[str] = Field(None, description="Optional base64 live frame. If omitted, triggers interactive webcam countdown.")
    use_interactive_webcam: bool = Field(False, description="Whether to open local host webcam with 5s countdown")
    countdown_seconds: int = Field(5, description="Countdown timer duration (seconds)")


class StartExamRequest(BaseModel):
    session_id: str = Field(..., description="Exam Session ID")


class ReverifyFaceRequest(BaseModel):
    session_id: str = Field(..., description="Exam Session ID")
    live_frame_base64: str = Field(..., description="Live webcam frame from candidate during exam (Base64)")


class StopExamRequest(BaseModel):
    session_id: str = Field(..., description="Exam Session ID")


# =========================================================================
# API Endpoints
# =========================================================================

@router.post(
    "/initialize-session-file",
    summary="Initialize session and register reference photo using file upload",
    response_description="Session initialization status"
)
async def initialize_session_file(
    session_id: str = Form(...),
    candidate_id: str = Form(...),
    candidate_name: str = Form(...),
    reference_image: UploadFile = File(...)
):
    """
    Registers candidate reference photo from multipart form data file.
    Validates single-face presence and prepares candidate for verification.
    """
    try:
        ref_bytes = await reference_image.read()
        if not ref_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded reference image is empty."
            )

        result = proctoring_engine.initialize_session(
            session_id=session_id,
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            reference_image=ref_bytes
        )

        if not result.get("success", False):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result.get("error", "Failed to initialize session")
            )

        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Session initialization error: {str(e)}"
        )


@router.post(
    "/initialize-session",
    summary="Initialize session and register reference photo using Base64 (JSON)",
    response_description="Session initialization status"
)
async def initialize_session_json(payload: InitSessionJsonRequest):
    """
    Registers candidate reference photo from Base64 string payload.
    """
    result = proctoring_engine.initialize_session(
        session_id=payload.session_id,
        candidate_id=payload.candidate_id,
        candidate_name=payload.candidate_name,
        reference_image=payload.reference_image_base64
    )

    if not result.get("success", False):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.get("error", "Failed to initialize session")
        )

    return result


@router.post(
    "/verify-candidate",
    summary="Pre-exam live candidate identity verification",
    response_description="Verification match status"
)
async def verify_candidate_endpoint(payload: VerifyLiveJsonRequest):
    """
    Performs pre-exam identity verification.
    If live_image_base64 is provided, verifies that frame.
    Otherwise, triggers local webcam with 5-second countdown overlay.
    """
    result = proctoring_engine.verify_candidate_live(
        session_id=payload.session_id,
        live_image=payload.live_image_base64,
        use_interactive_webcam=payload.use_interactive_webcam,
        countdown_seconds=payload.countdown_seconds
    )

    return result


@router.post(
    "/start-exam",
    summary="Start active exam proctoring (Launches background Audio Monitoring)",
    response_description="Exam start confirmation"
)
async def start_exam_endpoint(payload: StartExamRequest):
    """
    Starts active exam proctoring for a verified candidate.
    Spawns background YAMNet audio monitoring and begins incident tracking.
    """
    result = proctoring_engine.start_exam(session_id=payload.session_id)
    if not result.get("success", False):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.get("error", "Could not start exam")
        )

    return result


@router.post(
    "/reverify-face",
    summary="Periodic in-exam candidate face re-verification",
    response_description="Re-verification result"
)
async def reverify_candidate_face(payload: ReverifyFaceRequest):
    """
    Called periodically during exam to verify candidate identity,
    detect seat abandonment (absence), or multiple persons.
    """
    result = proctoring_engine.reverify_candidate_in_exam(
        session_id=payload.session_id,
        live_frame=payload.live_frame_base64
    )

    return result


@router.post(
    "/stop-exam",
    summary="Stop exam proctoring and generate comprehensive integrity report",
    response_description="Complete proctoring assessment report"
)
async def stop_exam_endpoint(payload: StopExamRequest):
    """
    Concludes exam session:
    - Safely terminates audio monitoring.
    - Computes overall integrity score (0-100) and risk level (LOW/MEDIUM/HIGH).
    - Returns full incident log and 10s audio summaries for ASP.NET database storage.
    """
    report = proctoring_engine.stop_exam(session_id=payload.session_id)
    if not report.get("success", False):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=report.get("error", "Could not stop exam session")
        )

    return report


@router.get(
    "/session/{session_id}/status",
    summary="Get live proctoring session status and latest metrics",
    response_description="Current session state and active telemetry"
)
async def get_session_status_endpoint(session_id: str):
    """
    Fetches live metrics, current session status, and latest 10-second audio summary.
    """
    res = proctoring_engine.get_session_status(session_id)
    if not res.get("success", False):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=res.get("error", "Session not found")
        )

    return res
