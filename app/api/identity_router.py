"""
=============================================================================
Identity Verification API Router
=============================================================================
Exposes REST endpoints for Candidate Face Registration, Live Webcam Verification
with Countdown, and In-Exam Biometric Re-Verification.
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

from identity_verification import identity_verifier, FaceVerificationResult, EncodingResult

router = APIRouter(
    prefix="/api/identity",
    tags=["Identity Verification (Face Recognition)"]
)


# =========================================================================
# Pydantic Schemas
# =========================================================================

class Base64VerificationRequest(BaseModel):
    reference_image_base64: str = Field(..., description="Base64 encoded reference photo (CNIC/ID)")
    live_image_base64: str = Field(..., description="Base64 encoded live candidate photo")
    tolerance: Optional[float] = Field(0.50, description="Face matching tolerance threshold (default: 0.50)")


class ExtractEncodingRequest(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded photo to extract 128-d biometric encoding from")


class LiveWebcamVerifyRequest(BaseModel):
    reference_image_base64: Optional[str] = Field(None, description="Base64 reference photo")
    reference_encoding: Optional[List[float]] = Field(None, description="Pre-computed 128-d reference encoding vector")
    countdown_seconds: int = Field(5, description="Countdown timer before auto-capture (seconds)")
    camera_index: int = Field(0, description="Webcam device index")


class ReverifyFrameRequest(BaseModel):
    reference_encoding: List[float] = Field(..., description="128-d reference encoding vector")
    live_frame_base64: str = Field(..., description="Base64 encoded live frame from webcam")
    tolerance: Optional[float] = Field(0.50, description="Tolerance threshold")


# =========================================================================
# API Endpoints
# =========================================================================

@router.post(
    "/verify-files",
    summary="Verify candidate identity using uploaded image files (Multipart Form)",
    response_description="Detailed verification comparison result"
)
async def verify_identity_files(
    reference_image: UploadFile = File(..., description="Candidate CNIC / Reference photo"),
    live_image: UploadFile = File(..., description="Live candidate capture photo"),
    tolerance: float = Form(0.50, description="Matching tolerance threshold")
):
    """
    Compares uploaded reference ID photo against live candidate capture.
    Returns boolean verification status, similarity confidence score, and face distance.
    """
    try:
        ref_bytes = await reference_image.read()
        live_bytes = await live_image.read()

        if not ref_bytes or not live_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Reference image or live image file is empty."
            )

        result: FaceVerificationResult = identity_verifier.verify_candidate_images(
            reference_input=ref_bytes,
            live_image_input=live_bytes,
            tolerance=tolerance
        )

        return {
            "success": result.is_verified,
            "verification": result.to_dict()
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Face verification failed: {str(e)}"
        )


@router.post(
    "/verify-base64",
    summary="Verify candidate identity using Base64 encoded images (JSON)",
    response_description="Detailed verification comparison result"
)
async def verify_identity_base64(payload: Base64VerificationRequest):
    """
    Accepts Base64 JSON strings for reference photo and live capture.
    Designed for ASP.NET Core backend or web client integration.
    """
    try:
        result: FaceVerificationResult = identity_verifier.verify_candidate_images(
            reference_input=payload.reference_image_base64,
            live_image_input=payload.live_image_base64,
            tolerance=payload.tolerance
        )

        return {
            "success": result.is_verified,
            "verification": result.to_dict()
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Base64 verification error: {str(e)}"
        )


@router.post(
    "/extract-encoding",
    summary="Extract 128-d Biometric Face Encoding Vector",
    response_description="128-d facial feature vector and bounding box"
)
async def extract_face_encoding(payload: ExtractEncodingRequest):
    """
    Extracts 128-dimensional biometric encoding from an image.
    Enforces validation of single-face presence.
    """
    result: EncodingResult = identity_verifier.extract_face_encoding(payload.image_base64)
    if not result.success or result.encoding is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.error_message or "Could not extract face encoding"
        )

    return {
        "success": True,
        "face_count": result.face_count,
        "bounding_box": result.bounding_box,
        "encoding": result.encoding.tolist()
    }


@router.post(
    "/verify-live-camera",
    summary="Trigger local webcam verification with 5-second countdown",
    response_description="Live webcam verification result"
)
async def trigger_live_webcam_verification(payload: LiveWebcamVerifyRequest):
    """
    Opens interactive webcam on the host machine, displays 5s countdown overlay,
    captures candidate frame, and verifies against reference encoding.
    """
    ref_encoding = payload.reference_encoding

    if ref_encoding is None and payload.reference_image_base64 is not None:
        enc_res = identity_verifier.extract_face_encoding(payload.reference_image_base64)
        if not enc_res.success or enc_res.encoding is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to extract reference face: {enc_res.error_message}"
            )
        ref_encoding = enc_res.encoding

    if ref_encoding is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either reference_encoding or reference_image_base64 must be provided."
        )

    result, _ = identity_verifier.verify_live_webcam(
        reference_encoding=ref_encoding,
        countdown_seconds=payload.countdown_seconds,
        camera_index=payload.camera_index,
        show_window=True
    )

    return {
        "success": result.is_verified,
        "verification": result.to_dict()
    }


@router.post(
    "/reverify-frame",
    summary="Continuous in-exam re-verification of candidate frame",
    response_description="Quick identity match result"
)
async def reverify_frame_endpoint(payload: ReverifyFrameRequest):
    """
    Lightweight endpoint for periodic in-exam checks.
    Compares an incoming video frame against the candidate's reference encoding.
    """
    result: FaceVerificationResult = identity_verifier.reverify_frame(
        reference_encoding=payload.reference_encoding,
        live_frame=payload.live_frame_base64,
        tolerance=payload.tolerance
    )

    return {
        "success": result.is_verified,
        "verification": result.to_dict()
    }
