"""
FastAPI router exposing ID Card Face Extraction, Live Identity Verification,
and Continuous Exam Face Monitoring endpoints.
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.face_service import (
    extract_id_card_face,
    get_model_status,
    monitor_exam_frame,
    verify_id_against_live,
)

router = APIRouter(prefix="/api/v1/face", tags=["Facial Verification"])


class NormalizedRoi(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)
    width: float = Field(..., gt=0.0, le=1.0)
    height: float = Field(..., gt=0.0, le=1.0)


class ExtractIdRequest(BaseModel):
    image: str = Field(..., description="Base64 or data URL of camera frame showing the ID card")
    roi: Optional[NormalizedRoi] = Field(
        default=None,
        description="Optional normalized bounding box of the on-screen ID card guide overlay",
    )


class FaceEmbeddings(BaseModel):
    arcface: List[float]
    facenet512: List[float]


class VerifyIdentityRequest(BaseModel):
    live_image: str = Field(..., description="Base64 or data URL of candidate's live camera frame")
    live_frames: Optional[List[str]] = Field(
        default=None,
        description="Optional additional sequential frames for micro-motion liveness verification",
    )
    id_embeddings: Optional[FaceEmbeddings] = Field(
        default=None,
        description="Precomputed ArcFace + Facenet512 embeddings from /extract-id",
    )
    id_face_image: Optional[str] = Field(
        default=None,
        description="Fallback base64 of extracted ID card portrait if embeddings are not provided",
    )
    enforce_liveness: bool = Field(default=True)


class ReferenceEmbeddings(BaseModel):
    id_arcface: Optional[List[float]] = None
    id_facenet512: Optional[List[float]] = None
    live_arcface: Optional[List[float]] = None
    live_facenet512: Optional[List[float]] = None


class MonitorFrameRequest(BaseModel):
    live_image: str = Field(..., description="Base64 or data URL of current webcam frame")
    reference_embeddings: Optional[ReferenceEmbeddings] = None


@router.get("/status")
def face_models_status() -> Dict[str, Any]:
    return get_model_status()


@router.post("/extract-id")
def api_extract_id_card_face(payload: ExtractIdRequest) -> Dict[str, Any]:
    try:
        roi_dict = payload.roi.model_dump() if payload.roi else None
        return extract_id_card_face(payload.image, roi=roi_dict)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ID extraction failed: {exc}") from exc


@router.post("/verify")
def api_verify_identity(payload: VerifyIdentityRequest) -> Dict[str, Any]:
    try:
        emb_dict = payload.id_embeddings.model_dump() if payload.id_embeddings else None
        return verify_id_against_live(
            live_image_base64=payload.live_image,
            id_embeddings=emb_dict,
            id_face_image_base64=payload.id_face_image,
            live_frames_base64=payload.live_frames,
            enforce_liveness=payload.enforce_liveness,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Identity verification failed: {exc}") from exc


@router.post("/monitor")
def api_monitor_frame(payload: MonitorFrameRequest) -> Dict[str, Any]:
    try:
        ref_dict = (
            payload.reference_embeddings.model_dump()
            if payload.reference_embeddings
            else None
        )
        return monitor_exam_frame(
            live_image_base64=payload.live_image,
            reference_embeddings=ref_dict,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Frame monitoring failed: {exc}") from exc
