import os
import sys
import time
from pathlib import Path

# Ensure UTF-8 encoding on Windows before importing ML libraries
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("PYTHONUTF8", "1")

# Ensure root AI directory is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import config
from app.api import face_verification
from app.api.audio_router import router as audio_router
from app.api.identity_router import router as identity_router
from app.api.proctoring_router import router as proctoring_router
from app.services.face_service import get_model_status, warmup_models
from app.services.gaze_service import (
    analyze_gaze_and_neck,
    get_gaze_model_status,
    warmup_gaze_model,
)
from app.services.vision_service import InvalidImageError, analyze_frame_bytes


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger("ai_service")


def _background_warmup() -> None:
    logger.info("Background warmup: loading pretrained ML models...")
    status = warmup_models()
    gaze_status = warmup_gaze_model()
    logger.info("Background warmup complete. Models status: %s | Gaze: %s", status, gaze_status)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting AI Proctoring Service (non-blocking model warmup)...")
    threading.Thread(target=_background_warmup, daemon=True).start()
    yield
    logger.info("Shutting down AI Proctoring Service.")


app = FastAPI(
    title="AI Proctoring System - AI Service",
    description=(
        "AI capabilities including Google YAMNet smart audio monitoring, "
        "face verification (YuNet/RetinaFace + ArcFace + FaceNet512 + FasNet), "
        "YOLO object detection, and live exam monitoring."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    try:
        response = await call_next(request)
        process_time = time.time() - start_time
        response.headers["X-Process-Time"] = f"{process_time:.4f}s"
        return response
    except Exception as exc:
        process_time = time.time() - start_time
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "Internal Server Error",
                "detail": str(exc),
                "process_time": f"{process_time:.4f}s",
            },
        )


@app.get("/", tags=["Health & System"])
def read_root():
    return {
        "message": "Welcome to the AI Proctoring System AI Service API",
        "status": "ONLINE",
        "models": {
            **get_model_status(),
            "mediapipe_gaze": get_gaze_model_status(),
        },
        "modules": {
            "audio_monitoring": "Google YAMNet (521 AudioSet classes)",
            "identity_verification": "YuNet/RetinaFace + ArcFace + FaceNet512 + FasNet",
            "gaze_and_neck_tracking": "MediaPipe FaceLandmarker (Eyeball Gaze + 3D Head/Neck Pose)",
            "vision_monitoring": "Dual YOLO Object & Person Detection",
            "orchestrator": "Proctoring Session Engine Active",
        },
        "docs_url": "/docs",
    }


@app.get("/health", tags=["Health & System"])
def health_check():
    model_info = get_model_status()
    gaze_info = get_gaze_model_status()
    return {
        "status": "healthy" if model_info["ready"] else "warming_up",
        "service": "AI Proctoring AI Service",
        "models": {
            **model_info["models"],
            "mediapipe_gaze": gaze_info["ready"],
        },
    }


class GazeAnalyzeRequest(BaseModel):
    live_image: str
    session_id: str | None = None


@app.post("/api/gaze/analyze", tags=["MediaPipe Gaze & Neck Tracking"])
def analyze_gaze_frame(payload: GazeAnalyzeRequest):
    """
    Analyze a live exam webcam frame with MediaPipe to track eyeball gaze direction
    (Center, Looking Left/Right/Up/Down) and 3D head/neck pose (yaw, pitch, roll).
    """
    try:
        return analyze_gaze_and_neck(
            live_image_base64=payload.live_image,
            session_id=payload.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gaze analysis failed: {exc}") from exc


@app.post("/api/vision/analyze", tags=["Vision Monitoring"])
async def analyze_vision_frame(
    file: UploadFile = File(...),
    attempt_id: str | None = Form(None),
):
    """
    Receives an exam webcam snapshot and optional attempt_id
    for temporal smoothing, returning detected objects and violations.
    """
    contents = await file.read()

    try:
        return analyze_frame_bytes(contents, session_id=attempt_id)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Register all API routers (Face Verification, YAMNet Audio, Identity, Proctoring)
app.include_router(face_verification.router)
app.include_router(audio_router)
app.include_router(identity_router)
app.include_router(proctoring_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=config.server.host,
        port=config.server.port,
        reload=config.server.reload,
    )
