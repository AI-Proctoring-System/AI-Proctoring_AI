import os
import sys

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
os.environ.setdefault("PYTHONUTF8", "1")

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.api import face_verification
from app.services.face_service import get_model_status, warmup_models
from app.services.vision_service import InvalidImageError, analyze_frame_bytes


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger("ai_service")


def _background_warmup() -> None:
    logger.info("Background warmup: loading pretrained ML models...")
    status = warmup_models()
    logger.info("Background warmup complete. Models status: %s", status)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting AI Proctoring Service (non-blocking model warmup)...")
    threading.Thread(target=_background_warmup, daemon=True).start()
    yield
    logger.info("Shutting down AI Proctoring Service.")


app = FastAPI(
    title="AI Proctoring System - AI Service",
    description=(
        "AI capabilities including face verification, object detection, "
        "and live exam monitoring."
    ),
    version="1.0.0",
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


@app.get("/")
def read_root():
    return {
        "message": "Welcome to the AI Proctoring System AI Service API",
        "models": get_model_status(),
    }


@app.get("/health")
def health_check():
    model_info = get_model_status()
    return {
        "status": "healthy" if model_info["ready"] else "warming_up",
        "service": "AI Proctoring AI Service",
        "models": model_info["models"],
    }


@app.post("/api/vision/analyze")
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


# Register face-verification endpoints
app.include_router(face_verification.router)
