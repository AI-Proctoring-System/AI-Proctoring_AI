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
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import face_verification
from app.services.face_service import get_model_status, warmup_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_service")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting AI Proctoring Service — warming up pretrained ML models...")
    status = warmup_models()
    logger.info("Pretrained ML models status: %s", status)
    yield
    logger.info("Shutting down AI Proctoring Service.")


app = FastAPI(
    title="AI Proctoring System - AI Service",
    description="Backend service providing pretrained AI capabilities (ID Card Face Extraction, ArcFace + FaceNet512 Identity Verification, Anti-Spoofing, and Live Monitoring) for the Online Proctoring System.",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this in production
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
        "status": "ok" if model_info["ready"] else "warming_up",
        "models": model_info["models"],
    }


app.include_router(face_verification.router)
