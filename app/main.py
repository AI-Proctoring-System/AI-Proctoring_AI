# app/main.py
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.services.vision_service import InvalidImageError, analyze_frame_bytes

app = FastAPI(
    title="AI Proctoring System - AI Service",
    description="Backend service providing AI capabilities (Face Verification, Object Detection, etc.) for the Online Proctoring System.",
    version="1.0.0",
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
    return {"message": "AI Proctoring Service is running"}


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AI Proctoring AI Service",
    }


@app.post("/api/vision/analyze")
async def analyze_vision_frame(
    file: UploadFile = File(...),
    attempt_id: str | None = Form(None),
):
    """
    Receives an exam webcam snapshot (multipart/form-data) and optional attempt_id
    for temporal smoothing, returning detected objects and LogAiEventDto violations.
    """
    contents = await file.read()
    try:
        return analyze_frame_bytes(contents, session_id=attempt_id)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
