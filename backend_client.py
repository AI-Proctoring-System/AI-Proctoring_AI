"""
=============================================================================
AI Proctoring System - Backend Integration Client
=============================================================================
Provides client communication between the Python AI monitoring service and
the NestJS Proctoring Backend API (POST /telemetry/:attemptId/ai).
Formats YAMNet audio monitoring events into LogAiEventDto payloads.
Handles network timeouts, offline mode, and error logging gracefully without
blocking the AI monitoring pipeline.
=============================================================================
"""

import logging
from typing import Dict, Any, Optional
import requests

from config import config, BackendConfig

logger = logging.getLogger("BackendClient")


class BackendClient:
    """HTTP client to send AI proctoring telemetry events to the NestJS backend."""

    def __init__(self, backend_config: Optional[BackendConfig] = None):
        self.config = backend_config or config.backend
        self.base_url = self.config.api_base_url.rstrip("/")
        self.timeout = self.config.request_timeout_seconds
        self.enabled = self.config.enabled

    def format_audio_event_for_backend(self, audio_event: Dict[str, Any]) -> Dict[str, Any]:
        """
        Adapts the YAMNet structured audio event into the NestJS LogAiEventDto schema:
        {
            "eventType": str,
            "severity": "LOW" | "MEDIUM" | "HIGH" | "CRITICAL",
            "confidence": float,
            "durationSeconds": float,
            "description": str,
            "evidenceType": "AUDIO",
            "evidenceUrl": Optional[str]
        }
        """
        event_type_cat = audio_event.get("event_type", "suspicious_audio")
        detected_class = audio_event.get("detected_class", "Unknown Sound")
        confidence = float(audio_event.get("confidence", 0.0))
        duration = float(audio_event.get("duration", 1.0))

        # Map to backend eventType and severity
        if event_type_cat == "human_voice":
            if detected_class in ["Whispering"]:
                event_type = "AUDIO_WHISPER"
                severity = "MEDIUM"
            elif detected_class in ["Conversation", "Children shouting", "Screaming"]:
                event_type = "AUDIO_MULTIPLE_VOICES"
                severity = "HIGH"
            else:
                event_type = "AUDIO_HUMAN_VOICE"
                severity = "MEDIUM"
        elif event_type_cat == "door_event":
            event_type = "AUDIO_DOOR_EVENT"
            severity = "LOW"
        else:
            event_type = "AUDIO_SUSPICIOUS"
            severity = "LOW"

        description = (
            f"Detected {detected_class} with confidence {confidence:.2f} "
            f"over {duration:.1f}s (category: {event_type_cat})"
        )

        return {
            "eventType": event_type,
            "severity": severity,
            "confidence": round(confidence, 4),
            "durationSeconds": round(duration, 2),
            "description": description,
            "evidenceType": "AUDIO",
            "evidenceUrl": None
        }

    def send_ai_event(
        self,
        attempt_id: str,
        audio_event: Dict[str, Any],
        auth_token: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Sends an audio monitoring telemetry event to POST /telemetry/:attemptId/ai.
        
        Args:
            attempt_id: The candidate exam attempt ID.
            audio_event: Structured YAMNet audio event dictionary.
            auth_token: Optional JWT Bearer token of the candidate.
            
        Returns:
            Dict[str, Any] response indicating success status and details.
        """
        if not self.enabled:
            logger.info("Backend telemetry client is disabled via configuration.")
            return {"success": False, "sent": False, "reason": "disabled"}

        if not attempt_id:
            logger.warning("Cannot send AI telemetry event: attempt_id is missing.")
            return {"success": False, "sent": False, "reason": "missing_attempt_id"}

        payload = self.format_audio_event_for_backend(audio_event)
        endpoint = f"{self.base_url}/telemetry/{attempt_id}/ai"

        headers = {
            "Content-Type": "application/json"
        }
        if auth_token:
            clean_token = auth_token.replace("Bearer ", "").strip()
            headers["Authorization"] = f"Bearer {clean_token}"

        try:
            response = requests.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=self.timeout
            )

            if response.status_code in [200, 201]:
                res_data = response.json()
                logger.info(f"Successfully posted AI audio event to backend for attempt {attempt_id}: {res_data}")
                return {
                    "success": True,
                    "sent": True,
                    "status_code": response.status_code,
                    "backend_response": res_data
                }
            else:
                logger.warning(
                    f"Backend rejected AI telemetry event: HTTP {response.status_code} - {response.text}"
                )
                return {
                    "success": False,
                    "sent": False,
                    "status_code": response.status_code,
                    "error": response.text
                }
        except requests.exceptions.RequestException as e:
            logger.warning(
                f"Could not connect to backend at {endpoint}: {e}. Event logged locally only."
            )
            return {
                "success": False,
                "sent": False,
                "error": str(e),
                "offline": True
            }


# Standalone singleton instance
backend_client = BackendClient()
