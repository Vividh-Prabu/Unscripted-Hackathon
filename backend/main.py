from datetime import datetime, timezone
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from services.elevenlabs_alert import ALERTS_DIR, synthesize_caregiver_alert
from services.gemini_summary import generate_shift_log, summarize_pain_event

app = FastAPI(title="Unscripted '26 Track 03 — Caregiver Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SHIFT_EVENTS: list[dict] = []


class PainadReading(BaseModel):
    breathing: int = Field(ge=0, le=2)
    negative_vocalization: int = Field(ge=0, le=2)
    facial_expression: int = Field(ge=0, le=2)
    body_language: int = Field(ge=0, le=2)
    consolability: int = Field(ge=0, le=2)
    total_score: int = Field(ge=0, le=10)
    severity: Literal["none", "mild", "moderate", "severe"]
    evidence: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

@app.get("/api/latest")
def get_latest_event() -> dict:
    return {"event": SHIFT_EVENTS[-1] if SHIFT_EVENTS else None}


@app.post("/api/pain-event")
def record_pain_event(reading: PainadReading, force_summary: bool = False) -> dict:
    payload = reading.model_dump()
    payload["timestamp"] = datetime.now(timezone.utc).isoformat()

    caregiver_summary = None
    alert_audio_url = None
    alert_audio_error = None

    if reading.total_score >= 4 or force_summary:
        try:
            caregiver_summary = summarize_pain_event(payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Gemini summary failed: {exc}") from exc

        try:
            audio_file = synthesize_caregiver_alert(caregiver_summary)
            if audio_file:
                alert_audio_url = f"/api/alerts/{audio_file}"
        except Exception as exc:
            alert_audio_error = str(exc)

    payload["caregiver_summary"] = caregiver_summary
    payload["alert_audio_url"] = alert_audio_url
    payload["alert_audio_error"] = alert_audio_error
    SHIFT_EVENTS.append(payload)
    return payload


@app.get("/api/alerts/{filename}")
def get_alert_audio(filename: str) -> FileResponse:
    safe_name = filename.split("/")[-1]
    file_path = ALERTS_DIR / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Alert audio not found")
    return FileResponse(file_path, media_type="audio/mpeg", filename=safe_name)


@app.get("/api/shift-log")
def get_shift_log() -> dict:
    try:
        handoff_summary = generate_shift_log(SHIFT_EVENTS)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gemini shift log failed: {exc}") from exc

    return {
        "event_count": len(SHIFT_EVENTS),
        "handoff_summary": handoff_summary,
        "events": SHIFT_EVENTS,
    }
