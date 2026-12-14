import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from services.adaption_scorer import score_features
from services.elevenlabs_alert import ALERTS_DIR, synthesize_caregiver_alert
from services.gemini_summary import generate_shift_log, summarize_pain_event

app = FastAPI(title="Unscripted '26 Track 03 — Caregiver Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LOG_FILE = Path(__file__).parent / "shift_log.json"
SHIFT_EVENTS: list[dict] = []
INTERVENTIONS: list[dict] = []
LATEST_SNAPSHOT: dict | None = None


def _load_state() -> None:
    if LOG_FILE.exists():
        try:
            data = json.loads(LOG_FILE.read_text(encoding="utf-8"))
            SHIFT_EVENTS.extend(data.get("events", []))
            INTERVENTIONS.extend(data.get("interventions", []))
        except Exception:
            pass


def _save_state() -> None:
    LOG_FILE.write_text(
        json.dumps({"events": SHIFT_EVENTS, "interventions": INTERVENTIONS}, indent=2),
        encoding="utf-8",
    )


_load_state()


class PainadReading(BaseModel):
    breathing: int = Field(ge=0, le=2)
    negative_vocalization: int = Field(ge=0, le=2)
    facial_expression: int = Field(ge=0, le=2)
    body_language: int = Field(ge=0, le=2)
    consolability: int = Field(ge=0, le=2)
    total_score: int = Field(ge=0, le=10)
    severity: Literal["none", "mild", "moderate", "severe"]
    evidence: str
    snapshot_b64: str | None = None


class FeatureWindow(BaseModel):
    breathing_rate_bpm: float = 18.0
    labored_breathing_score: float = 0.0
    vocal_rms_db: float = -50.0
    moan_cry_bursts: int = 0
    brow_furrow: float = 0.0
    eye_squeeze: float = 0.0
    mouth_grimace: float = 0.0
    head_restlessness: float = 0.0
    body_tension: float = 0.0
    soothing_response: Literal["none", "partial", "full"] = "none"
    snapshot_b64: str | None = None


class SnapshotFrame(BaseModel):
    snapshot_b64: str


class InterventionRequest(BaseModel):
    action: str = Field(min_length=1, examples=["repositioned", "water", "reassured"])
    notes: str | None = None


def _compute_severity(score: int) -> Literal["none", "mild", "moderate", "severe"]:
    if score == 0:
        return "none"
    if score <= 3:
        return "mild"
    if score <= 6:
        return "moderate"
    return "severe"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/snapshot")
def upload_snapshot(frame: SnapshotFrame) -> dict[str, str]:
    global LATEST_SNAPSHOT
    LATEST_SNAPSHOT = {
        "snapshot_b64": frame.snapshot_b64,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return {"status": "ok"}


@app.get("/api/latest")
def get_latest_event() -> dict:
    return {
        "event": SHIFT_EVENTS[-1] if SHIFT_EVENTS else None,
        "snapshot": LATEST_SNAPSHOT,
        "last_intervention": INTERVENTIONS[-1] if INTERVENTIONS else None,
    }


@app.post("/api/acknowledge")
def acknowledge_alert(req: InterventionRequest) -> dict:
    """Log a caregiver comfort action so subsequent readings measure consolability."""
    prev_score = SHIFT_EVENTS[-1]["total_score"] if SHIFT_EVENTS else 0
    entry = {
        "action": req.action,
        "notes": req.notes,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "score_before": prev_score,
        "outcome": "monitoring",
    }
    INTERVENTIONS.append(entry)
    _save_state()
    return entry


@app.post("/api/score-features")
def score_and_record(window: FeatureWindow, force_summary: bool = False) -> dict:
    features = window.model_dump(exclude={"snapshot_b64"})
    scored = score_features(features)
    reading = PainadReading(
        breathing=scored["breathing"],
        negative_vocalization=scored["negative_vocalization"],
        facial_expression=scored["facial_expression"],
        body_language=scored["body_language"],
        consolability=scored["consolability"],
        total_score=scored["total_score"],
        severity=scored["severity"],
        evidence=scored["evidence"],
        snapshot_b64=window.snapshot_b64,
    )
    result = record_pain_event(reading, force_summary=force_summary)
    result["scorer_source"] = scored.get("scorer_source", "unknown")
    return result


@app.post("/api/pain-event")
def record_pain_event(reading: PainadReading, force_summary: bool = False) -> dict:
    global LATEST_SNAPSHOT
    now = datetime.now(timezone.utc)
    payload = reading.model_dump(exclude={"snapshot_b64"})
    payload["timestamp"] = now.isoformat()

    if reading.snapshot_b64:
        LATEST_SNAPSHOT = {
            "snapshot_b64": reading.snapshot_b64,
            "timestamp": payload["timestamp"],
        }

    # 1. Dynamic Consolability Loop
    failed_intervention = None
    if INTERVENTIONS and INTERVENTIONS[-1]["outcome"] == "monitoring":
        last_int = INTERVENTIONS[-1]
        elapsed_s = (now - datetime.fromisoformat(last_int["timestamp"])).total_seconds()
        if elapsed_s <= 90:
            base_sum = (
                payload["breathing"]
                + payload["negative_vocalization"]
                + payload["facial_expression"]
                + payload["body_language"]
            )
            if base_sum >= 4:
                payload["consolability"] = 2
                payload["total_score"] = min(10, base_sum + 2)
                payload["severity"] = _compute_severity(payload["total_score"])
                last_int["outcome"] = "ineffective"
                failed_intervention = last_int["action"]
            elif base_sum <= 2:
                last_int["outcome"] = "effective"
        else:
            last_int["outcome"] = "expired"

    # 2. Anti-Alarm-Fatigue Filter
    prev_score = SHIFT_EVENTS[-1]["total_score"] if SHIFT_EVENTS else 0
    is_sustained = payload["total_score"] >= 4 and prev_score >= 4
    is_sharp_spike = payload["total_score"] >= 7 or (payload["total_score"] - prev_score >= 3 and payload["total_score"] >= 4)
    should_alert = force_summary or is_sustained or is_sharp_spike

    caregiver_summary = None
    alert_audio_url = None
    alert_audio_error = None
    alert_suppressed_reason = None

    if payload["total_score"] >= 4 and not should_alert:
        alert_suppressed_reason = (
            "Single-window spike — monitoring for sustained discomfort before alerting caregiver."
        )

    if should_alert and (payload["total_score"] >= 4 or force_summary):
        try:
            caregiver_summary = summarize_pain_event(payload, failed_intervention=failed_intervention)
        except Exception:
            if failed_intervention:
                caregiver_summary = (
                    f"Persistent {payload['severity']} discomfort (score {payload['total_score']}/10) "
                    f"despite {failed_intervention}. Reassess patient comfort, positioning, and airway."
                )
            else:
                caregiver_summary = (
                    f"{payload['severity'].capitalize()} discomfort detected (score {payload['total_score']}/10): "
                    f"{payload['evidence']} Check patient posture, tight clothing, and bedside comfort."
                )

        try:
            audio_file = synthesize_caregiver_alert(caregiver_summary)
            if audio_file:
                alert_audio_url = f"/api/alerts/{audio_file}"
        except Exception as exc:
            alert_audio_error = str(exc)

    payload["caregiver_summary"] = caregiver_summary
    payload["alert_audio_url"] = alert_audio_url
    payload["alert_audio_error"] = alert_audio_error
    payload["alert_suppressed_reason"] = alert_suppressed_reason

    SHIFT_EVENTS.append(payload)
    _save_state()
    return payload


@app.get("/api/alerts/{filename}")
def get_alert_audio(filename: str) -> FileResponse:
    safe_name = filename.split("/")[-1]
    file_path = ALERTS_DIR / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Alert audio not found")
    return FileResponse(file_path, media_type="audio/mpeg", filename=safe_name)


_SHIFT_LOG_CACHE: dict = {"count": -1, "summary": "No shift events recorded yet."}


@app.get("/api/shift-log")
def get_shift_log() -> dict:
    if _SHIFT_LOG_CACHE["count"] != len(SHIFT_EVENTS):
        try:
            _SHIFT_LOG_CACHE["summary"] = generate_shift_log(SHIFT_EVENTS, INTERVENTIONS)
            _SHIFT_LOG_CACHE["count"] = len(SHIFT_EVENTS)
        except Exception:
            _SHIFT_LOG_CACHE["summary"] = (
                f"Recorded {len(SHIFT_EVENTS)} telemetry windows and {len(INTERVENTIONS)} caregiver interventions."
            )

    return {
        "event_count": len(SHIFT_EVENTS),
        "intervention_count": len(INTERVENTIONS),
        "handoff_summary": _SHIFT_LOG_CACHE["summary"],
        "events": SHIFT_EVENTS,
        "interventions": INTERVENTIONS,
    }
