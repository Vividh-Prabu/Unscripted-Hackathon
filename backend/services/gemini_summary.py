import json
import os
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_ID = "gemini-3.5-flash-lite"


def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to backend/.env or export it.")
    return genai.Client(api_key=api_key)


def summarize_pain_event(painad_payload: dict[str, Any]) -> str:
    """Turn a PAINAD scoring payload into a concise, explainable caregiver alert."""
    client = _get_client()
    prompt = (
        "You are a clinical caregiver assistant for non-verbal patients. "
        "Given this real-time PAINAD discomfort reading (0-10 scale), write a 1-2 sentence "
        "plain-language caregiver alert explaining what triggered the score and one immediate "
        "comfort check to try. Be calm, concrete, and avoid medical jargon.\n\n"
        f"PAINAD payload:\n{json.dumps(painad_payload, indent=2)}"
    )
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )
    return (response.text or "").strip()


def generate_shift_log(events: list[dict[str, Any]]) -> str:
    """Summarize a list of PAINAD events into a concise caregiver shift handoff note."""
    if not events:
        return "No discomfort events recorded during this shift."

    client = _get_client()
    prompt = (
        "You are a clinical caregiver assistant. Summarize these PAINAD discomfort events "
        "from a shift into a crisp 3-bullet handoff log: (1) peak discomfort & time, "
        "(2) recurring visual/audio triggers, and (3) recommended follow-up.\n\n"
        f"Events:\n{json.dumps(events, indent=2)}"
    )
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )
    return (response.text or "").strip()
