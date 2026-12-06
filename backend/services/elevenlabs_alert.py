import os
import uuid
from pathlib import Path
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs

load_dotenv()

ALERTS_DIR = Path(__file__).resolve().parent.parent / "alerts"
ALERTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"  # George
DEFAULT_MODEL_ID = "eleven_flash_v2_5"     # Low-latency TTS


def synthesize_caregiver_alert(text: str) -> str | None:
    """Convert a caregiver summary to an MP3 alert file. Returns filename, or None if key unset."""
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        return None

    client = ElevenLabs(api_key=api_key)
    audio_stream = client.text_to_speech.convert(
        text=text,
        voice_id=os.environ.get("ELEVENLABS_VOICE_ID", DEFAULT_VOICE_ID),
        model_id=DEFAULT_MODEL_ID,
        output_format="mp3_44100_128",
    )

    filename = f"alert_{uuid.uuid4().hex[:10]}.mp3"
    out_path = ALERTS_DIR / filename
    with open(out_path, "wb") as f:
        for chunk in audio_stream:
            if chunk:
                f.write(chunk)
    return filename
