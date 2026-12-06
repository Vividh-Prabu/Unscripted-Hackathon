import os
import time
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

load_dotenv()

PAINAD_DATASET_PROMPT = (
    "A clinical instruction dataset for real-time pain and discomfort detection in non-verbal patients "
    "using software-only laptop webcam and microphone features. "
    "Each prompt is a JSON object representing a 5-second sliding window of extracted multimodal cues: "
    "breathing_rate_bpm (float), labored_breathing_score (0.0-1.0), vocal_rms_db (float), "
    "moan_cry_bursts (int), brow_furrow (0.0-1.0), eye_squeeze (0.0-1.0), mouth_grimace (0.0-1.0), "
    "head_restlessness (0.0-1.0), body_tension (0.0-1.0), and soothing_response (none/partial/full). "
    "Each completion must be a strict JSON object with the 5 PAINAD domains (each scored 0, 1, or 2): "
    "breathing, negative_vocalization, facial_expression, body_language, consolability; "
    "plus total_score (integer 0-10 equal to the sum of the 5 domains), "
    "severity (none for 0, mild for 1-3, moderate for 4-6, severe for 7-10), "
    "and evidence (concise 1-sentence explanation of the dominant visual/audio triggers). "
    "Include balanced examples across resting (0), mild (1-3), moderate (4-6), severe (7-10), "
    "and non-pain edge cases like yawning, normal speech, or ambient room noise."
)


def main() -> None:
    if not os.environ.get("ADAPTION_API_KEY"):
        raise RuntimeError("ADAPTION_API_KEY is not set. Export it in your shell or add it to .env.")

    client = Adaption()

    print("Estimating credits for 1,000 PAINAD training rows...")
    estimate = client.datasets.invent(
        dataset_prompt=PAINAD_DATASET_PROMPT,
        rows=1000,
        name="Unscripted26 PAINAD Multimodal Scorer",
        estimate=True,
    )
    print(f"Estimated credits: {estimate.estimated_credits} (Available: {estimate.available_credits})")

    confirm = input("Proceed with dataset generation? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Cancelled.")
        return

    dataset = client.datasets.invent(
        dataset_prompt=PAINAD_DATASET_PROMPT,
        rows=1000,
        name="Unscripted26 PAINAD Multimodal Scorer",
    )
    dataset_id = dataset.id
    print(f"Dataset generation started: {dataset_id}")

    while True:
        current = client.datasets.get(dataset_id)
        print(f"Status: {current.status} | Rows: {current.row_count}")
        if current.status == "succeeded":
            break
        if current.status == "failed":
            raise RuntimeError(f"Dataset generation failed for {dataset_id}")
        time.sleep(10)

    out_path = Path(__file__).parent / "dataset_id.txt"
    out_path.write_text(dataset_id, encoding="utf-8")
    print(f"Ready! Saved dataset_id to {out_path}")


if __name__ == "__main__":
    main()
