import json
import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

load_dotenv()

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent.parent / "ml-adaption" / "best-checkpoint"
_LOCAL_PIPE = None


def _score_heuristic(features: dict[str, Any]) -> dict[str, Any]:
    """Zero-latency deterministic PAINAD fallback matching the trained Adaption schema."""
    brow = float(features.get("brow_furrow", 0.0))
    eye = float(features.get("eye_squeeze", 0.0))
    mouth = float(features.get("mouth_grimace", 0.0))
    bursts = int(features.get("moan_cry_bursts", 0))
    rms_db = float(features.get("vocal_rms_db", -60.0))
    labored = float(features.get("labored_breathing_score", 0.0))
    rest = float(features.get("head_restlessness", 0.0))
    tension = float(features.get("body_tension", 0.0))
    soothing = features.get("soothing_response", "none")

    facial_peak = max(brow, eye, mouth)
    facial = 2 if facial_peak >= 0.65 else (1 if facial_peak >= 0.35 else 0)
    vocal = 2 if bursts >= 2 else (1 if bursts == 1 or rms_db > -28 else 0)
    breathing = 2 if labored >= 0.65 else (1 if labored >= 0.35 else 0)
    body = 2 if tension >= 0.65 or rest >= 0.65 else (1 if rest >= 0.3 else 0)
    consolability = 0 if soothing == "full" else (1 if soothing == "partial" else 0)

    total = breathing + vocal + facial + body + consolability
    severity = "none" if total == 0 else ("mild" if total <= 3 else ("moderate" if total <= 6 else "severe"))

    triggers = []
    if facial > 0:
        triggers.append(f"facial cues (brow={brow:.2f}, grimace={mouth:.2f})")
    if vocal > 0:
        triggers.append(f"{bursts} vocalization burst(s)")
    if body > 0:
        triggers.append(f"restlessness ({rest:.2f})")
    evidence = "Detected " + ", ".join(triggers) + "." if triggers else "Calm resting baseline."

    return {
        "breathing": breathing,
        "negative_vocalization": vocal,
        "facial_expression": facial,
        "body_language": body,
        "consolability": consolability,
        "total_score": total,
        "severity": severity,
        "evidence": evidence,
        "scorer_source": "heuristic_fallback",
    }


def _score_via_adaption_api(features: dict[str, Any], model_id: str) -> dict[str, Any]:
    from adaption import Adaption

    client = Adaption()
    resp = client.responses.create(
        model=model_id,
        instructions=(
            "Return ONLY a strict JSON object with keys: breathing (0-2 int), "
            "negative_vocalization (0-2 int), facial_expression (0-2 int), "
            "body_language (0-2 int), consolability (0-2 int, 0 when soothing_response is 'none'), "
            "total_score (0-10 int), severity ('none'|'mild'|'moderate'|'severe'), "
            "and evidence (a single concise string, NOT a list)."
        ),
        input=json.dumps(features),
    )
    raw = resp.output_text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    parsed = json.loads(raw)
    if isinstance(parsed.get("evidence"), list):
        parsed["evidence"] = " ".join(str(x) for x in parsed["evidence"])
    parsed["evidence"] = str(parsed.get("evidence", "Adaption PAINAD telemetry scored."))
    for k in ("breathing", "negative_vocalization", "facial_expression", "body_language", "consolability"):
        parsed[k] = max(0, min(2, int(parsed.get(k, 0))))
    parsed["total_score"] = max(
        0,
        min(
            10,
            parsed["breathing"]
            + parsed["negative_vocalization"]
            + parsed["facial_expression"]
            + parsed["body_language"]
            + parsed["consolability"],
        ),
    )
    total = parsed["total_score"]
    parsed["severity"] = "none" if total == 0 else ("mild" if total <= 3 else ("moderate" if total <= 6 else "severe"))
    parsed["scorer_source"] = f"adaption_api:{model_id}"
    return parsed


def _score_via_local_lora(features: dict[str, Any]) -> dict[str, Any]:
    global _LOCAL_PIPE
    if _LOCAL_PIPE is None:
        import torch
        from peft import AutoPeftModelForCausalLM
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(CHECKPOINT_DIR))
        model = AutoPeftModelForCausalLM.from_pretrained(
            str(CHECKPOINT_DIR),
            torch_dtype=torch.float16 if torch.backends.mps.is_available() else torch.float32,
            device_map="auto",
        )
        _LOCAL_PIPE = (tokenizer, model)

    tokenizer, model = _LOCAL_PIPE
    prompt = json.dumps(features)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    decoded = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    parsed = json.loads(decoded.strip())
    parsed["scorer_source"] = "adaption_local_lora"
    return parsed


def _is_calm_idle(features: dict[str, Any]) -> bool:
    return (
        float(features.get("brow_furrow", 0.0)) < 0.25
        and float(features.get("eye_squeeze", 0.0)) < 0.25
        and float(features.get("mouth_grimace", 0.0)) < 0.25
        and float(features.get("head_restlessness", 0.0)) < 0.25
        and float(features.get("labored_breathing_score", 0.0)) < 0.25
        and int(features.get("moan_cry_bursts", 0)) == 0
    )


def score_features(features: dict[str, Any]) -> dict[str, Any]:
    if _is_calm_idle(features):
        result = _score_heuristic(features)
        result["scorer_source"] = "calm_idle_gate"
        return result

    model_id = os.environ.get("ADAPTION_MODEL_ID")
    if model_id and os.environ.get("ADAPTION_API_KEY"):
        try:
            return _score_via_adaption_api(features, model_id)
        except Exception:
            pass

    if os.environ.get("ADAPTION_USE_LOCAL", "").lower() == "true" and CHECKPOINT_DIR.exists():
        try:
            return _score_via_local_lora(features)
        except Exception:
            pass

    return _score_heuristic(features)
