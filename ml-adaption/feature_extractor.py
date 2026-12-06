import argparse
import json
import math
import time
import urllib.request
from collections import deque
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import requests
import sounddevice as sd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BACKEND_URL = "http://127.0.0.1:8000/api/pain-event"
SAMPLE_RATE = 16000
WINDOW_SECONDS = 5.0
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = Path(__file__).parent / "face_landmarker.task"


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def ensure_model() -> str:
    if not MODEL_PATH.exists():
        print("Downloading MediaPipe face_landmarker.task...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


def extract_cues(result) -> dict[str, float]:
    bs = {c.category_name: c.score for c in result.face_blendshapes[0]}
    brow_furrow = _clamp01((bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)) / 2.0 * 1.8)
    eye_squeeze = _clamp01((bs.get("eyeSquintLeft", 0.0) + bs.get("eyeSquintRight", 0.0)) / 2.0 * 1.8)
    mouth_grimace = _clamp01(
        max(
            (bs.get("mouthStretchLeft", 0.0) + bs.get("mouthStretchRight", 0.0)) / 2.0,
            (bs.get("mouthUpperUpLeft", 0.0) + bs.get("mouthUpperUpRight", 0.0)) / 2.0,
        ) * 1.8
    )
    nose = result.face_landmarks[0][1]
    return {
        "brow_furrow": brow_furrow,
        "eye_squeeze": eye_squeeze,
        "mouth_grimace": mouth_grimace,
        "nose_x": nose.x,
        "nose_y": nose.y,
    }


def score_painad_local(features: dict) -> dict:
    facial_peak = max(features["brow_furrow"], features["eye_squeeze"], features["mouth_grimace"])
    facial = 2 if facial_peak >= 0.65 else (1 if facial_peak >= 0.35 else 0)
    vocal = 2 if features["moan_cry_bursts"] >= 2 else (1 if features["moan_cry_bursts"] == 1 or features["vocal_rms_db"] > -28 else 0)
    breathing = 2 if features["labored_breathing_score"] >= 0.65 else (1 if features["labored_breathing_score"] >= 0.35 else 0)
    body = 2 if features["body_tension"] >= 0.65 or features["head_restlessness"] >= 0.65 else (1 if features["head_restlessness"] >= 0.3 else 0)
    consolability = 0

    total = breathing + vocal + facial + body + consolability
    severity = "none" if total == 0 else ("mild" if total <= 3 else ("moderate" if total <= 6 else "severe"))

    triggers = []
    if facial > 0:
        triggers.append(f"facial cues (brow={features['brow_furrow']:.2f}, grimace={features['mouth_grimace']:.2f})")
    if vocal > 0:
        triggers.append(f"{features['moan_cry_bursts']} vocalization burst(s)")
    if body > 0:
        triggers.append(f"restlessness ({features['head_restlessness']:.2f})")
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live webcam and mic PAINAD feature extractor")
    parser.add_argument("--post-backend", action="store_true", help="POST 5s PAINAD readings to FastAPI backend")
    parser.add_argument("--show-video", action="store_true", help="Display webcam preview window")
    args = parser.parse_args()

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    audio_buffer: deque[np.ndarray] = deque(maxlen=int(SAMPLE_RATE * WINDOW_SECONDS / 1024) + 2)

    def audio_callback(indata, frames, time_info, status):
        audio_buffer.append(indata[:, 0].copy())

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Grant Camera permission in macOS System Settings.")

    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=1024, callback=audio_callback)
    stream.start()

    brow_hist, eye_hist, mouth_hist, nose_hist = [], [], [], []
    window_start = time.time()
    last_ts_ms = 0
    print("Streaming webcam + mic cues in 5-second windows (Ctrl+C to quit)...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000))
            last_ts_ms = ts_ms
            res = landmarker.detect_for_video(mp_image, ts_ms)

            if res.face_landmarks and res.face_blendshapes:
                cues = extract_cues(res)
                brow_hist.append(cues["brow_furrow"])
                eye_hist.append(cues["eye_squeeze"])
                mouth_hist.append(cues["mouth_grimace"])
                nose_hist.append((cues["nose_x"], cues["nose_y"]))

            if args.show_video:
                cv2.imshow("Unscripted 26 - PAINAD Monitor (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if time.time() - window_start >= WINDOW_SECONDS:
                audio_data = np.concatenate(list(audio_buffer)) if audio_buffer else np.zeros(1024)
                rms = float(np.sqrt(np.mean(np.square(audio_data))) + 1e-9)
                vocal_rms_db = round(20.0 * math.log10(rms), 2)

                chunk_size = int(SAMPLE_RATE * 0.25)
                bursts = sum(
                    1
                    for i in range(0, len(audio_data) - chunk_size + 1, chunk_size)
                    if float(np.sqrt(np.mean(np.square(audio_data[i:i + chunk_size])))) > 0.04
                )

                if len(nose_hist) >= 2:
                    diffs = [
                        math.hypot(nose_hist[i][0] - nose_hist[i - 1][0], nose_hist[i][1] - nose_hist[i - 1][1])
                        for i in range(1, len(nose_hist))
                    ]
                    restlessness = _clamp01(float(np.mean(diffs)) * 40.0)
                else:
                    restlessness = 0.0

                brow_avg = float(np.mean(brow_hist)) if brow_hist else 0.0
                features = {
                    "breathing_rate_bpm": 18.0,
                    "labored_breathing_score": _clamp01((vocal_rms_db + 45.0) / 25.0) if bursts == 0 else 0.3,
                    "vocal_rms_db": vocal_rms_db,
                    "moan_cry_bursts": bursts,
                    "brow_furrow": round(brow_avg, 3),
                    "eye_squeeze": round(float(np.mean(eye_hist)) if eye_hist else 0.0, 3),
                    "mouth_grimace": round(float(np.mean(mouth_hist)) if mouth_hist else 0.0, 3),
                    "head_restlessness": round(restlessness, 3),
                    "body_tension": round(_clamp01(brow_avg * 0.5 + restlessness * 0.5), 3),
                    "soothing_response": "none",
                }

                painad = score_painad_local(features)
                print("\nFeatures:", json.dumps(features))
                print("PAINAD:  ", json.dumps(painad))

                if args.post_backend:
                    try:
                        r = requests.post(BACKEND_URL, json=painad, timeout=15)
                        print("Backend: ", r.status_code, r.json().get("caregiver_summary"))
                    except Exception as exc:
                        print("Backend error:", exc)

                brow_hist.clear()
                eye_hist.clear()
                mouth_hist.clear()
                nose_hist.clear()
                window_start = time.time()
    finally:
        landmarker.close()
        stream.stop()
        stream.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
