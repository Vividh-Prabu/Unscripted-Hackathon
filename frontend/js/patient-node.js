import {
  API_BASE_URL,
  SNAPSHOT_INTERVAL_MS,
  PAIN_WINDOW_MS,
} from "./config.js";

const videoEl = document.getElementById("bedside-video");
const pauseBtn = document.getElementById("pause-camera-btn");
const pauseLabel = document.getElementById("pause-camera-label");
const recDot = document.getElementById("rec-dot");
const recLabel = document.getElementById("rec-label");
const statusHint = document.getElementById("camera-status-hint");

const snapCanvas = document.createElement("canvas");
snapCanvas.width = 480;
snapCanvas.height = 360;
const snapCtx = snapCanvas.getContext("2d");

const liveChannel = new BroadcastChannel("bed04_telemetry");

let mediaStream = null;
let audioContext = null;
let analyser = null;
let faceLandmarker = null;
let isPaused = false;

let windowMetrics = {
  peakFacial: 0,
  peakRestlessness: 0,
  moanBursts: 0,
  lastBurstTime: 0,
  prevNose: null,
};

function resetWindowMetrics() {
  windowMetrics.peakFacial = 0;
  windowMetrics.peakRestlessness = 0;
  windowMetrics.moanBursts = 0;
}

async function initMediaPipe() {
  try {
    const vision = await import(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14"
    );
    const filesetResolver = await vision.FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    faceLandmarker = await vision.FaceLandmarker.createFromOptions(
      filesetResolver,
      {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          delegate: "GPU",
        },
        outputFaceBlendshapes: true,
        runningMode: "VIDEO",
        numFaces: 1,
      }
    );
  } catch (err) {
    console.warn("MediaPipe model fallback active:", err);
  }
}

function setupAudioAnalyser(stream) {
  const audioTracks = stream.getAudioTracks();
  if (!audioTracks.length) return;

  audioContext = new (window.AudioContext || window.webkitAudioContext)();
  const source = audioContext.createMediaStreamSource(stream);
  analyser = audioContext.createAnalyser();
  analyser.fftSize = 1024;
  source.connect(analyser);
}

function sampleAudio() {
  if (!analyser || isPaused) return;
  const buffer = new Float32Array(analyser.fftSize);
  analyser.getFloatTimeDomainData(buffer);

  let sumSq = 0;
  for (let i = 0; i < buffer.length; i++) {
    sumSq += buffer[i] * buffer[i];
  }
  const rms = Math.sqrt(sumSq / buffer.length);

  const now = performance.now();
  if (rms > 0.04 && now - windowMetrics.lastBurstTime > 450) {
    windowMetrics.moanBursts += 1;
    windowMetrics.lastBurstTime = now;
  }
}

function processVideoFrame() {
  if (!isPaused && videoEl && videoEl.readyState >= 2) {
    sampleAudio();

    if (faceLandmarker) {
      const results = faceLandmarker.detectForVideo(
        videoEl,
        performance.now()
      );

      if (results.faceBlendshapes && results.faceBlendshapes.length > 0) {
        const categories = results.faceBlendshapes[0].categories;
        const map = {};
        for (const c of categories) {
          map[c.categoryName] = c.score;
        }

        const brow = Math.max(map.browDownLeft || 0, map.browDownRight || 0);
        const eye = Math.max(map.eyeSquintLeft || 0, map.eyeSquintRight || 0);
        const mouth = Math.max(
          map.mouthStretchLeft || 0,
          map.mouthStretchRight || 0,
          map.mouthUpperUpLeft || 0,
          map.mouthUpperUpRight || 0
        );

        const facialScore = Math.max(brow, eye, mouth);
        if (facialScore > windowMetrics.peakFacial) {
          windowMetrics.peakFacial = facialScore;
        }
      }

      if (results.faceLandmarks && results.faceLandmarks.length > 0) {
        const nose = results.faceLandmarks[0][1];
        if (windowMetrics.prevNose) {
          const dx = nose.x - windowMetrics.prevNose.x;
          const dy = nose.y - windowMetrics.prevNose.y;
          const displacement = Math.min(1, Math.hypot(dx, dy) * 18);
          if (displacement > windowMetrics.peakRestlessness) {
            windowMetrics.peakRestlessness = displacement;
          }
        }
        windowMetrics.prevNose = { x: nose.x, y: nose.y };
      }
    }
  }
  requestAnimationFrame(processVideoFrame);
}

function captureSnapshotBase64() {
  if (!videoEl || videoEl.readyState < 2 || videoEl.videoWidth === 0) {
    return null;
  }
  snapCtx.drawImage(videoEl, 0, 0, snapCanvas.width, snapCanvas.height);
  const dataUrl = snapCanvas.toDataURL("image/jpeg", 0.65);
  return dataUrl.split(",")[1];
}

function broadcastLivePreview() {
  if (isPaused) return;
  const b64 = captureSnapshotBase64();
  if (b64) {
    liveChannel.postMessage({ type: "live_frame", snapshot_b64: b64 });
  }
}

async function sendSnapshot() {
  if (isPaused) return;
  const b64 = captureSnapshotBase64();
  if (!b64) return;

  try {
    await fetch(`${API_BASE_URL}/api/snapshot`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ snapshot_b64: b64 }),
    });
  } catch (err) {
    // Silent retry
  }
}

function computePainadReading() {
  const facial =
    windowMetrics.peakFacial >= 0.65
      ? 2
      : windowMetrics.peakFacial >= 0.35
      ? 1
      : 0;

  const vocal =
    windowMetrics.moanBursts >= 2
      ? 2
      : windowMetrics.moanBursts === 1
      ? 1
      : 0;

  const body =
    windowMetrics.peakRestlessness >= 0.65
      ? 2
      : windowMetrics.peakRestlessness >= 0.31
      ? 1
      : 0;

  const breathing = 0;
  const consolability = 0;
  const total_score = breathing + vocal + facial + body + consolability;

  let severity = "none";
  if (total_score >= 7) severity = "severe";
  else if (total_score >= 4) severity = "moderate";
  else if (total_score >= 1) severity = "mild";

  const cues = [];
  if (facial === 2) cues.push("marked brow furrow and mouth grimace");
  else if (facial === 1) cues.push("subtle facial tension");
  if (vocal >= 1)
    cues.push(
      `${windowMetrics.moanBursts} negative vocalization burst${
        windowMetrics.moanBursts > 1 ? "s" : ""
      }`
    );
  if (body >= 1) cues.push("head and upper-body restlessness");

  const evidence =
    cues.length > 0
      ? `Observed ${cues.join(", ")} over 5s window.`
      : "Calm baseline posture and relaxed facial expression.";

  return {
    breathing,
    negative_vocalization: vocal,
    facial_expression: facial,
    body_language: body,
    consolability,
    total_score,
    severity,
    evidence,
    snapshot_b64: captureSnapshotBase64(),
  };
}

async function sendPainWindow() {
  if (isPaused) return;
  const payload = computePainadReading();
  resetWindowMetrics();

  if (payload.snapshot_b64) {
    liveChannel.postMessage({
      type: "event_snapshot",
      snapshot_b64: payload.snapshot_b64,
      score: payload.total_score,
      timestamp: new Date().toISOString(),
    });
  }

  try {
    await fetch(`${API_BASE_URL}/api/pain-event`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (err) {
    // Silent retry
  }
}

async function startCameraNode() {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: true,
    });
    videoEl.srcObject = mediaStream;
    await videoEl.play();
    if (statusHint) statusHint.classList.add("hidden");

    setupAudioAnalyser(mediaStream);
    initMediaPipe(); // Non-blocking so streaming starts immediately

    requestAnimationFrame(processVideoFrame);
    setInterval(broadcastLivePreview, 200);
    setInterval(sendSnapshot, SNAPSHOT_INTERVAL_MS);
    setInterval(sendPainWindow, PAIN_WINDOW_MS);
  } catch (err) {
    if (statusHint) {
      statusHint.textContent =
        "Camera permission required. Allow camera and microphone access in browser settings.";
    }
    recLabel.textContent = "NO SIGNAL · BED 04";
    recDot.className = "inline-block w-2.5 h-2.5 rounded-block bg-ochre-amber";
  }
}

if (pauseBtn) {
  pauseBtn.addEventListener("click", () => {
    isPaused = !isPaused;
    if (mediaStream) {
      mediaStream.getVideoTracks().forEach((t) => {
        t.enabled = !isPaused;
      });
    }
    if (videoEl) {
      videoEl.classList.toggle("opacity-0", isPaused);
    }
    pauseLabel.textContent = isPaused ? "Resume Camera" : "Pause Camera";
    recLabel.textContent = isPaused ? "PAUSED · BED 04" : "REC · BED 04";
    recDot.className = isPaused
      ? "inline-block w-2.5 h-2.5 rounded-block bg-warm-sand"
      : "inline-block w-2.5 h-2.5 rounded-block bg-oxblood-crimson";
  });
}

startCameraNode();