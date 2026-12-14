import {
  API_BASE_URL,
  SNAPSHOT_INTERVAL_MS,
  PAIN_WINDOW_MS,
} from "./config.js";

const videoEl = document.getElementById("bedside-video");
const pauseBtn = document.getElementById("pause-camera-btn");
const pauseLabel = document.getElementById("pause-camera-label");
const calibrateBtn = document.getElementById("calibrate-btn");
const calibrateLabel = document.getElementById("calibrate-label");
const calibrationBadge = document.getElementById("calibration-badge");
const privacyBtn = document.getElementById("privacy-mode-btn");
const privacyLabel = document.getElementById("privacy-mode-label");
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
let isPrivacyMode = false;
let latestLandmarks = null;
let latestRms = 0;

let baseline = {
  active: false,
  brow: 0,
  eye: 0,
  mouth: 0,
  rms: 0.04,
};

let calibrationState = {
  running: false,
  endTime: 0,
  samples: [],
};

let windowMetrics = {
  peakFacial: 0,
  peakBrow: 0,
  peakEye: 0,
  peakMouth: 0,
  peakRestlessness: 0,
  peakVocalDb: -60,
  moanBursts: 0,
  lastBurstTime: 0,
  prevNose: null,
};

function resetWindowMetrics() {
  windowMetrics.peakFacial = 0;
  windowMetrics.peakBrow = 0;
  windowMetrics.peakEye = 0;
  windowMetrics.peakMouth = 0;
  windowMetrics.peakRestlessness = 0;
  windowMetrics.peakVocalDb = -60;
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
  latestRms = rms;
  const db = 20 * Math.log10(Math.max(rms, 1e-4));
  if (db > windowMetrics.peakVocalDb) windowMetrics.peakVocalDb = db;

  const now = performance.now();
  if (rms > baseline.rms && now - windowMetrics.lastBurstTime > 450) {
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

        const rawBrow = Math.min(1, Math.max(map.browDownLeft || 0, map.browDownRight || 0) * 1.8);
        const rawEye = Math.min(1, Math.max(map.eyeSquintLeft || 0, map.eyeSquintRight || 0) * 1.8);
        const rawMouth = Math.min(
          1,
          Math.max(
            map.mouthStretchLeft || 0,
            map.mouthStretchRight || 0,
            map.mouthUpperUpLeft || 0,
            map.mouthUpperUpRight || 0
          ) * 1.8
        );

        if (calibrationState.running) {
          const remaining = Math.max(0, Math.ceil((calibrationState.endTime - performance.now()) / 1000));
          calibrationState.samples.push({ brow: rawBrow, eye: rawEye, mouth: rawMouth, rms: latestRms });
          if (calibrateLabel) calibrateLabel.textContent = `Calibrating (${remaining}s)...`;
          if (calibrationBadge) calibrationBadge.textContent = `CALIBRATING ${remaining}s`;
          if (performance.now() >= calibrationState.endTime) {
            finishCalibration();
          }
        }

        const brow = baseline.active ? Math.max(0, rawBrow - baseline.brow) : rawBrow;
        const eye = baseline.active ? Math.max(0, rawEye - baseline.eye) : rawEye;
        const mouth = baseline.active ? Math.max(0, rawMouth - baseline.mouth) : rawMouth;

        if (brow > windowMetrics.peakBrow) windowMetrics.peakBrow = brow;
        if (eye > windowMetrics.peakEye) windowMetrics.peakEye = eye;
        if (mouth > windowMetrics.peakMouth) windowMetrics.peakMouth = mouth;
        const facialScore = Math.max(brow, eye, mouth);
        if (facialScore > windowMetrics.peakFacial) {
          windowMetrics.peakFacial = facialScore;
        }
      }

      if (results.faceLandmarks && results.faceLandmarks.length > 0) {
        latestLandmarks = results.faceLandmarks[0];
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

function finishCalibration() {
  calibrationState.running = false;
  const n = calibrationState.samples.length || 1;
  const sums = calibrationState.samples.reduce(
    (acc, s) => ({
      brow: acc.brow + s.brow,
      eye: acc.eye + s.eye,
      mouth: acc.mouth + s.mouth,
      rms: acc.rms + s.rms,
    }),
    { brow: 0, eye: 0, mouth: 0, rms: 0 }
  );
  baseline = {
    active: true,
    brow: (sums.brow / n) * 0.9,
    eye: (sums.eye / n) * 0.9,
    mouth: (sums.mouth / n) * 0.9,
    rms: Math.max(0.04, (sums.rms / n) * 1.6),
  };
  if (calibrateLabel) calibrateLabel.textContent = "Recalibrate Baseline (10s)";
  if (calibrationBadge) {
    calibrationBadge.textContent = "PERSONAL BASELINE ACTIVE";
    calibrationBadge.className =
      "absolute top-5 right-5 z-10 inline-flex items-center gap-2 px-3 py-1.5 rounded-sm bg-ochre-amber/90 backdrop-blur-sm text-alabaster-cream font-mono text-mono-sm tabular-nums";
  }
}

function captureSnapshotBase64() {
  if (!videoEl || videoEl.readyState < 2 || videoEl.videoWidth === 0) {
    return null;
  }
  if (!isPrivacyMode) {
    snapCtx.drawImage(videoEl, 0, 0, snapCanvas.width, snapCanvas.height);
  } else {
    snapCtx.fillStyle = "#182226";
    snapCtx.fillRect(0, 0, snapCanvas.width, snapCanvas.height);
    if (typeof snapCtx.filter !== "undefined") {
      snapCtx.save();
      snapCtx.filter = "blur(18px) brightness(0.4)";
      snapCtx.drawImage(videoEl, 0, 0, snapCanvas.width, snapCanvas.height);
      snapCtx.restore();
    }
    if (latestLandmarks) {
      snapCtx.fillStyle = "#C88A3B";
      for (let i = 0; i < latestLandmarks.length; i += 2) {
        const lm = latestLandmarks[i];
        snapCtx.beginPath();
        snapCtx.arc(lm.x * snapCanvas.width, lm.y * snapCanvas.height, 1.5, 0, Math.PI * 2);
        snapCtx.fill();
      }
    }
    snapCtx.fillStyle = "rgba(44, 70, 80, 0.9)";
    snapCtx.fillRect(12, snapCanvas.height - 34, 232, 22);
    snapCtx.fillStyle = "#FAF7F2";
    snapCtx.font = "11px monospace";
    snapCtx.fillText("PRIVACY MODE · LANDMARKS ONLY", 20, snapCanvas.height - 19);
  }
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

function buildFeatureWindow() {
  return {
    breathing_rate_bpm: 16.0,
    labored_breathing_score: 0.0,
    vocal_rms_db: Number(windowMetrics.peakVocalDb.toFixed(2)),
    moan_cry_bursts: windowMetrics.moanBursts,
    brow_furrow: Number(windowMetrics.peakBrow.toFixed(3)),
    eye_squeeze: Number(windowMetrics.peakEye.toFixed(3)),
    mouth_grimace: Number(windowMetrics.peakMouth.toFixed(3)),
    head_restlessness: Number(windowMetrics.peakRestlessness.toFixed(3)),
    body_tension: Number(Math.min(1, windowMetrics.peakRestlessness * 0.85).toFixed(3)),
    soothing_response: "none",
    snapshot_b64: captureSnapshotBase64(),
  };
}

async function sendPainWindow() {
  if (isPaused) return;
  const payload = buildFeatureWindow();
  resetWindowMetrics();

  try {
    const res = await fetch(`${API_BASE_URL}/api/score-features`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    const score = data?.total_score ?? data?.event?.total_score ?? 0;
    if (payload.snapshot_b64) {
      liveChannel.postMessage({
        type: "event_snapshot",
        snapshot_b64: payload.snapshot_b64,
        score,
        timestamp: new Date().toISOString(),
      });
    }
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

if (calibrateBtn) {
  calibrateBtn.addEventListener("click", () => {
    if (calibrationState.running) return;
    calibrationState = {
      running: true,
      endTime: performance.now() + 10000,
      samples: [],
    };
    if (calibrateLabel) calibrateLabel.textContent = "Calibrating (10s)...";
    if (calibrationBadge) calibrationBadge.textContent = "CALIBRATING 10s";
  });
}

if (privacyBtn) {
  privacyBtn.addEventListener("click", () => {
    isPrivacyMode = !isPrivacyMode;
    if (videoEl) {
      videoEl.classList.toggle("blur-xl", isPrivacyMode);
      videoEl.classList.toggle("brightness-50", isPrivacyMode);
    }
    if (privacyLabel) {
      privacyLabel.textContent = isPrivacyMode ? "Privacy Mode: On" : "Privacy Mode: Off";
    }
    privacyBtn.classList.toggle("bg-ochre-amber", isPrivacyMode);
    privacyBtn.classList.toggle("text-alabaster-cream", isPrivacyMode);
    privacyBtn.classList.toggle("bg-pure-ivory", !isPrivacyMode);
    privacyBtn.classList.toggle("text-slate-petrol", !isPrivacyMode);
  });
}

startCameraNode();