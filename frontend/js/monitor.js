import { API_BASE_URL } from "./config.js";

const scoreTimeEl = document.getElementById("score-timestamp");
const compositeScoreEl = document.getElementById("composite-score-value");
const compositeCardEl = document.getElementById("composite-score-card");
const compositeBadgeEl = document.getElementById("composite-severity-badge");
const compositeSeverityTextEl = document.getElementById("composite-severity-text");
const compositeMeterEl = document.getElementById("composite-meter");

const liveStreamImgEl = document.getElementById("live-stream-img");
const liveFallbackEl = document.getElementById("live-fallback-svg");
const streamStatusTextEl = document.getElementById("stream-status-text");

const eventSnapshotImgEl = document.getElementById("event-snapshot-img");
const eventSnapshotFallbackEl = document.getElementById("event-snapshot-fallback");
const snapshotCaptionEl = document.getElementById("snapshot-caption");

const landmarksBtn = document.getElementById("landmarks-toggle-btn");
const landmarksLabel = document.getElementById("landmarks-toggle-label");
const landmarksOverlayEl = document.getElementById("landmarks-overlay-svg");

const directiveTextEl = document.getElementById("caregiver-directive-text");
const replayBtn = document.getElementById("replay-alert-btn");
const replayLabel = document.getElementById("replay-alert-label");
const ackBtn = document.getElementById("acknowledge-alert-btn");
const ackLabel = document.getElementById("acknowledge-alert-label");
const voiceAlertsBtn = document.getElementById("voice-alerts-btn");
const voiceAlertsLabel = document.getElementById("voice-alerts-label");

const btnReassured = document.getElementById("btn-reassured");
const btnUnconsolable = document.getElementById("btn-unconsolable");

const timelineChartSvg = document.getElementById("timeline-chart-svg");
const incidentLogBody = document.getElementById("incident-log-body");

let latestEvent = null;
let lastSpokenEventId = null;
let voiceAlertsArmed = true;
let landmarksOn = true;
let activeAudio = null;
let timelineHistory = [];

const DOMAINS = [
  { key: "breathing", prefix: "domain-breathing" },
  { key: "negative_vocalization", prefix: "domain-vocalization" },
  { key: "facial_expression", prefix: "domain-facial" },
  { key: "body_language", prefix: "domain-body" },
  { key: "consolability", prefix: "domain-consolability" },
];

// Instant Cross-Tab Bridge from patient.html
const liveChannel = new BroadcastChannel("bed04_telemetry");
liveChannel.onmessage = (e) => {
  if (e.data?.type === "live_frame" && e.data.snapshot_b64 && liveStreamImgEl) {
    liveStreamImgEl.src = `data:image/jpeg;base64,${e.data.snapshot_b64}`;
    liveStreamImgEl.classList.remove("hidden");
    if (liveFallbackEl) liveFallbackEl.classList.add("hidden");
    if (streamStatusTextEl) streamStatusTextEl.textContent = "CAM-04 | LIVE";
  }

  if (e.data?.type === "event_snapshot" && e.data.snapshot_b64 && eventSnapshotImgEl) {
    eventSnapshotImgEl.src = `data:image/jpeg;base64,${e.data.snapshot_b64}`;
    eventSnapshotImgEl.classList.remove("hidden");
    if (eventSnapshotFallbackEl) eventSnapshotFallbackEl.classList.add("hidden");
    if (snapshotCaptionEl) {
      snapshotCaptionEl.textContent = `SCORE ${e.data.score ?? 0}/10`;
    }
  }
};

function formatUtcTime(isoString) {
  if (!isoString) return "--:--:-- UTC";
  const d = new Date(isoString);
  if (Number.isNaN(d.getTime())) return isoString;
  return d.toISOString().substring(11, 19) + " UTC";
}

function updateDomainRow(prefix, score) {
  const val = Math.max(0, Math.min(2, Number(score) || 0));
  const blocksEl = document.getElementById(`${prefix}-blocks`);
  const scoreEl = document.getElementById(`${prefix}-score`);

  if (scoreEl) scoreEl.textContent = `${val}/2`;
  if (blocksEl && blocksEl.children.length >= 2) {
    const colorClass =
      val === 2 ? "bg-oxblood-crimson" : val === 1 ? "bg-ochre-amber" : "bg-warm-sand";
    blocksEl.children[0].className = `h-3.5 rounded-block ${
      val >= 1 ? colorClass : "bg-warm-sand"
    }`;
    blocksEl.children[1].className = `h-3.5 rounded-block ${
      val === 2 ? "bg-oxblood-crimson" : "bg-warm-sand"
    }`;
  }
}

function updateCompositeScore(totalScore, timestamp) {
  const total = Math.max(0, Math.min(10, Number(totalScore) || 0));

  if (scoreTimeEl && timestamp) scoreTimeEl.textContent = formatUtcTime(timestamp);
  if (compositeScoreEl) compositeScoreEl.textContent = `${total} / 10`;

  if (compositeMeterEl) {
    compositeMeterEl.setAttribute("aria-valuenow", String(total));
    const segs = compositeMeterEl.children;
    for (let i = 0; i < segs.length; i++) {
      if (i < total) {
        if (i < 3) segs[i].className = "h-4 rounded-block bg-ochre-amber";
        else if (i < 6) segs[i].className = "h-4 rounded-block bg-burnt-terracotta";
        else segs[i].className = "h-4 rounded-block bg-oxblood-crimson";
      } else {
        segs[i].className = "h-4 rounded-block bg-warm-sand";
      }
    }
  }

  if (compositeBadgeEl && compositeSeverityTextEl && compositeCardEl) {
    if (total >= 7) {
      compositeSeverityTextEl.textContent = "SEVERE";
      compositeBadgeEl.className =
        "inline-flex items-center px-3 py-1.5 rounded-sm bg-oxblood-crimson text-pure-ivory font-label text-label-md tracking-wide";
      compositeCardEl.className =
        "bg-pure-ivory border-[1.5px] border-oxblood-crimson rounded-lg p-5 flex flex-col justify-between gap-4";
    } else if (total >= 4) {
      compositeSeverityTextEl.textContent = "MODERATE";
      compositeBadgeEl.className =
        "inline-flex items-center px-3 py-1.5 rounded-sm bg-burnt-terracotta text-pure-ivory font-label text-label-md tracking-wide";
      compositeCardEl.className =
        "bg-pure-ivory border-[1.5px] border-burnt-terracotta rounded-lg p-5 flex flex-col justify-between gap-4";
    } else if (total >= 1) {
      compositeSeverityTextEl.textContent = "MILD";
      compositeBadgeEl.className =
        "inline-flex items-center px-3 py-1.5 rounded-sm bg-ochre-amber text-pure-ivory font-label text-label-md tracking-wide";
      compositeCardEl.className =
        "bg-pure-ivory border-[1.5px] border-ochre-amber rounded-lg p-5 flex flex-col justify-between gap-4";
    } else {
      compositeSeverityTextEl.textContent = "CALM";
      compositeBadgeEl.className =
        "inline-flex items-center px-3 py-1.5 rounded-sm bg-slate-petrol text-alabaster-cream font-label text-label-md tracking-wide";
      compositeCardEl.className =
        "bg-pure-ivory border border-warm-sand rounded-lg p-5 flex flex-col justify-between gap-4";
    }
  }
}

function playVoiceAlert(event) {
  if (!event) return;

  if (activeAudio) {
    activeAudio.pause();
    activeAudio = null;
  }

  if (replayLabel) replayLabel.textContent = "Playing Voice Alert";
  const resetLabel = () => {
    if (replayLabel) replayLabel.textContent = "Replay Voice Alert";
  };

  if (event.alert_audio_url) {
    const audioUrl = event.alert_audio_url.startsWith("http")
      ? event.alert_audio_url
      : `${API_BASE_URL}${event.alert_audio_url}`;
    activeAudio = new Audio(audioUrl);
    activeAudio.onended = resetLabel;
    activeAudio.onerror = () => {
      speakFallback(event.caregiver_summary || event.evidence, resetLabel);
    };
    activeAudio.play().catch(() => {
      speakFallback(event.caregiver_summary || event.evidence, resetLabel);
    });
  } else {
    speakFallback(event.caregiver_summary || event.evidence, resetLabel);
  }
}

function speakFallback(text, onDone) {
  if (!text || !("speechSynthesis" in window)) {
    setTimeout(onDone, 1200);
    return;
  }
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.rate = 0.98;
  utter.onend = onDone;
  utter.onerror = onDone;
  window.speechSynthesis.speak(utter);
}

function renderTimelineChart(scores) {
  if (!timelineChartSvg || scores.length === 0) return;

  const points = scores.slice(-12);
  const startX = 52;
  const stepX = 48;
  const baseY = 138;
  const scaleY = 12.5;

  let barsMarkup = "";
  let polyPoints = [];
  let dotsMarkup = "";

  const offset = 12 - points.length;
  points.forEach((val, idx) => {
    const clamped = Math.max(0, Math.min(10, Number(val) || 0));
    const x = startX + (offset + idx) * stepX;
    const h = Math.max(4, clamped * scaleY);
    const y = baseY - h;
    const cx = x + 12;
    const cy = baseY - clamped * scaleY;

    const fill =
      clamped >= 7 ? "#8B1E29" : clamped >= 4 ? "#2C4650" : "#C88A3B";

    barsMarkup += `<rect x="${x}" y="${y}" width="24" height="${h}" rx="4" fill="${fill}"></rect>`;
    polyPoints.push(`${cx},${cy}`);
    dotsMarkup += `<rect x="${cx - 2.5}" y="${cy - 2.5}" width="5" height="5" rx="1" fill="${
      clamped >= 7 ? "#8B1E29" : "#2C4650"
    }"></rect>`;
  });

  const dynamicLayer = document.getElementById("timeline-dynamic-layer");
  if (dynamicLayer) {
    dynamicLayer.innerHTML = `
      ${barsMarkup}
      <line x1="36" y1="88" x2="624" y2="88" stroke="#8B1E29" stroke-width="1.5" stroke-dasharray="5 4"></line>
      <polyline points="${polyPoints.join(" ")}" fill="none" stroke="#2C4650" stroke-width="2"></polyline>
      ${dotsMarkup}
    `;
  }
}

function renderShiftLog(events) {
  if (!incidentLogBody || !Array.isArray(events) || events.length === 0) return;

  const recent = events.slice(-4).reverse();
  incidentLogBody.innerHTML = recent
    .map((ev) => {
      const timeStr = formatUtcTime(ev.timestamp);
      const score = ev.total_score ?? 0;
      const trigger = ev.evidence || ev.caregiver_summary || "Routine telemetry window";
      return `
        <tr>
          <td class="py-2.5 pr-4 font-mono text-mono-sm tabular-nums whitespace-nowrap">${timeStr}</td>
          <td class="py-2.5 pr-4 font-mono text-mono-sm text-slate-petrol tabular-nums whitespace-nowrap">Score ${score}/10</td>
          <td class="py-2.5">${trigger}</td>
        </tr>
      `;
    })
    .join("");
}

async function pollLatest() {
  try {
    const res = await fetch(`${API_BASE_URL}/api/latest`);
    if (!res.ok) return;
    const data = await res.json();

    if (data.snapshot && data.snapshot.snapshot_b64 && liveStreamImgEl) {
      liveStreamImgEl.src = `data:image/jpeg;base64,${data.snapshot.snapshot_b64}`;
      liveStreamImgEl.classList.remove("hidden");
      if (liveFallbackEl) liveFallbackEl.classList.add("hidden");
      if (streamStatusTextEl) streamStatusTextEl.textContent = "CAM-04 | LIVE";
    }

    if (data.event && data.event.snapshot_b64 && eventSnapshotImgEl) {
      eventSnapshotImgEl.src = `data:image/jpeg;base64,${data.event.snapshot_b64}`;
      eventSnapshotImgEl.classList.remove("hidden");
      if (eventSnapshotFallbackEl) eventSnapshotFallbackEl.classList.add("hidden");
      if (snapshotCaptionEl) {
        snapshotCaptionEl.textContent = `SCORE ${data.event.total_score ?? 0}/10`;
      }
    }

    if (data.event) {
      const ev = data.event;
      const evKey = ev.id || ev.timestamp;
      const prevKey = latestEvent ? (latestEvent.id || latestEvent.timestamp) : null;
      const isNewEvent = !latestEvent || prevKey !== evKey;
      latestEvent = ev;

      updateCompositeScore(ev.total_score, ev.timestamp);
      DOMAINS.forEach((d) => updateDomainRow(d.prefix, ev[d.key]));

      if (directiveTextEl) {
        directiveTextEl.textContent =
          ev.caregiver_summary ||
          ev.evidence ||
          "Monitoring patient baseline. No acute discomfort cues detected.";
      }

      if (isNewEvent) {
        timelineHistory.push(ev.total_score ?? 0);
        if (timelineHistory.length > 12) timelineHistory.shift();
        renderTimelineChart(timelineHistory);

        if (
          voiceAlertsArmed &&
          ev.total_score >= 4 &&
          evKey !== lastSpokenEventId
        ) {
          lastSpokenEventId = evKey;
          if (ackLabel) ackLabel.textContent = "Acknowledge Alert";
          playVoiceAlert(ev);
        }
      }
    }
  } catch (err) {
    // Backend offline; BroadcastChannel still updates live preview
  }
}

async function pollShiftLog() {
  try {
    const res = await fetch(`${API_BASE_URL}/api/shift-log`);
    if (!res.ok) return;
    const data = await res.json();
    const events = Array.isArray(data) ? data : data.events || [];
    if (events.length > 0) {
      renderShiftLog(events);
      if (timelineHistory.length === 0) {
        timelineHistory = events
          .slice(-12)
          .map((e) => e.total_score ?? 0);
        renderTimelineChart(timelineHistory);
      }
    }
  } catch (err) {
    // Silent retry
  }
}

async function submitConsolability(consolabilityValue) {
  const base = latestEvent || {
    breathing: 1,
    negative_vocalization: 2,
    facial_expression: 2,
    body_language: 1,
    evidence: "Caregiver consolability assessment recorded.",
  };

  const nextConsolability =
    base.consolability === consolabilityValue ? 0 : consolabilityValue;

  const total_score = Math.min(
    10,
    (base.breathing || 0) +
      (base.negative_vocalization || 0) +
      (base.facial_expression || 0) +
      (base.body_language || 0) +
      nextConsolability
  );

  const severity =
    total_score >= 7
      ? "severe"
      : total_score >= 4
      ? "moderate"
      : total_score >= 1
      ? "mild"
      : "none";

  updateDomainRow("domain-consolability", nextConsolability);
  updateCompositeScore(total_score, new Date().toISOString());

  try {
    await fetch(`${API_BASE_URL}/api/pain-event?force_summary=true`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        breathing: base.breathing || 0,
        negative_vocalization: base.negative_vocalization || 0,
        facial_expression: base.facial_expression || 0,
        body_language: base.body_language || 0,
        consolability: nextConsolability,
        total_score,
        severity,
        evidence: base.evidence || "Caregiver consolability score updated.",
      }),
    });
    await pollLatest();
    await pollShiftLog();
  } catch (err) {
    // Keep optimistic update
  }
}

if (landmarksBtn && landmarksLabel && landmarksOverlayEl) {
  landmarksBtn.addEventListener("click", () => {
    landmarksOn = !landmarksOn;
    landmarksBtn.setAttribute("aria-pressed", String(landmarksOn));
    landmarksLabel.textContent = landmarksOn ? "Landmarks: ON" : "Landmarks: OFF";
    landmarksOverlayEl.style.display = landmarksOn ? "block" : "none";
  });
}

if (voiceAlertsBtn && voiceAlertsLabel) {
  voiceAlertsBtn.addEventListener("click", () => {
    voiceAlertsArmed = !voiceAlertsArmed;
    voiceAlertsLabel.textContent = voiceAlertsArmed
      ? "Voice Alerts: Armed"
      : "Voice Alerts: Muted";
  });
}

if (replayBtn) {
  replayBtn.addEventListener("click", () => {
    if (latestEvent) {
      playVoiceAlert(latestEvent);
    } else {
      speakFallback(
        directiveTextEl ? directiveTextEl.textContent : "No active alert.",
        () => {
          if (replayLabel) replayLabel.textContent = "Replay Voice Alert";
        }
      );
    }
  });
}

if (ackBtn && ackLabel) {
  ackBtn.addEventListener("click", () => {
    ackLabel.textContent = "Alert Acknowledged";
    if (activeAudio) {
      activeAudio.pause();
      activeAudio = null;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  });
}

if (btnReassured) {
  btnReassured.addEventListener("click", () => submitConsolability(1));
}

if (btnUnconsolable) {
  btnUnconsolable.addEventListener("click", () => submitConsolability(2));
}

pollLatest();
pollShiftLog();
setInterval(pollLatest, 1500);
setInterval(pollShiftLog, 5000);