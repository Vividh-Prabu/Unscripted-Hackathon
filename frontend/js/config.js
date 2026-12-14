const params = new URLSearchParams(window.location.search);
const isLocal = ["127.0.0.1", "localhost"].includes(window.location.hostname);
const defaultApi = isLocal
  ? "http://127.0.0.1:8000"
  : "https://whose-biological-navy-insights.trycloudflare.com";
export const API_BASE_URL = (params.get("api") || defaultApi).replace(/\/$/, "");
export const BED_ID = "Bed 04";
export const SNAPSHOT_INTERVAL_MS = 1500;
export const PAIN_WINDOW_MS = 5000;
