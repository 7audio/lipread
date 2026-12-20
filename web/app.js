const TARGET_FPS = 25;
const MAX_FRAMES = 300;
const DETECT_EVERY_MS = 280;
const DEFAULT_SERVER = "http://127.0.0.1:8765";
const SERVER_STORAGE_KEY = "lipread.serverUrl";

const preview = document.getElementById("preview");
const grabber = document.getElementById("grabber");
const startBtn = document.getElementById("start-btn");
const stopBtn = document.getElementById("stop-btn");
const sampleBtn = document.getElementById("sample-btn");
const retryCameraBtn = document.getElementById("retry-camera-btn");
const saveServerBtn = document.getElementById("save-server-btn");
const serverUrlInput = document.getElementById("server-url");
const transcript = document.getElementById("transcript");
const detail = document.getElementById("detail");
const mouthPreview = document.getElementById("mouth-preview");

const chips = {
  camera: document.getElementById("chip-camera"),
  model: document.getElementById("chip-model"),
  face: document.getElementById("chip-face"),
  recog: document.getElementById("chip-recog"),
};

let stream = null;
let recording = false;
let frames = [];
let captureTimer = null;
let detectTimer = null;
let modelReady = false;
let apiBase = loadServerUrl();

serverUrlInput.value = apiBase;

function loadServerUrl() {
  try {
    const saved = localStorage.getItem(SERVER_STORAGE_KEY);
    if (saved) {
      return normalizeServerUrl(saved);
    }
  } catch (error) {
    // ignore storage failures
  }
  return DEFAULT_SERVER;
}

function normalizeServerUrl(value) {
  const trimmed = String(value || "").trim().replace(/\/+$/, "");
  return trimmed || DEFAULT_SERVER;
}

function saveServerUrl() {
  apiBase = normalizeServerUrl(serverUrlInput.value);
  serverUrlInput.value = apiBase;
  try {
    localStorage.setItem(SERVER_STORAGE_KEY, apiBase);
  } catch (error) {
    // ignore storage failures
  }
  setDetail(`Using recognition server at ${apiBase}. Checking status…`);
  refreshModelStatus();
}

function apiUrl(path) {
  return `${apiBase}${path.startsWith("/") ? path : `/${path}`}`;
}

function setChip(name, state, text) {
  chips[name].dataset.state = state;
  chips[name].textContent = text;
}

function setDetail(text) {
  detail.textContent = text;
}

function unreachableMessage(error) {
  const raw = String(error && error.message ? error.message : error || "");
  const lower = raw.toLowerCase();
  if (
    lower.includes("failed to fetch") ||
    lower.includes("networkerror") ||
    lower.includes("load failed") ||
    lower.includes("private network") ||
    lower.includes("local network") ||
    lower.includes("permission")
  ) {
    return (
      `Could not reach the local recognition server at ${apiBase}. ` +
      "Start it with: python scripts/download_assets.py && python server.py. " +
      "If Chrome asks to allow local network / private network access for this site, allow it, then click Use server."
    );
  }
  return (
    `Could not reach the local recognition server at ${apiBase}. ` +
    "Start it with: python scripts/download_assets.py && python server.py"
  );
}

async function apiFetch(path, options) {
  try {
    return await fetch(apiUrl(path), options);
  } catch (error) {
    const err = new Error(unreachableMessage(error));
    err.cause = error;
    err.unreachable = true;
    throw err;
  }
}

async function refreshModelStatus() {
  try {
    const response = await apiFetch("/api/status");
    const data = await response.json();
    modelReady = Boolean(data.model_loaded);
    if (modelReady) {
      setChip("model", "ok", "Model: loaded");
      if (!recording) {
        setDetail(`Connected to ${apiBase}. Face the lens, then start an utterance.`);
      }
    } else {
      setChip("model", "bad", "Model: not loaded");
      setDetail(
        data.error ||
          "The lip-reading model is not loaded on the local server. Run python scripts/download_assets.py and restart python server.py."
      );
    }
    sampleBtn.disabled = !data.sample_available || !modelReady;
  } catch (error) {
    modelReady = false;
    setChip("model", "bad", "Model: server unreachable");
    setDetail(error.message || unreachableMessage(error));
    sampleBtn.disabled = true;
  }
  updateButtons();
}

function updateButtons() {
  const cameraReady = Boolean(stream);
  startBtn.disabled = !cameraReady || !modelReady || recording;
  stopBtn.disabled = !recording;
}

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setChip("camera", "bad", "Camera: not supported");
    setDetail("This browser cannot open a camera. Use Chrome or Firefox.");
    return;
  }

  setChip("camera", "wait", "Camera: requesting permission");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: TARGET_FPS },
      },
    });
    preview.srcObject = stream;
    await preview.play();
    setChip("camera", "ok", "Camera: live");
    setDetail("Camera is live. Face the lens, then start an utterance.");
    retryCameraBtn.hidden = true;
    startDetectLoop();
  } catch (error) {
    setChip("camera", "bad", "Camera: permission denied or unavailable");
    setDetail("Camera access was blocked or no camera was found. Allow the camera, then retry.");
    retryCameraBtn.hidden = false;
  }
  updateButtons();
}

function grabJpeg(quality = 0.82) {
  if (!preview.videoWidth) {
    return null;
  }
  grabber.width = preview.videoWidth;
  grabber.height = preview.videoHeight;
  const context = grabber.getContext("2d");
  context.drawImage(preview, 0, 0);
  return new Promise((resolve) => {
    grabber.toBlob((blob) => resolve(blob), "image/jpeg", quality);
  });
}

function startDetectLoop() {
  stopDetectLoop();
  detectTimer = setInterval(async () => {
    if (!modelReady || recording || !stream) {
      return;
    }
    const blob = await grabJpeg(0.6);
    if (!blob) {
      return;
    }
    const body = new FormData();
    body.append("frame", blob, "frame.jpg");
    try {
      const response = await apiFetch("/api/detect", { method: "POST", body });
      const data = await response.json();
      if (data.face && data.mouth) {
        setChip("face", "ok", "Face / mouth: detected");
      } else if (data.face) {
        setChip("face", "busy", "Face / mouth: face found, mouth unclear");
      } else {
        setChip("face", "bad", "Face / mouth: not detected");
      }
    } catch (error) {
      setChip("face", "wait", "Face / mouth: check failed");
    }
  }, DETECT_EVERY_MS);
}

function stopDetectLoop() {
  if (detectTimer) {
    clearInterval(detectTimer);
    detectTimer = null;
  }
}

async function startUtterance() {
  frames = [];
  recording = true;
  mouthPreview.hidden = true;
  setChip("recog", "busy", "Recognition: recording utterance");
  setDetail("Recording mouth movements. Mouth the sentence, then stop.");
  updateButtons();

  const interval = 1000 / TARGET_FPS;
  captureTimer = setInterval(async () => {
    if (!recording) {
      return;
    }
    if (frames.length >= MAX_FRAMES) {
      stopUtterance();
      return;
    }
    const blob = await grabJpeg(0.85);
    if (blob) {
      frames.push(blob);
    }
  }, interval);
}

async function stopUtterance() {
  if (!recording) {
    return;
  }
  recording = false;
  if (captureTimer) {
    clearInterval(captureTimer);
    captureTimer = null;
  }
  updateButtons();
  setChip("recog", "busy", "Recognition: running");
  setDetail(`Read ${frames.length} frames. Running the lip-reading model…`);

  if (frames.length < 8) {
    setChip("recog", "bad", "Recognition: utterance too short");
    setDetail("The recording was too short. Start again and mouth a full phrase.");
    return;
  }

  const body = new FormData();
  frames.forEach((blob, index) => {
    body.append("frames", blob, `frame-${String(index).padStart(4, "0")}.jpg`);
  });

  try {
    const response = await apiFetch("/api/recognize", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Recognition failed.");
    }
    showResult(data, "camera");
  } catch (error) {
    setChip("recog", "bad", "Recognition: failed");
    setDetail(error.message);
  }
}

async function runSample() {
  sampleBtn.disabled = true;
  setChip("recog", "busy", "Recognition: running sample clip");
  setDetail("Running the public sample clip through the same lip-reading pipeline…");
  try {
    const response = await apiFetch("/api/recognize-sample", { method: "POST" });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Sample recognition failed.");
    }
    showResult(data, "sample");
  } catch (error) {
    setChip("recog", "bad", "Recognition: sample failed");
    setDetail(error.message);
  } finally {
    sampleBtn.disabled = false;
    updateButtons();
  }
}

function showResult(data, source) {
  transcript.value = data.text || "";
  const faceNote = `${data.faces_detected}/${data.frames} frames had a face`;
  if (source === "sample" && data.known_transcript) {
    setDetail(
      `Sample output: “${data.text || "(empty)"}”. Known transcript: “${data.known_transcript}”. ${faceNote}.`
    );
  } else {
    setDetail(`Recognized from lip movements only. ${faceNote}.`);
  }
  setChip("recog", data.text ? "ok" : "busy", data.text ? "Recognition: finished" : "Recognition: no words decoded");
  if (source === "camera") {
    if (data.face_detect_ratio >= 0.6) {
      setChip("face", "ok", "Face / mouth: detected");
    } else {
      setChip("face", "bad", "Face / mouth: weak detection");
    }
  }
  if (data.mouth_preview) {
    mouthPreview.src = data.mouth_preview;
    mouthPreview.hidden = false;
  }
}

startBtn.addEventListener("click", startUtterance);
stopBtn.addEventListener("click", stopUtterance);
sampleBtn.addEventListener("click", runSample);
retryCameraBtn.addEventListener("click", startCamera);
saveServerBtn.addEventListener("click", saveServerUrl);
serverUrlInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    saveServerUrl();
  }
});

refreshModelStatus();
startCamera();
setInterval(refreshModelStatus, 4000);
