/* Monitor en directo y análisis de imagen con reseteo limpio entre modos */

const EMOTION_STYLES = {
  angry:    { es: "Enfado",    hex: "#DC4C3E", rgb: "220, 76, 62" },
  disgust:  { es: "Asco",      hex: "#7FA650", rgb: "127, 166, 80" },
  fear:     { es: "Miedo",     hex: "#6E85B7", rgb: "110, 133, 183" },
  happy:    { es: "Felicidad", hex: "#E09F3E", rgb: "224, 159, 62" },
  neutral:  { es: "Neutral",   hex: "#94A3B8", rgb: "148, 163, 184" },
  sad:      { es: "Tristeza",  hex: "#4A89C7", rgb: "74, 137, 199" },
  surprise: { es: "Sorpresa",  hex: "#D46A84", rgb: "212, 106, 132" },
};

const REGION_STYLES = [
  { key: "cejas",       label: "Cejas",         color: "#E09F3E" },
  { key: "ojos",        label: "Ojos",          color: "#4A89C7" },
  { key: "nariz",       label: "Nariz",         color: "#7FA650" },
  { key: "boca",        label: "Boca",          color: "#D46A84" },
  { key: "resto_fondo", label: "Resto y fondo", color: "#71717A" },
];

const LANDMARK_COLORS = {
  cejas: "rgba(224, 159, 62, 0.85)",
  ojos:  "rgba(74, 137, 199, 0.85)",
  nariz: "rgba(127, 166, 80, 0.85)",
  boca:  "rgba(212, 106, 132, 0.85)",
};

const TIMELINE_WINDOW_MS = 30000;

let apiMeta = {};
let currentMode = "webcam";
let currentModel = "modelo_1";
let lastUploadedFile = null;
let modeGeneration = 0; // Invalida respuestas tardías al cambiar de modo
let stream = null;
let isRunning = false;
let isPaused = false;
let inFlight = false;
let timelinePoints = [];
let smoothBox = null;

const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

// DOM
const btnModeWebcam = document.getElementById("btnModeWebcam");
const btnModeImage = document.getElementById("btnModeImage");
const modelButtons = Array.from(document.querySelectorAll(".model-btn"));

const uploadStage = document.getElementById("uploadStage");
const uploadDropzone = document.getElementById("uploadDropzone");
const studioGrid = document.getElementById("studioGrid");
const timelinePanel = document.getElementById("timelinePanel");

const videoEl = document.getElementById("webcamVideo");
const uploadedPreview = document.getElementById("uploadedPreview");
const overlayCanvas = document.getElementById("overlayCanvas");
const overlayCtx = overlayCanvas.getContext("2d");
const viewportEmpty = document.getElementById("viewportEmpty");
const emptyTitle = document.getElementById("emptyTitle");
const emptyDesc = document.getElementById("emptyDesc");

const webcamControls = document.getElementById("webcamControls");
const imageControls = document.getElementById("imageControls");
const btnStartCam = document.getElementById("btnStartCam");
const btnPauseCam = document.getElementById("btnPauseCam");
const btnStopCam = document.getElementById("btnStopCam");
const fileInput = document.getElementById("fileInput");
const fileNameHint = document.getElementById("fileNameHint");

const readoutLabel = document.getElementById("readoutLabel");
const emotionTitle = document.getElementById("emotionTitle");
const emotionConf = document.getElementById("emotionConf");
const probList = document.getElementById("probList");
const xaiImg = document.getElementById("xaiImg");
const xaiPlaceholder = document.getElementById("xaiPlaceholder");
const anatList = document.getElementById("anatList");
const timelineCanvas = document.getElementById("timelineCanvas");
const timelineCtx = timelineCanvas.getContext("2d");

function setAccentEmotion(emotion) {
  const style = EMOTION_STYLES[emotion] || EMOTION_STYLES.neutral;
  document.documentElement.style.setProperty("--accent", style.hex);
  document.documentElement.style.setProperty("--accent-rgb", style.rgb);
}

function resetInspector() {
  setAccentEmotion("neutral");
  clearOverlay();
  readoutLabel.hidden = true;
  emotionTitle.textContent = "Sin detección";
  emotionConf.textContent = "";
  renderProbabilities(
    { happy: 0, neutral: 0, sad: 0, angry: 0, surprise: 0, fear: 0, disgust: 0 },
    null
  );
  renderAnatomical({ cejas: 0, ojos: 0, nariz: 0, boca: 0, resto_fondo: 0 });
  xaiImg.src = "";
  xaiImg.hidden = true;
  xaiPlaceholder.hidden = false;
  timelinePoints = [];
  drawTimeline();
}

function renderProbabilities(probs, topEmotion) {
  const entries = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  probList.innerHTML = entries
    .map(([emo, val]) => {
      const st = EMOTION_STYLES[emo] || { es: emo, hex: "#94A3B8" };
      const pct = (val * 100).toFixed(1);
      const isTop = emo === topEmotion;
      const color = isTop ? st.hex : "rgba(255, 255, 255, 0.24)";
      return `
        <div class="bar-row ${isTop ? "dominant" : ""}">
          <div class="bar-meta">
            <span>${st.es}</span>
            <span class="mono-stat">${pct}%</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${pct}%; background:${color};"></div>
          </div>
        </div>`;
    })
    .join("");
}

function renderAnatomical(attention) {
  anatList.innerHTML = REGION_STYLES.map(({ key, label, color }) => {
    const val = Number(attention[key] || 0);
    return `
      <div class="bar-row">
        <div class="bar-meta">
          <span>${label}</span>
          <span class="mono-stat">${val.toFixed(1)}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${Math.min(val, 100)}%; background:${color};"></div>
        </div>
      </div>`;
  }).join("");
}

function clearOverlay() {
  smoothBox = null;
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

function drawOverlay(data, mirrorX) {
  const rect = overlayCanvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const targetW = Math.round(rect.width * dpr);
  const targetH = Math.round(rect.height * dpr);
  if (overlayCanvas.width !== targetW || overlayCanvas.height !== targetH) {
    overlayCanvas.width = targetW;
    overlayCanvas.height = targetH;
  }

  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  if (!data || !data.face_detected || !data.bbox) {
    smoothBox = null;
    return;
  }

  const w = overlayCanvas.width;
  const h = overlayCanvas.height;
  const st = EMOTION_STYLES[data.emotion] || EMOTION_STYLES.neutral;
  let [x1, y1, x2, y2] = data.bbox;

  if (mirrorX) {
    const nx1 = 1 - x2;
    const nx2 = 1 - x1;
    x1 = nx1;
    x2 = nx2;
  }

  // Cuadrado real (lado = max(ancho, alto)) centrado sobre el rostro y estabilizado
  const rawCx = ((x1 + x2) * 0.5) * w;
  const rawCy = ((y1 + y2) * 0.5) * h;
  const rawSide = Math.max((x2 - x1) * w, (y2 - y1) * h);

  if (smoothBox && currentMode === "webcam") {
    const alpha = 0.28;
    smoothBox.cx += (rawCx - smoothBox.cx) * alpha;
    smoothBox.cy += (rawCy - smoothBox.cy) * alpha;
    smoothBox.side += (rawSide - smoothBox.side) * alpha;
  } else {
    smoothBox = { cx: rawCx, cy: rawCy, side: rawSide };
  }

  const side = Math.min(smoothBox.side, Math.min(w, h) * 0.94);
  const bx = Math.max(4 * dpr, Math.min(w - side - 4 * dpr, smoothBox.cx - side / 2));
  const by = Math.max(4 * dpr, Math.min(h - side - 4 * dpr, smoothBox.cy - side / 2));

  // Cuadrado con doble trazo (contorno oscuro + color de la emoción) visible sobre cualquier fondo
  overlayCtx.strokeStyle = "rgba(0, 0, 0, 0.68)";
  overlayCtx.lineWidth = 6.5 * dpr;
  overlayCtx.strokeRect(bx, by, side, side);

  overlayCtx.strokeStyle = st.hex;
  overlayCtx.lineWidth = 3.2 * dpr;
  overlayCtx.strokeRect(bx, by, side, side);

  if (data.landmarks) {
    for (const [region, pts] of Object.entries(data.landmarks)) {
      overlayCtx.fillStyle = LANDMARK_COLORS[region] || "rgba(255,255,255,0.75)";
      for (const [px, py] of pts) {
        const cx = (mirrorX ? 1 - px : px) * w;
        const cy = py * h;
        overlayCtx.beginPath();
        overlayCtx.arc(cx, cy, 2 * dpr, 0, Math.PI * 2);
        overlayCtx.fill();
      }
    }
  }
}

function drawTimeline() {
  const rect = timelineCanvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (timelineCanvas.width !== w || timelineCanvas.height !== h) {
    timelineCanvas.width = w;
    timelineCanvas.height = h;
  }

  timelineCtx.clearRect(0, 0, w, h);

  const padL = 34 * dpr;
  const padR = 12 * dpr;
  const padT = 14 * dpr;
  const padB = 20 * dpr;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  timelineCtx.strokeStyle = "rgba(255, 255, 255, 0.06)";
  timelineCtx.lineWidth = 1 * dpr;
  timelineCtx.font = `${10 * dpr}px "IBM Plex Mono", monospace`;
  timelineCtx.fillStyle = "rgba(161, 161, 170, 0.7)";
  for (const level of [0.25, 0.5, 0.75]) {
    const y = padT + plotH * (1 - level);
    timelineCtx.beginPath();
    timelineCtx.moveTo(padL, y);
    timelineCtx.lineTo(padL + plotW, y);
    timelineCtx.stroke();
    timelineCtx.fillText(`${Math.round(level * 100)}%`, 4 * dpr, y + 3 * dpr);
  }

  const now = Date.now();
  timelinePoints = timelinePoints.filter((pt) => now - pt.t <= TIMELINE_WINDOW_MS);

  if (timelinePoints.length < 2) {
    timelineCtx.fillStyle = "rgba(113, 113, 122, 0.85)";
    timelineCtx.font = `${11 * dpr}px "Plus Jakarta Sans", sans-serif`;
    timelineCtx.fillText("Esperando señal en directo para trazar la evolución...", padL + 8 * dpr, padT + plotH * 0.54);
    return;
  }

  timelineCtx.lineWidth = 2.2 * dpr;
  for (let i = 1; i < timelinePoints.length; i++) {
    const p0 = timelinePoints[i - 1];
    const p1 = timelinePoints[i];
    const x0 = padL + plotW * (1 - (now - p0.t) / TIMELINE_WINDOW_MS);
    const y0 = padT + plotH * (1 - Math.min(Math.max(p0.conf, 0), 1));
    const x1 = padL + plotW * (1 - (now - p1.t) / TIMELINE_WINDOW_MS);
    const y1 = padT + plotH * (1 - Math.min(Math.max(p1.conf, 0), 1));
    const st = EMOTION_STYLES[p1.emotion] || EMOTION_STYLES.neutral;

    timelineCtx.strokeStyle = st.hex;
    timelineCtx.beginPath();
    timelineCtx.moveTo(x0, y0);
    timelineCtx.lineTo(x1, y1);
    timelineCtx.stroke();
  }

  const last = timelinePoints[timelinePoints.length - 1];
  const lx = padL + plotW * (1 - (now - last.t) / TIMELINE_WINDOW_MS);
  const ly = padT + plotH * (1 - Math.min(Math.max(last.conf, 0), 1));
  const lastSt = EMOTION_STYLES[last.emotion] || EMOTION_STYLES.neutral;
  timelineCtx.fillStyle = lastSt.hex;
  timelineCtx.beginPath();
  timelineCtx.arc(lx, ly, 3.8 * dpr, 0, Math.PI * 2);
  timelineCtx.fill();
}

function updateInspector(data, mirrorX) {
  if (!data.face_detected) {
    setAccentEmotion("neutral");
    clearOverlay();
    readoutLabel.hidden = true;
    emotionTitle.textContent = "Sin rostro";
    emotionConf.textContent = "";
    renderProbabilities(
      { happy: 0, neutral: 0, sad: 0, angry: 0, surprise: 0, fear: 0, disgust: 0 },
      null
    );
    renderAnatomical({ cejas: 0, ojos: 0, nariz: 0, boca: 0, resto_fondo: 0 });
    xaiImg.src = "";
    xaiImg.hidden = true;
    xaiPlaceholder.hidden = false;
    return;
  }

  const st = EMOTION_STYLES[data.emotion] || EMOTION_STYLES.neutral;
  setAccentEmotion(data.emotion);

  readoutLabel.hidden = false;
  emotionTitle.textContent = st.es;
  emotionConf.textContent = `${(data.confidence * 100).toFixed(1)}%`;

  renderProbabilities(data.probabilities, data.emotion);
  renderAnatomical(data.anatomical_attention || {});

  if (data.xai_image) {
    xaiImg.src = data.xai_image;
    xaiImg.hidden = false;
    xaiPlaceholder.hidden = true;
  }

  drawOverlay(data, mirrorX);

  if (currentMode === "webcam") {
    timelinePoints.push({ t: Date.now(), emotion: data.emotion, conf: data.confidence });
    drawTimeline();
  }
}

async function sendFrameToApi(blob, useSmoother, mirrorX, gen) {
  const form = new FormData();
  form.append("file", blob, "frame.jpg");
  form.append("use_smoother", useSmoother ? "true" : "false");
  form.append("model_id", currentModel);

  const res = await fetch("/api/analyze", { method: "POST", body: form });
  if (!res.ok) return;
  const data = await res.json();

  // Ignoramos respuestas que llegaron tarde tras cambiar de pestaña, pausar o detener la cámara
  if (gen !== modeGeneration) return;
  if (currentMode === "webcam" && (!isRunning || isPaused)) return;

  updateInspector(data, mirrorX);
}

async function analysisLoop() {
  if (!isRunning || isPaused) return;
  const gen = modeGeneration;

  if (!inFlight && videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
    inFlight = true;
    const targetW = 360;
    const scale = targetW / videoEl.videoWidth;
    captureCanvas.width = targetW;
    captureCanvas.height = Math.round(videoEl.videoHeight * scale);
    // Espejamos al capturar para que el recorte XAI tenga la misma orientación que el vídeo
    captureCtx.save();
    captureCtx.translate(captureCanvas.width, 0);
    captureCtx.scale(-1, 1);
    captureCtx.drawImage(videoEl, 0, 0, captureCanvas.width, captureCanvas.height);
    captureCtx.restore();

    captureCanvas.toBlob(
      async (blob) => {
        try {
          if (blob && isRunning && gen === modeGeneration) {
            await sendFrameToApi(blob, true, false, gen);
          }
        } catch (err) {
          console.error(err);
        } finally {
          inFlight = false;
        }
      },
      "image/jpeg",
      0.82
    );
  }

  setTimeout(() => {
    if (isRunning && !isPaused && gen === modeGeneration) requestAnimationFrame(analysisLoop);
  }, 90);
}

async function startCamera() {
  try {
    modeGeneration += 1;
    await fetch("/api/reset", { method: "POST" });
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 600 }, facingMode: "user" },
      audio: false,
    });
    videoEl.srcObject = stream;
    videoEl.hidden = false;
    uploadedPreview.hidden = true;
    viewportEmpty.hidden = true;

    isRunning = true;
    isPaused = false;
    timelinePoints = [];
    smoothBox = null;
    btnStartCam.disabled = true;
    btnPauseCam.disabled = false;
    btnPauseCam.textContent = "Pausar";
    btnStopCam.disabled = false;

    analysisLoop();
  } catch {
    emptyTitle.textContent = "No se pudo acceder a la cámara";
    emptyDesc.textContent = "Comprueba los permisos del navegador o cambia a Analizar imagen.";
    viewportEmpty.hidden = false;
  }
}

function togglePauseCamera() {
  if (!isRunning) return;

  if (!isPaused) {
    // Congelamos el fotograma actual en espejo dentro de uploadedPreview
    modeGeneration += 1;
    isPaused = true;
    inFlight = false;

    if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
      const freezeCanvas = document.createElement("canvas");
      freezeCanvas.width = videoEl.videoWidth;
      freezeCanvas.height = videoEl.videoHeight;
      const fctx = freezeCanvas.getContext("2d");
      fctx.translate(freezeCanvas.width, 0);
      fctx.scale(-1, 1);
      fctx.drawImage(videoEl, 0, 0, freezeCanvas.width, freezeCanvas.height);
      uploadedPreview.src = freezeCanvas.toDataURL("image/jpeg", 0.92);
      uploadedPreview.hidden = false;
      videoEl.hidden = true;
    }

    btnPauseCam.textContent = "Reanudar";
  } else {
    // Reanudamos el vídeo en directo y el análisis
    isPaused = false;
    uploadedPreview.hidden = true;
    uploadedPreview.src = "";
    videoEl.hidden = false;
    btnPauseCam.textContent = "Pausar";
    analysisLoop();
  }
}

function stopCamera() {
  modeGeneration += 1;
  isRunning = false;
  isPaused = false;
  inFlight = false;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  videoEl.srcObject = null;
  btnStartCam.disabled = false;
  btnPauseCam.disabled = true;
  btnPauseCam.textContent = "Pausar";
  btnStopCam.disabled = true;
  clearOverlay();

  if (currentMode === "webcam") {
    uploadedPreview.hidden = true;
    uploadedPreview.src = "";
    videoEl.hidden = false;
    resetInspector();
    emptyTitle.textContent = "Cámara detenida";
    emptyDesc.textContent = "Pulsa Iniciar cámara para reanudar el análisis en directo.";
    viewportEmpty.hidden = false;
  }
}

function switchMode(mode) {
  currentMode = mode;
  stopCamera();
  resetInspector();

  const isCam = mode === "webcam";
  btnModeWebcam.classList.toggle("active", isCam);
  btnModeWebcam.setAttribute("aria-selected", String(isCam));
  btnModeImage.classList.toggle("active", !isCam);
  btnModeImage.setAttribute("aria-selected", String(!isCam));

  if (isCam) {
    uploadStage.hidden = true;
    studioGrid.hidden = false;
    timelinePanel.hidden = false;
    webcamControls.hidden = false;
    imageControls.hidden = true;
    videoEl.hidden = false;
    uploadedPreview.hidden = true;
    emptyTitle.textContent = "Vista en directo";
    emptyDesc.textContent = "Pulsa Iniciar cámara para empezar.";
    viewportEmpty.hidden = false;
  } else {
    // En Analizar imagen, empezamos mostrando SOLO la caja compacta de subida centrada
    studioGrid.hidden = true;
    uploadStage.hidden = false;
    lastUploadedFile = null;
    fileInput.value = "";
    fileNameHint.textContent = "";
    uploadedPreview.src = "";
    uploadedPreview.hidden = true;
  }
}

function handleUploadedFile(file) {
  if (!file) return;
  lastUploadedFile = file;
  const gen = ++modeGeneration;

  // Mostramos los paneles de resultado al subir la imagen (sin evolución temporal)
  uploadStage.hidden = true;
  studioGrid.hidden = false;
  timelinePanel.hidden = true;
  webcamControls.hidden = true;
  imageControls.hidden = false;
  videoEl.hidden = true;
  viewportEmpty.hidden = true;

  fileNameHint.textContent = file.name;
  const url = URL.createObjectURL(file);
  uploadedPreview.src = url;
  uploadedPreview.hidden = false;

  uploadedPreview.onload = async () => {
    await sendFrameToApi(file, false, false, gen);
  };
}

btnModeWebcam.addEventListener("click", () => switchMode("webcam"));
btnModeImage.addEventListener("click", () => switchMode("image"));

modelButtons.forEach((btn) => {
  btn.addEventListener("click", async () => {
    const selected = btn.dataset.model;
    if (!selected || selected === currentModel) return;
    currentModel = selected;
    modelButtons.forEach((b) => b.classList.toggle("active", b === btn));

    // Reiniciamos el suavizador al cambiar de arquitectura
    fetch("/api/reset", { method: "POST" }).catch(() => {});

    // Si hay una imagen subida en pantalla, la re-evaluamos automáticamente con el nuevo modelo
    if (currentMode === "image" && lastUploadedFile && !studioGrid.hidden) {
      const gen = ++modeGeneration;
      await sendFrameToApi(lastUploadedFile, false, false, gen);
    }
  });
});

btnStartCam.addEventListener("click", startCamera);
btnPauseCam.addEventListener("click", togglePauseCamera);
btnStopCam.addEventListener("click", stopCamera);

fileInput.addEventListener("change", (e) => {
  handleUploadedFile(e.target.files?.[0]);
});

// Soporte para arrastrar y soltar en la caja de subida
uploadDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadDropzone.classList.add("dragover");
});
uploadDropzone.addEventListener("dragleave", () => {
  uploadDropzone.classList.remove("dragover");
});
uploadDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadDropzone.classList.remove("dragover");
  handleUploadedFile(e.dataTransfer?.files?.[0]);
});

window.addEventListener("resize", drawTimeline);

// Fondo futurista alternativo: ondas de señal suaves (ribbons) que fluyen despacio
(function initWaveBackground() {
  const bg = document.getElementById("bgCanvas");
  if (!bg) return;
  const ctx = bg.getContext("2d");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let w = 0;
  let h = 0;
  let t = 0;

  const WAVES = [
    { yBase: 0.22, amp: 38, freq: 0.0024, speed: 0.008, width: 1.8, alpha: 0.36 },
    { yBase: 0.34, amp: 50, freq: 0.0019, speed: 0.006, width: 1.4, alpha: 0.26 },
    { yBase: 0.50, amp: 60, freq: 0.0016, speed: 0.007, width: 2.0, alpha: 0.34 },
    { yBase: 0.64, amp: 46, freq: 0.0021, speed: 0.005, width: 1.5, alpha: 0.24 },
    { yBase: 0.76, amp: 40, freq: 0.0026, speed: 0.009, width: 1.3, alpha: 0.22 },
    { yBase: 0.88, amp: 32, freq: 0.0022, speed: 0.006, width: 1.2, alpha: 0.18 },
  ];

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    w = window.innerWidth;
    h = window.innerHeight;
    bg.width = Math.round(w * dpr);
    bg.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function step() {
    ctx.clearRect(0, 0, w, h);
    const accentRgb = getComputedStyle(document.documentElement)
      .getPropertyValue("--accent-rgb")
      .trim() || "148, 163, 184";

    for (let idx = 0; idx < WAVES.length; idx++) {
      const wave = WAVES[idx];
      const baseY = h * wave.yBase;

      ctx.beginPath();
      for (let x = 0; x <= w; x += 14) {
        const y =
          baseY +
          Math.sin(x * wave.freq + t * wave.speed * 60 + idx * 1.1) * wave.amp +
          Math.cos(x * wave.freq * 0.65 - t * wave.speed * 35) * (wave.amp * 0.45);
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }

      const grad = ctx.createLinearGradient(0, 0, w, 0);
      grad.addColorStop(0, `rgba(${accentRgb}, 0)`);
      grad.addColorStop(0.25, `rgba(${accentRgb}, ${wave.alpha})`);
      grad.addColorStop(0.55, `rgba(148, 185, 235, ${wave.alpha * 0.9})`);
      grad.addColorStop(0.8, `rgba(${accentRgb}, ${wave.alpha})`);
      grad.addColorStop(1, `rgba(${accentRgb}, 0)`);

      ctx.strokeStyle = grad;
      ctx.lineWidth = wave.width;
      ctx.stroke();
    }

    if (!reduced) {
      t += 0.016;
      requestAnimationFrame(step);
    }
  }

  resize();
  window.addEventListener("resize", resize);
  step();
})();

(async function boot() {
  resetInspector();
  try {
    const res = await fetch("/api/status");
    const info = await res.json();
    apiMeta = info.meta || {};
  } catch {
    apiMeta = {};
  }
})();
