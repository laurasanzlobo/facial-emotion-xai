"""Servidor FastAPI para la demo interactiva de reconocimiento de emociones y XAI anatómica."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from face_detector import FaceAnalyzer, build_anatomical_masks
from predictor import (
    EMOTION_META,
    EMOTIONS,
    PlaceholderEmotionPredictor,
    TemporalSmoother,
    compute_anatomical_attention,
    overlay_heatmap,
)

DEMO_DIR = Path(__file__).resolve().parent
STATIC_DIR = DEMO_DIR / "static"

app = FastAPI(title="Facial Emotion XAI — API")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Instancias compartidas del detector, registro de modelos enchufables y suavizador temporal (8 frames)
analyzer = FaceAnalyzer(padding_ratio=0.15)
MODELS: Dict[str, PlaceholderEmotionPredictor] = {
    "modelo_1": PlaceholderEmotionPredictor(),
    "modelo_2": PlaceholderEmotionPredictor(),
    "modelo_3": PlaceholderEmotionPredictor(),
}
MODEL_LABELS: Dict[str, str] = {
    "modelo_1": "Modelo 1",
    "modelo_2": "Modelo 2",
    "modelo_3": "Modelo 3",
}
smoother = TemporalSmoother(window_size=8)


def _encode_rgb_to_data_url(img_rgb: np.ndarray, quality: int = 88) -> str:
    """Codifica un array RGB a data URL JPEG para incrustar en el frontend sin ficheros temporales."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def get_status() -> Dict[str, object]:
    return {
        "backend": analyzer.backend,
        "models": [{"id": k, "label": v} for k, v in MODEL_LABELS.items()],
        "emotions": EMOTIONS,
        "meta": EMOTION_META,
    }


@app.post("/api/reset")
def reset_smoother() -> Dict[str, str]:
    smoother.reset()
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze_frame(
    file: UploadFile = File(...),
    use_smoother: bool = Form(True),
    model_id: str = Form("modelo_1"),
) -> Dict[str, object]:
    """Analiza un fotograma o imagen subida y devuelve predicción, landmarks normalizados y mapa XAI."""
    t0 = time.perf_counter()
    active_predictor = MODELS.get(model_id, MODELS["modelo_1"])
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen recibida.")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = frame_rgb.shape[:2]

    face = analyzer.detect(frame_rgb)
    if face is None:
        return {
            "face_detected": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    raw_probs = active_predictor.predict(face.crop_rgb)
    probs = smoother.update(raw_probs) if use_smoother else raw_probs
    top_emotion = max(probs, key=probs.get)
    confidence = float(probs[top_emotion])

    # Explicabilidad XAI y reparto porcentual sobre máscaras anatómicas
    heatmap = active_predictor.explain(face.crop_rgb, top_emotion)
    xai_vis = overlay_heatmap(face.crop_rgb, heatmap, alpha=0.48)
    masks = build_anatomical_masks(face)
    attention = compute_anatomical_attention(heatmap, masks)

    # Normalizamos bbox y landmarks a [0, 1] para dibujar en alta resolución sobre el vídeo del navegador
    x1, y1, x2, y2 = face.bbox
    norm_bbox = [x1 / w, y1 / h, x2 / w, y2 / h]
    norm_landmarks: Dict[str, List[List[float]]] = {
        region: [[round(float(px) / w, 4), round(float(py) / h, 4)] for px, py in pts]
        for region, pts in face.landmarks_px.items()
    }

    return {
        "face_detected": True,
        "emotion": top_emotion,
        "confidence": confidence,
        "probabilities": probs,
        "bbox": norm_bbox,
        "landmarks": norm_landmarks,
        "xai_image": _encode_rgb_to_data_url(xai_vis),
        "anatomical_attention": attention,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
