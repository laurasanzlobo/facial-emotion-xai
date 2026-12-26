"""Interfaz enchufable de predicción de emociones, suavizado temporal y explicabilidad (XAI)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

# Orden alfabético idéntico al de FER-2013 y al mapeo homologado de RAF-DB
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

EMOTION_META: Dict[str, Dict[str, object]] = {
    "angry": {
        "es": "Enfado",
        "hex": "#B44332",
        "rgb": (180, 67, 50),
        "tint": "#FDF3F1",
        "mensaje": "Tensión detectada: modo calma activado con contraste suave.",
        "foco_anatomico": "cejas",
    },
    "disgust": {
        "es": "Asco",
        "hex": "#5F7A3D",
        "rgb": (95, 122, 61),
        "tint": "#F5F8F1",
        "mensaje": "Rechazo detectado: vista simplificada sin distracciones.",
        "foco_anatomico": "nariz",
    },
    "fear": {
        "es": "Miedo",
        "hex": "#4B5D7A",
        "rgb": (75, 93, 122),
        "tint": "#F2F5F9",
        "mensaje": "Alerta detectada: indicaciones breves y lectura pausada.",
        "foco_anatomico": "ojos",
    },
    "happy": {
        "es": "Felicidad",
        "hex": "#B87518",
        "rgb": (184, 117, 24),
        "tint": "#FCF7EE",
        "mensaje": "Estado positivo detectado: interfaz en tono cálido.",
        "foco_anatomico": "boca",
    },
    "neutral": {
        "es": "Neutral",
        "hex": "#57534E",
        "rgb": (87, 83, 78),
        "tint": "#F7F6F2",
        "mensaje": "Expresión neutra: interfaz estándar equilibrada.",
        "foco_anatomico": "ojos",
    },
    "sad": {
        "es": "Tristeza",
        "hex": "#2E5B88",
        "rgb": (46, 91, 136),
        "tint": "#F1F6FA",
        "mensaje": "Baja energía detectada: tono sereno y lectura cómoda.",
        "foco_anatomico": "ojos",
    },
    "surprise": {
        "es": "Sorpresa",
        "hex": "#9E4758",
        "rgb": (158, 71, 88),
        "tint": "#FAF2F4",
        "mensaje": "Asombro detectado: información principal en primer plano.",
        "foco_anatomico": "boca",
    },
}


class BaseEmotionPredictor(ABC):
    """Contrato común para enchufar cualquier modelo entrenado (.pth / ONNX) en la demo."""

    name: str = "BasePredictor"

    @abstractmethod
    def predict(self, face_rgb: np.ndarray) -> Dict[str, float]:
        """Devuelve un diccionario {emocion: probabilidad} que suma 1.0."""

    @abstractmethod
    def explain(self, face_rgb: np.ndarray, target_emotion: str) -> np.ndarray:
        """Devuelve un mapa de calor XAI normalizado en [0, 1] del mismo tamaño espacial que face_rgb."""


class PlaceholderEmotionPredictor(BaseEmotionPredictor):
    """Predictor provisional para probar toda la interfaz, suavizado temporal y vista XAI.

    Sustituir por `TorchEmotionPredictor(weights_path)` en cuanto esté entrenado el modelo ganador.
    """

    name = "Placeholder (sin modelo entrenado aún)"

    def __init__(self, forced_emotion: Optional[str] = None):
        self.forced_emotion = forced_emotion

    def predict(self, face_rgb: np.ndarray) -> Dict[str, float]:
        if self.forced_emotion in EMOTIONS:
            probs = {e: 0.03 for e in EMOTIONS}
            probs[self.forced_emotion] = 0.82
            return probs

        # Señal suave y estable basada en contraste local del recorte (solo para probar la UI en vivo)
        gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        h, w = gray.shape
        upper = float(gray[: h // 2, :].std())
        lower = float(gray[h // 2 :, :].std())
        bright = float(gray.mean()) / 255.0

        logits = np.array(
            [
                0.8 + 0.015 * upper - 0.01 * lower,          # angry
                0.3 + 0.005 * abs(upper - lower),            # disgust
                0.6 + 0.012 * upper,                         # fear
                1.0 + 0.020 * lower + 0.4 * bright,          # happy
                1.2 - 0.010 * abs(upper - lower),            # neutral
                0.7 + 0.5 * (1.0 - bright),                  # sad
                0.6 + 0.012 * (upper + lower) * 0.5,         # surprise
            ],
            dtype=np.float32,
        )
        exp_l = np.exp(logits - logits.max())
        probs_arr = exp_l / exp_l.sum()
        return {emo: float(p) for emo, p in zip(EMOTIONS, probs_arr)}

    def explain(self, face_rgb: np.ndarray, target_emotion: str) -> np.ndarray:
        """Genera un mapa de calor sintético centrado en la zona anatómica típica para probar el módulo XAI."""
        h, w = face_rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Centros aproximados (y_rel, x_rel) según la región anatómica esperada
        focus_centers = {
            "angry": [(0.30, 0.50)],                        # Entrecejo / cejas
            "disgust": [(0.52, 0.50), (0.34, 0.50)],        # Nariz / ceño
            "fear": [(0.38, 0.35), (0.38, 0.65)],           # Ojos
            "happy": [(0.74, 0.50)],                        # Boca / sonrisa
            "neutral": [(0.40, 0.50)],                      # Centro facial
            "sad": [(0.38, 0.35), (0.38, 0.65), (0.76, 0.50)],
            "surprise": [(0.76, 0.50), (0.34, 0.50)],       # Boca abierta + cejas
        }
        centers = focus_centers.get(target_emotion, [(0.50, 0.50)])
        sigma_y, sigma_x = h * 0.14, w * 0.18

        heatmap = np.zeros((h, w), dtype=np.float32)
        for cy_rel, cx_rel in centers:
            cy, cx = cy_rel * h, cx_rel * w
            heatmap += np.exp(-(((yy - cy) ** 2) / (2 * sigma_y**2) + ((xx - cx) ** 2) / (2 * sigma_x**2)))

        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        return heatmap


class TemporalSmoother:
    """Suaviza las probabilidades de los últimos N fotogramas para evitar parpadeos en tiempo real."""

    def __init__(self, window_size: int = 8):
        self.window_size = max(1, int(window_size))
        self._buffer: Deque[np.ndarray] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self._buffer.clear()

    def update(self, probs: Dict[str, float]) -> Dict[str, float]:
        vec = np.array([probs[e] for e in EMOTIONS], dtype=np.float32)
        self._buffer.append(vec)
        avg = np.mean(np.stack(self._buffer, axis=0), axis=0)
        avg /= max(float(avg.sum()), 1e-8)
        return {e: float(p) for e, p in zip(EMOTIONS, avg)}


def overlay_heatmap(face_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superpone un mapa de calor normalizado [0, 1] sobre el recorte facial RGB."""
    h, w = face_rgb.shape[:2]
    hm_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    hm_uint8 = np.clip(hm_resized * 255.0, 0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(face_rgb, 1.0 - alpha, hm_rgb, alpha, 0.0)
    return blended


def compute_anatomical_attention(
    heatmap: np.ndarray, masks: Dict[str, np.ndarray]
) -> Dict[str, float]:
    """Calcula el porcentaje de energía del mapa XAI que cae en cada región anatómica."""
    hm = np.clip(heatmap.astype(np.float32), 0.0, None)
    total = float(hm.sum())
    if total <= 1e-8:
        return {k: 0.0 for k in list(masks.keys()) + ["resto_fondo"]}

    scores: Dict[str, float] = {}
    union_mask = np.zeros(hm.shape, dtype=bool)
    for region, mask in masks.items():
        if mask.shape != hm.shape:
            mask = cv2.resize(mask.astype(np.uint8), (hm.shape[1], hm.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        scores[region] = round(float(hm[mask].sum()) / total * 100.0, 1)
        union_mask |= mask

    scores["resto_fondo"] = round(float(hm[~union_mask].sum()) / total * 100.0, 1)
    return scores
