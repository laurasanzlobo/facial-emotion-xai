"""Detección facial y extracción de regiones anatómicas (MediaPipe FaceMesh + fallback OpenCV)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Índices oficiales de MediaPipe FaceMesh (468 puntos) agrupados por región anatómica
ANATOMICAL_LANDMARKS: Dict[str, List[int]] = {
    "cejas": [
        70, 63, 105, 66, 107, 55, 65, 52, 53, 46,        # Ceja izquierda
        300, 293, 334, 296, 336, 285, 295, 282, 283, 276  # Ceja derecha
    ],
    "ojos": [
        33, 160, 158, 133, 153, 144, 163, 7, 246, 161,    # Ojo izquierdo
        362, 385, 387, 263, 373, 380, 390, 249, 466, 388  # Ojo derecho
    ],
    "nariz": [1, 2, 4, 5, 6, 19, 94, 168, 195, 197, 98, 327],
    "boca": [
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
        185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    ],
}

# Colores BGR/RGB suaves para dibujar cada región anatómica sobre el vídeo
REGION_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "cejas": (255, 193, 7),
    "ojos": (56, 189, 248),
    "nariz": (167, 139, 250),
    "boca": (244, 114, 182),
}


@dataclass
class FaceDetectionResult:
    """Resultado de detección facial sobre un fotograma RGB."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) en coordenadas del fotograma
    crop_rgb: np.ndarray             # Recorte facial RGB listo para el predictor
    landmarks_px: Dict[str, np.ndarray]  # Puntos (N, 2) en coordenadas del fotograma
    backend: str                     # "mediapipe" o "opencv_haar"


class FaceAnalyzer:
    """Detecta el rostro principal y sus puntos anatómicos en tiempo real."""

    def __init__(self, padding_ratio: float = 0.15, min_detection_confidence: float = 0.5):
        self.padding_ratio = padding_ratio
        self._face_mesh = None
        self._haar = None
        self.backend = "none"

        # Intentamos inicializar MediaPipe FaceMesh primero (más preciso y con landmarks)
        try:
            import mediapipe as mp

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=False,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=0.5,
                )
                self.backend = "mediapipe"
        except Exception:
            self._face_mesh = None

        # Respaldo automático con OpenCV Haar Cascade si MediaPipe no estuviera disponible
        if self._face_mesh is None and hasattr(cv2, "CascadeClassifier"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            haar = cv2.CascadeClassifier(cascade_path)
            if not haar.empty():
                self._haar = haar
                self.backend = "opencv_haar"

    def detect(self, frame_rgb: np.ndarray) -> Optional[FaceDetectionResult]:
        """Localiza el rostro principal en un fotograma RGB y devuelve recorte + landmarks."""
        if frame_rgb is None or frame_rgb.ndim != 3:
            return None

        h, w = frame_rgb.shape[:2]

        if self._face_mesh is not None:
            results = self._face_mesh.process(frame_rgb)
            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark
                all_pts = np.array([[int(p.x * w), int(p.y * h)] for p in lm], dtype=np.int32)

                x_min, y_min = all_pts.min(axis=0)
                x_max, y_max = all_pts.max(axis=0)
                x1, y1, x2, y2 = self._apply_padding(x_min, y_min, x_max, y_max, w, h)

                region_pts = {
                    region: all_pts[idxs]
                    for region, idxs in ANATOMICAL_LANDMARKS.items()
                }
                crop = frame_rgb[y1:y2, x1:x2].copy()
                if crop.size > 0:
                    return FaceDetectionResult(
                        bbox=(x1, y1, x2, y2),
                        crop_rgb=crop,
                        landmarks_px=region_pts,
                        backend="mediapipe",
                    )

        if self._haar is not None:
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            faces = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                x1, y1, x2, y2 = self._apply_padding(fx, fy, fx + fw, fy + fh, w, h)
                crop = frame_rgb[y1:y2, x1:x2].copy()
                if crop.size > 0:
                    return FaceDetectionResult(
                        bbox=(x1, y1, x2, y2),
                        crop_rgb=crop,
                        landmarks_px={},
                        backend="opencv_haar",
                    )

        return None

    def _apply_padding(
        self, x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int
    ) -> Tuple[int, int, int, int]:
        """Añade un margen proporcional alrededor del rostro sin salirse de la imagen."""
        pad_x = int((x2 - x1) * self.padding_ratio)
        pad_y = int((y2 - y1) * self.padding_ratio)
        nx1 = max(0, x1 - pad_x)
        ny1 = max(0, y1 - pad_y)
        nx2 = min(img_w, x2 + pad_x)
        ny2 = min(img_h, y2 + pad_y)
        return nx1, ny1, nx2, ny2

    def close(self) -> None:
        if self._face_mesh is not None:
            self._face_mesh.close()


def draw_face_overlay(
    frame_rgb: np.ndarray,
    face: FaceDetectionResult,
    label_text: str,
    accent_rgb: Tuple[int, int, int],
    show_bbox: bool = True,
    show_landmarks: bool = True,
) -> np.ndarray:
    """Dibuja recuadro facial, etiqueta de emoción y puntos anatómicos sobre una copia del fotograma."""
    canvas = frame_rgb.copy()
    x1, y1, x2, y2 = face.bbox

    if show_bbox:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), accent_rgb, 2)
        # Etiqueta con fondo sólido encima del recuadro
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        y_top = max(0, y1 - th - 14)
        cv2.rectangle(canvas, (x1, y_top), (x1 + tw + 14, y_top + th + 12), accent_rgb, -1)
        cv2.putText(
            canvas,
            label_text,
            (x1 + 7, y_top + th + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )

    if show_landmarks and face.landmarks_px:
        for region, pts in face.landmarks_px.items():
            color = REGION_COLORS_RGB.get(region, (255, 255, 255))
            for px, py in pts:
                cv2.circle(canvas, (int(px), int(py)), 2, color, -1)

    return canvas


def build_anatomical_masks(face: FaceDetectionResult) -> Dict[str, np.ndarray]:
    """Genera máscaras binarias (en coordenadas del recorte facial) para cejas, ojos, nariz y boca."""
    crop_h, crop_w = face.crop_rgb.shape[:2]
    x1, y1, _, _ = face.bbox
    masks: Dict[str, np.ndarray] = {}

    if face.landmarks_px:
        # Construimos envolventes convexas dilatadas alrededor de los landmarks de cada región
        kernel_size = max(5, int(min(crop_h, crop_w) * 0.06) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

        for region, pts in face.landmarks_px.items():
            mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
            rel_pts = pts - np.array([x1, y1], dtype=np.int32)
            rel_pts[:, 0] = np.clip(rel_pts[:, 0], 0, crop_w - 1)
            rel_pts[:, 1] = np.clip(rel_pts[:, 1], 0, crop_h - 1)
            if len(rel_pts) >= 3:
                hull = cv2.convexHull(rel_pts)
                cv2.fillConvexPoly(mask, hull, 1)
                mask = cv2.dilate(mask, kernel, iterations=1)
            masks[region] = mask.astype(bool)
    else:
        # Aproximación geométrica de respaldo si solo se usó Haar (sin landmarks)
        masks["cejas"] = np.zeros((crop_h, crop_w), dtype=bool)
        masks["cejas"][int(crop_h * 0.18):int(crop_h * 0.34), int(crop_w * 0.18):int(crop_w * 0.82)] = True
        masks["ojos"] = np.zeros((crop_h, crop_w), dtype=bool)
        masks["ojos"][int(crop_h * 0.32):int(crop_h * 0.48), int(crop_w * 0.18):int(crop_w * 0.82)] = True
        masks["nariz"] = np.zeros((crop_h, crop_w), dtype=bool)
        masks["nariz"][int(crop_h * 0.45):int(crop_h * 0.66), int(crop_w * 0.36):int(crop_w * 0.64)] = True
        masks["boca"] = np.zeros((crop_h, crop_w), dtype=bool)
        masks["boca"][int(crop_h * 0.66):int(crop_h * 0.88), int(crop_w * 0.25):int(crop_w * 0.75)] = True

    return masks
