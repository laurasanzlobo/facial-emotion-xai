<div align="center">

# 🎭 Facial Emotion XAI
### *Reconocimiento de Emociones Faciales: Estudio Comparativo de Detectores y Explicabilidad (XAI) basada en Rasgos Anatómicos*

<p>
  <img src="https://img.shields.io/badge/Universidad-UGR%20%7C%20ETSIIT-C8102E?style=for-the-badge&logo=academia&logoColor=white" alt="UGR"/>
  <img src="https://img.shields.io/badge/Asignatura-Visión%20por%20Computador-1F6FEB?style=for-the-badge" alt="VC"/>
  <img src="https://img.shields.io/badge/Curso-2026%2F2027-2EA043?style=for-the-badge" alt="Curso"/>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Google%20Colab-Notebooks-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Colab"/>
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/FastAPI-Demo%20Web-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Deep%20Learning-CNNs%20%26%20XAI-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="DL"/>
  <img src="https://img.shields.io/badge/LaTeX-CVPR%20Template-008080?style=flat-square&logo=latex&logoColor=white" alt="LaTeX"/>
</p>

<p>
  <a href="#-descripción-del-proyecto">Descripción</a> •
  <a href="#-pipeline-del-sistema">Pipeline</a> •
  <a href="#-datasets">Datasets</a> •
  <a href="#-estructura-del-repositorio">Estructura</a> •
  <a href="#-hoja-de-ruta">Roadmap</a> •
  <a href="#-equipo">Equipo</a>
</p>

</div>

---

## 🎯 Descripción del Proyecto

Este proyecto desarrolla y compara distintas arquitecturas de **Deep Learning** para el **reconocimiento automático de emociones faciales** (7 emociones básicas), poniendo el foco en la **Explicabilidad (XAI)**.

> [!IMPORTANT]
> Más allá de maximizar la precisión, el núcleo del trabajo consiste en **abrir la «caja negra»** de las redes neuronales mediante mapas de calor interpretativos y validar empíricamente si los modelos justifican sus predicciones apoyándose en **rasgos anatómicos coherentes** (cejas en enfado, boca/ojos en felicidad o sorpresa, etc.).

### ✨ Objetivos Principales
- 🔍 **Auditoría y limpieza rigurosa de datos (EDA):** detección de duplicados exactos y perceptuales, fugas `train ↔ test`, etiquetas contradictorias, sesgos visuales y desbalanceo de clases.
- 🧠 **Estudio comparativo de detectores:** entrenamiento y evaluación homogénea de múltiples arquitecturas CNN bajo un mismo protocolo (`F1-macro`, `Accuracy`, matriz de confusión).
- 🔥 **Explicabilidad (XAI) anatómica:** generación de mapas de activación (*Grad-CAM* / *Grad-CAM++* / *Saliency*) y contraste con regiones faciales localizadas mediante *landmarks*.
- 🎥 **Extensión interactiva *(opcional)*:** adaptación del modelo ganador para inferencia en vídeo en tiempo real con OpenCV.

---

## ⚙️ Pipeline del Sistema

```mermaid
flowchart LR
    A["📂 Datasets<br/>(FER-2013 & RAF-DB)"] --> B["🔬 EDA & Limpieza<br/>MD5 · dHash · Outliers"]
    B --> C["📍 Detección Facial<br/>& Landmarks"]
    C --> D["🧠 Comparativa CNNs<br/>Train / Val / Test"]
    D --> E["🔥 Mapas XAI<br/>Grad-CAM / Saliency"]
    E --> F["✅ Validación Anatómica<br/>Cejas · Ojos · Boca"]
```

---

## 📊 Datasets

| Dataset | Resolución | Clases | Rol en el Proyecto | Enlace |
| :--- | :---: | :---: | :--- | :---: |
| **FER-2013** | `48×48` (Grises) | 7 emociones | Base principal para auditoría, prototipado y comparativa de modelos | [![Kaggle](https://img.shields.io/badge/Kaggle-FER--2013-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/msambare/fer2013) |
| **RAF-DB** | `100×100` (RGB) | 7 emociones | Validación *cross-dataset* y visualización fina de mapas XAI anatómicos | [![Kaggle](https://img.shields.io/badge/Kaggle-RAF--DB-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset) |

> [!TIP]
> Los datasets no se almacenan en el repositorio. Se descargan directamente en Google Colab o en local mediante `kagglehub`.

---

## 📁 Estructura del Repositorio

```text
facial-emotion-xai/
├── data/
│   └── splits/          # 📊 Particiones ligeras portables (fer2013_splits.csv, rafdb_splits.csv, config)
├── notebooks/           # 📓 Cuadernos de experimentación
├── demo/                # 🖥️ Interfaz web en tiempo real (FastAPI + HTML/CSS/JS)
│   ├── server.py        #    Servidor local y API (/api/analyze, selector de modelos)
│   ├── face_detector.py #    Detección facial y máscaras anatómicas (cejas, ojos, nariz, boca)
│   ├── predictor.py     #    Contrato enchufable para modelos PyTorch + suavizado temporal + XAI
│   ├── static/          #    Frontend (index.html, style.css, app.js)
│   └── requirements.txt #    Dependencias de la demo
├── docs/
│   └── memoria/         # 📄 Memoria científico-técnica en LaTeX (plantilla oficial CVPR, 6-8 págs.)
├── results/
│   ├── figures/         # 📈 Gráficas y mapas de calor exportados para la memoria
│   └── metrics/         # 📋 Tablas comparativas y métricas de evaluación
├── .gitignore
└── README.md
```

<details>
<summary>🖥️ <b>Cómo lanzar la demo web en tiempo real (local)</b></summary>

Desde la raíz del repositorio (`facial-emotion-xai/`):

```bash
python3 -m venv demo/.venv
demo/.venv/bin/pip install -r demo/requirements.txt
demo/.venv/bin/python demo/server.py
```

Abre **`http://127.0.0.1:8000`** en tu navegador. Incluye modo **Cámara en directo** (con botón de *Pausar/Reanudar* y curva de evolución temporal), modo **Analizar imagen**, mapa XAI anatómico y selector de arquitecturas (`Modelo 1`, `Modelo 2`, `Modelo 3`).

</details>

<details>
<summary>🚀 <b>Cómo reproducir los notebooks en Google Colab</b></summary>

1. Abre el notebook deseado dentro de `notebooks/` en **Google Colab**.
2. Para el bloque de **EDA**, utiliza entorno **CPU** (no requiere GPU).
3. Para el **entrenamiento de modelos y XAI**, activa el acelerador de hardware **GPU** (*Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU*).
4. El dataset se descarga automáticamente mediante `kagglehub`:
   ```python
   import kagglehub
   path = kagglehub.dataset_download("msambare/fer2013")
   ```

</details>

---

## 🗺️ Hoja de Ruta

| Fase | Descripción | Estado |
| :---: | :--- | :---: |
| **01** | Estructura del repositorio, plantilla LaTeX y EDAs (`FER-2013` y `RAF-DB`) | ![Completado](https://img.shields.io/badge/Completado-2EA043?style=flat-square) |
| **02** | Preprocesado, *splits* limpios (`train/val/test`), normalización y pipelines PyTorch | ![En progreso](https://img.shields.io/badge/En%20progreso-F59E0B?style=flat-square) |
| **03** | **Entrenamiento y estudio comparativo de arquitecturas CNN** | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |
|  | &nbsp;&nbsp;&nbsp;&nbsp;↳ Modelo 1: CNN propia desde cero | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |
|  | &nbsp;&nbsp;&nbsp;&nbsp;↳ Modelo 2: *Transfer learning* (ResNet / VGG) | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |
|  | &nbsp;&nbsp;&nbsp;&nbsp;↳ Modelo 3: Arquitectura ligera (EfficientNet / MobileNet) | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |
|  | &nbsp;&nbsp;&nbsp;&nbsp;↳ Comparativa final y evaluación *cross-dataset* en `RAF-DB` | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |
| **04** | **Explicabilidad (XAI) y validación basada en rasgos anatómicos** | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |
|  | &nbsp;&nbsp;&nbsp;&nbsp;↳ Validación de *landmarks* faciales (MediaPipe `FaceLandmarker`) y máscaras anatómicas | ![En progreso](https://img.shields.io/badge/En%20progreso-F59E0B?style=flat-square) |
|  | &nbsp;&nbsp;&nbsp;&nbsp;↳ Mapas de calor visuales (Grad-CAM / Grad-CAM++) en aciertos y errores (`FER-2013` y `RAF-DB`) | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |
|  | &nbsp;&nbsp;&nbsp;&nbsp;↳ Medición del foco del modelo por zona facial (% de activación en cejas, ojos, nariz y boca frente al fondo) | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |
|  | &nbsp;&nbsp;&nbsp;&nbsp;↳ Comparativa de interpretabilidad entre arquitecturas y selección de figuras para la memoria | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |
| **—** | Interfaz web en tiempo real (`demo/`) *(falta conectar los modelos finales)* | ![Completado](https://img.shields.io/badge/Completado-2EA043?style=flat-square) |
| **—** | Memoria LaTeX (6–8 páginas) y defensa oral (21–22 de enero de 2027) | ![Pendiente](https://img.shields.io/badge/Pendiente-6B7280?style=flat-square) |

---

## 👥 Equipo

Proyecto desarrollado por estudiantes del **Grado en Ingeniería Informática** de la **Universidad de Granada (ETSIIT)**:

| Integrante | Universidad |
| :--- | :--- |
| **Pablo Álvarez Fernández** | Universidad de Granada |
| **Estrella Muñoz Ortega** | Universidad de Granada |
| **José Pedregosa García** | Universidad de Granada |
| **Ángela Rodríguez Machado** | Universidad de Granada |
| **Laura Sanz Lobo** | Universidad de Granada |

---

<div align="center">
  <sub>Proyecto Final de <b>Visión por Computador</b> — Universidad de Granada (2026/2027)</sub>
</div>
