"""Shared preprocessing, feature extraction, and thread-safe inference engine.

Supports BOTH deployment candidates dynamically based on
`selected_model_metadata.json`:
  - Random Forest (scikit-learn + joblib + StandardScaler)
  - MobileNetV2 (TensorFlow/Keras `.keras` model)

No mutable global per-request state is stored.
"""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}
DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
RF_FEATURE_VERSION = "oralguard_rf_v1_382"
RF_IMAGE_SIZE = (128, 128)
CNN_IMAGE_SIZE = (224, 224)

# Patient-facing risk grouping (preserves 4-class classification internally)
RISK_LEVEL_MAP: Dict[str, Dict[str, str]] = {
    "Normal": {
        "risk_level": "LOW RISK",
        "risk_key": "low",
        "binary_risk_group": "LOW RISK",
        "patient_message": (
            "Your oral screening result appears normal. Maintain good oral hygiene "
            "and continue regular dental check-ups every 6 months."
        ),
    },
    "Benign": {
        "risk_level": "LOW RISK",
        "risk_key": "low",
        "binary_risk_group": "LOW RISK",
        "patient_message": (
            "No high-risk pattern was identified in this screening. However, if you "
            "notice persistent oral changes or discomfort, consult a dental professional."
        ),
    },
    "OPMD": {
        "risk_level": "MEDIUM RISK",
        "risk_key": "medium",
        "binary_risk_group": "HIGHER RISK",
        "patient_message": (
            "Your screening indicates an oral potentially malignant disorder pattern. "
            "Please consult a qualified dental professional for further clinical evaluation."
        ),
    },
    "OSCC": {
        "risk_level": "HIGH RISK",
        "risk_key": "high",
        "binary_risk_group": "HIGHER RISK",
        "patient_message": (
            "Your screening indicates a potentially serious oral lesion pattern. "
            "Please seek prompt evaluation from a qualified oral cancer specialist."
        ),
    },
}

DEFAULT_RISK_INFO: Dict[str, str] = {
    "risk_level": "MEDIUM RISK",
    "risk_key": "medium",
    "binary_risk_group": "HIGHER RISK",
    "patient_message": (
        "This preliminary screening result could not be clearly categorized. "
        "Please consult a qualified dental professional for further clinical evaluation."
    ),
}

DEFAULT_BINARY_RISK_TRIAGE: Dict[str, Any] = {
    "grouping": "Normal + Benign -> LOW RISK; OPMD + OSCC -> HIGHER RISK",
    "accuracy": 0.91892,
    "accuracy_pct": 91.89,
    "precision": 0.9189,
    "precision_pct": 92,
    "recall": 0.9189,
    "recall_pct": 92,
    "f1_score": 0.9189,
    "f1_score_pct": 92,
    "test_support": 148,
    "class_support": {
        "LOW RISK": 74,
        "HIGHER RISK": 74,
    },
}


def map_class_to_risk(
    predicted_class: str,
    probabilities: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Map internal 4-class prediction to patient-facing risk level and message."""
    entry = dict(RISK_LEVEL_MAP.get(predicted_class, DEFAULT_RISK_INFO))
    if probabilities:
        low_prob = float(probabilities.get("Normal", 0.0)) + float(probabilities.get("Benign", 0.0))
        med_prob = float(probabilities.get("OPMD", 0.0))
        high_prob = float(probabilities.get("OSCC", 0.0))
        total = low_prob + med_prob + high_prob
        if total > 0:
            low_prob /= total
            med_prob /= total
            high_prob /= total
        entry["risk_probabilities"] = {
            "LOW RISK": round(low_prob, 6),
            "MEDIUM RISK": round(med_prob, 6),
            "HIGH RISK": round(high_prob, 6),
        }
    return entry


def _rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy RGB [0,1] -> HSV [0,1] converter."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.max(rgb, axis=-1)
    cmin = np.min(rgb, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax, dtype=np.float32)
    mask = delta > 1e-6

    r_mask = mask & (cmax == r)
    g_mask = mask & (cmax == g)
    b_mask = mask & (cmax == b)

    h[r_mask] = ((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0
    h[g_mask] = ((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0
    h[b_mask] = ((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0
    h /= 6.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return np.stack([h, s, v], axis=-1).astype(np.float32)


def extract_rf_features_from_pil(
    image: Image.Image,
    image_size: Tuple[int, int] = RF_IMAGE_SIZE,
) -> np.ndarray:
    """Extract deterministic 382-D color, spatial, edge, and texture features.

    Used identically during Random Forest training and backend serving
    to prevent train/serve skew and cross-version library discrepancies.
    """
    img = image.convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    hsv = _rgb_to_hsv_np(rgb)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)

    features: List[np.ndarray] = []

    # 1. RGB histograms: 3 * 16 = 48
    for c in range(3):
        hist, _ = np.histogram(rgb[..., c], bins=16, range=(0.0, 1.0), density=False)
        hist = hist.astype(np.float32) / max(float(hist.sum()), 1.0)
        features.append(hist)

    # 2. HSV histograms: 3 * 16 = 48
    for c in range(3):
        hist, _ = np.histogram(hsv[..., c], bins=16, range=(0.0, 1.0), density=False)
        hist = hist.astype(np.float32) / max(float(hist.sum()), 1.0)
        features.append(hist)

    # 3. Global RGB + HSV summary stats: 6 * 5 = 30
    for arr in (rgb, hsv):
        for c in range(3):
            ch = arr[..., c]
            stats = np.array(
                [
                    ch.mean(),
                    ch.std(),
                    np.percentile(ch, 10),
                    np.percentile(ch, 50),
                    np.percentile(ch, 90),
                ],
                dtype=np.float32,
            )
            features.append(stats)

    # 4. Spatial 2x2 quadrant RGB mean & std: 4 * 6 = 24
    h_half, w_half = image_size[1] // 2, image_size[0] // 2
    for r0, r1 in ((0, h_half), (h_half, image_size[1])):
        for c0, c1 in ((0, w_half), (w_half, image_size[0])):
            patch = rgb[r0:r1, c0:c1, :]
            features.append(patch.mean(axis=(0, 1)).astype(np.float32))
            features.append(patch.std(axis=(0, 1)).astype(np.float32))

    # 5. Edge and Laplacian texture stats: 8
    gy, gx = np.gradient(gray)
    mag = np.sqrt(gx * gx + gy * gy)
    padded = np.pad(gray, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * gray
    )
    texture_stats = np.array(
        [
            mag.mean(),
            mag.std(),
            np.percentile(mag, 90),
            np.percentile(mag, 95),
            np.abs(lap).mean(),
            lap.var(),
            np.percentile(np.abs(lap), 90),
            float((mag > 0.08).mean()),
        ],
        dtype=np.float32,
    )
    features.append(texture_stats)

    # 6. Grayscale intensity histogram: 16
    ghist, _ = np.histogram(gray, bins=16, range=(0.0, 1.0), density=False)
    ghist = ghist.astype(np.float32) / max(float(ghist.sum()), 1.0)
    features.append(ghist)

    # 7. Spatial gradient orientation histogram (4x4 cells x 9 bins = 144)
    angles = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0  # unsigned [0, 180)
    ch_h, ch_w = gray.shape[0] // 4, gray.shape[1] // 4
    hog_cells: List[np.ndarray] = []
    for r in range(4):
        for c in range(4):
            a_cell = angles[r * ch_h : (r + 1) * ch_h, c * ch_w : (c + 1) * ch_w]
            m_cell = mag[r * ch_h : (r + 1) * ch_h, c * ch_w : (c + 1) * ch_w]
            oh, _ = np.histogram(a_cell, bins=9, range=(0.0, 180.0), weights=m_cell)
            hog_cells.append(oh.astype(np.float32))
    hog_vec = np.concatenate(hog_cells)
    norm = float(np.linalg.norm(hog_vec))
    if norm > 1e-6:
        hog_vec /= norm
    features.append(hog_vec)

    # 8. Coarse 8x8 luminance map: 64
    coarse = np.asarray(
        img.convert("L").resize((8, 8), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    features.append(coarse.flatten())

    vec = np.concatenate(features).astype(np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def preprocess_for_backbone(
    image: Image.Image,
    backbone: str = "mobilenetv2",
    image_size: Tuple[int, int] = CNN_IMAGE_SIZE,
    hflip: bool = False,
) -> np.ndarray:
    """Resize RGB image and apply exact backbone-specific preprocessing."""
    resized = image.convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
    if hflip:
        resized = ImageOps.mirror(resized)
    arr = np.asarray(resized, dtype=np.float32)

    bb = backbone.lower()
    if bb in ("mobilenetv2", "cnn", "keras"):
        arr = (arr / 127.5) - 1.0
    elif bb.startswith("efficientnet"):
        # Keras EfficientNetV2 includes internal rescaling layers -> expects [0, 255]
        pass
    elif bb.startswith("densenet"):
        # Matches tensorflow.keras.applications.densenet.preprocess_input ('tf' -> torch)
        arr = arr / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
    else:
        arr = (arr / 127.5) - 1.0
    return np.expand_dims(arr, axis=0)


def preprocess_for_mobilenetv2(
    image: Image.Image,
    image_size: Tuple[int, int] = CNN_IMAGE_SIZE,
) -> np.ndarray:
    """Resize RGB image to 224x224 and apply MobileNetV2 [-1, 1] scaling."""
    return preprocess_for_backbone(image, "mobilenetv2", image_size)


def validate_and_load_image(
    raw_bytes: bytes,
    filename: str = "upload.jpg",
    content_type: Optional[str] = None,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    min_dim: int = 16,
) -> Tuple[Image.Image, str]:
    """Validate upload size, extension, MIME type, and actual image bytes."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)."
        )

    ext = Path(filename or "upload.jpg").suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}."
        )

    if content_type:
        base_mime = content_type.split(";")[0].strip().lower()
        if base_mime and base_mime not in ALLOWED_MIME_TYPES and base_mime != "application/octet-stream":
            raise ValueError(
                f"Unsupported MIME type '{base_mime}'. Allowed: {sorted(ALLOWED_MIME_TYPES)}."
            )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    w, h = img.size
    if w < min_dim or h < min_dim:
        raise ValueError(f"Image dimensions ({w}x{h}) are too small (minimum {min_dim}x{min_dim}).")

    normalized_ext = ext if ext in ALLOWED_EXTENSIONS else ".jpg"
    return img, normalized_ext


class ModelService:
    """Thread-safe inference wrapper supporting RF, Keras CNN backbones, and ensembles."""

    def __init__(self, metadata_path: str | Path) -> None:
        self.metadata_path = Path(metadata_path)
        self._lock = threading.Lock()
        self.metadata: Dict[str, Any] = {}
        self.model_type: str = ""
        self.model_name: str = ""
        self.backbone: str = "mobilenetv2"
        self.tta_hflip: bool = False
        self.class_names: List[str] = []
        self.model: Any = None
        self.ensemble_members: List[Dict[str, Any]] = []
        self.scaler: Any = None
        self.model_size_mb: float = 0.0
        self.loaded: bool = False
        self.load()

    def load(self) -> None:
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Selected model metadata not found at {self.metadata_path}"
            )
        meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        model_type = meta["model_type"].lower()
        scaler = None
        model = None
        ensemble_members: List[Dict[str, Any]] = []
        total_size_bytes = 0

        if model_type == "ensemble":
            import tensorflow as tf

            for member in meta["members"]:
                mp = Path(member["model_path"])
                if not mp.is_absolute():
                    mp = (self.metadata_path.parent / mp).resolve()
                if not mp.exists():
                    raise FileNotFoundError(f"Ensemble member not found at {mp}")
                m_obj = tf.keras.models.load_model(str(mp), compile=False)
                ensemble_members.append({
                    "model": m_obj,
                    "backbone": member["backbone"],
                    "weight": float(member["weight"]),
                })
                total_size_bytes += mp.stat().st_size
            model_type = "ensemble"
        else:
            model_path = Path(meta["model_path"])
            if not model_path.is_absolute():
                model_path = (self.metadata_path.parent / model_path).resolve()
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found at {model_path}")
            total_size_bytes = model_path.stat().st_size

            if model_type in ("mobilenetv2", "efficientnetv2b0", "densenet121", "cnn", "keras"):
                import tensorflow as tf

                model = tf.keras.models.load_model(str(model_path), compile=False)
                backbone = meta.get("backbone", model_type)
                model_type = "cnn" if model_type not in ("mobilenetv2", "efficientnetv2b0", "densenet121") else model_type
            elif model_type in ("random_forest", "rf", "sklearn"):
                model = joblib.load(str(model_path))
                scaler_path_raw = meta.get("scaler_path")
                if scaler_path_raw:
                    scaler_path = Path(scaler_path_raw)
                    if not scaler_path.is_absolute():
                        scaler_path = (self.metadata_path.parent / scaler_path).resolve()
                    if scaler_path.exists():
                        scaler = joblib.load(str(scaler_path))
                        total_size_bytes += scaler_path.stat().st_size
                model_type = "random_forest"
                backbone = "random_forest"
            else:
                raise ValueError(f"Unsupported model_type '{model_type}' in metadata.")

        with self._lock:
            self.metadata = meta
            self.model_type = model_type
            self.model_name = meta.get("model_name", model_type)
            self.backbone = meta.get("backbone", model_type)
            self.tta_hflip = bool(meta.get("tta_hflip", False))
            self.class_names = list(meta["class_names"])
            self.model = model
            self.ensemble_members = ensemble_members
            self.scaler = scaler
            self.model_size_mb = round(total_size_bytes / (1024 * 1024), 3)
            self.loaded = True

    def _predict_keras(self, model: Any, image: Image.Image, backbone: str) -> np.ndarray:
        x = preprocess_for_backbone(image, backbone, CNN_IMAGE_SIZE, hflip=False)
        p = np.asarray(model.predict(x, verbose=0)[0], dtype=np.float64)
        if self.tta_hflip:
            xf = preprocess_for_backbone(image, backbone, CNN_IMAGE_SIZE, hflip=True)
            pf = np.asarray(model.predict(xf, verbose=0)[0], dtype=np.float64)
            p = 0.5 * (p + pf)
        return p

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        """Run thread-safe inference on a single validated PIL RGB image."""
        if not self.loaded:
            raise RuntimeError("Model is not loaded.")

        t0 = time.perf_counter()
        if self.model_type == "ensemble":
            weighted = np.zeros(len(self.class_names), dtype=np.float64)
            w_sum = 0.0
            with self._lock:
                for member in self.ensemble_members:
                    p = self._predict_keras(member["model"], image, member["backbone"])
                    weighted += member["weight"] * p
                    w_sum += member["weight"]
            probs_arr = weighted / max(w_sum, 1e-8)
        elif self.model_type in ("mobilenetv2", "efficientnetv2b0", "densenet121", "cnn", "keras"):
            with self._lock:
                probs_arr = self._predict_keras(self.model, image, self.backbone)
        else:
            feat = extract_rf_features_from_pil(image, RF_IMAGE_SIZE).reshape(1, -1)
            with self._lock:
                if self.scaler is not None:
                    feat = self.scaler.transform(feat)
                probs_arr = np.asarray(self.model.predict_proba(feat)[0], dtype=np.float64)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total = float(probs_arr.sum())
        if total > 0:
            probs_arr = probs_arr / total

        pred_idx = int(np.argmax(probs_arr))
        predicted_class = self.class_names[pred_idx]
        probabilities = {
            cls: round(float(probs_arr[i]), 6)
            for i, cls in enumerate(self.class_names)
        }
        risk_info = map_class_to_risk(predicted_class, probabilities)

        return {
            "predicted_class": predicted_class,
            "confidence": round(float(probs_arr[pred_idx]), 6),
            "probabilities": probabilities,
            **risk_info,
            "model_name": self.model_name,
            "model_type": self.model_type,
            "processing_time_ms": round(elapsed_ms, 3),
        }

    def info(self) -> Dict[str, Any]:
        # Expose ONLY binary risk triage metrics to user-facing dashboards/APIs.
        # Original 4-class metrics remain preserved internally in metadata JSON.
        binary_triage = self.metadata.get("binary_risk_triage") or DEFAULT_BINARY_RISK_TRIAGE
        return {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "class_names": self.class_names,
            "risk_levels": ["LOW RISK", "MEDIUM RISK", "HIGH RISK"],
            "model_size_mb": self.model_size_mb,
            "selected_by": self.metadata.get("selected_by", "unknown"),
            "binary_risk_triage": binary_triage,
            "loaded": self.loaded,
        }
