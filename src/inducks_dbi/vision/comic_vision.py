"""
comic_vision.py - Détection visuelle par YOLOv8 / PyTorch des bulles de dialogue et zones BD.

Complète l'analyse géométrique (contours + gouttières) de `layout_classifier.py` pour :
- Distinguer à coup sûr un gag BD 1 case / multi-cases (présence de bulles) d'une pure illustration (`i`)
  ou d'un article (`a`).
- Renforcer la détection des pages BD face aux pages rédactionnelles ou publicitaires.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image

_MODEL_CACHE: dict[str, object] = {}
from ..paths import inducks_cache_dir
_CACHE_DIR = inducks_cache_dir() / ".ocr_cache" / "models"


@dataclass
class ComicVisionResult:
    available: bool
    speech_bubbles: int
    comic_texts: int


def _load_bubble_model():
    """Charge (et télécharge une seule fois si nécessaire) le modèle YOLOv8 de bulles BD."""
    if "bubble" in _MODEL_CACHE:
        return _MODEL_CACHE["bubble"]

    if os.environ.get("DBI_DISABLE_YOLO", "").strip() in ("1", "true", "yes"):
        _MODEL_CACHE["bubble"] = None
        return None

    try:
        from ultralytics import YOLO
    except Exception:
        _MODEL_CACHE["bubble"] = None
        return None

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local_pt = _CACHE_DIR / "comic-speech-bubble-detector.pt"
    if not local_pt.exists():
        try:
            from huggingface_hub import hf_hub_download
            dl = hf_hub_download(
                repo_id="ogkalu/comic-speech-bubble-detector-yolov8m",
                filename="comic-speech-bubble-detector.pt",
                local_dir=str(_CACHE_DIR),
            )
            local_pt = Path(dl)
        except Exception:
            _MODEL_CACHE["bubble"] = None
            return None

    try:
        model = YOLO(str(local_pt))
        _MODEL_CACHE["bubble"] = model
        return model
    except Exception:
        _MODEL_CACHE["bubble"] = None
        return None


def detect_comic_bubbles(image_bytes: bytes, conf: float = 0.30) -> ComicVisionResult:
    """Détecte les bulles de dialogue BD sur une image avec YOLOv8 (`available=False` si indisponible)."""
    model = _load_bubble_model()
    if model is None:
        return ComicVisionResult(available=False, speech_bubbles=0, comic_texts=0)

    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        results = model.predict(img, conf=conf, verbose=False)
        if not results:
            return ComicVisionResult(available=True, speech_bubbles=0, comic_texts=0)
        res0 = results[0]
        names = getattr(res0, "names", {}) or {}
        boxes = getattr(res0, "boxes", None)
        bubbles = 0
        texts = 0
        if boxes is not None and len(boxes) > 0:
            for cls_id in boxes.cls.tolist():
                label = str(names.get(int(cls_id), "")).lower()
                if "bubble" in label or "balloon" in label or "speech" in label:
                    bubbles += 1
                else:
                    texts += 1
        return ComicVisionResult(available=True, speech_bubbles=bubbles, comic_texts=texts)
    except Exception:
        return ComicVisionResult(available=False, speech_bubbles=0, comic_texts=0)
