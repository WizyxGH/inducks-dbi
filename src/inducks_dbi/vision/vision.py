"""Vision-based Disney character appearance (xapp) detection for unpublished covers.

Uses YOLOv8 + DINOv2 embeddings (``character_embeddings.npz``) to identify
Inducks character codes on a cover image when the cover is inédit (unknown
storycode). Heavy ML dependencies (torch, ultralytics, numpy) are imported
lazily so environments without them (e.g. lightweight CI) gracefully return [].
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Optional, Union

LIVING_CLASSES = {"person", "bird", "cat", "dog", "teddy bear", "horse", "sheep", "cow", "bear"}
MAJOR_DISNEY_CHARACTERS = {
    "DD", "US", "HDL", "DA", "FE", "GL", "GY", "MM", "GO", "PL",
    "MI", "CL", "HH", "PE", "PB", "PK", "BB", "MDS", "RKD", "LVD",
    "GD", "GU", "Battista", "Lusky", "FZ", "IP", "CAS", "OH", "TR", "RS",
}

_DETECTOR_CACHE: dict[tuple[str, str], object] = {}
_DINOV2_CACHE: dict[str, tuple[object, object, str]] = {}
_COVER_INDEX_CACHE: dict[str, object] = {}


def _get_dinov2(device: Optional[str] = None):
    """Loads and caches (model, transform, device) once per process."""
    import torch
    from torchvision import transforms

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev not in _DINOV2_CACHE:
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
        model.eval().to(dev)
        tfm = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        _DINOV2_CACHE[dev] = (model, tfm, dev)
    return _DINOV2_CACHE[dev]


_DEFAULT_VISION_RELEASE_URL = "https://github.com/WizyxGH/vision/releases/download/models"


def _cache_models_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "archiving-helper" / "models"
    return Path.home() / ".cache" / "inducks-dbi" / "models"


def _default_models_dir() -> Path:
    env_dir = os.environ.get("DISNEY_VISION_MODELS_DIR")
    if env_dir:
        return Path(env_dir)

    candidates: list[Path] = []
    here = Path(__file__).resolve()
    for anc in list(here.parents) + [Path.cwd()] + list(Path.cwd().parents):
        candidates.append(anc / "vision" / "pipeline" / "models")
        candidates.append(anc / "DisneyComicsHub" / "apps" / "vision" / "pipeline" / "models")
        candidates.append(anc / "transcript" / "pipeline" / "models")
        candidates.append(anc / "DisneyComicsHub" / "apps" / "transcript" / "pipeline" / "models")

    # Standard local cache & project locations when installed in site-packages
    candidates.extend([
        _cache_models_dir(),
        Path.home() / ".cache" / "inducks-dbi" / "models",
        Path.home() / "Documents" / "Projets" / "Sites" / "DisneyComicsHub" / "apps" / "vision" / "pipeline" / "models",
        Path.home() / "Documents" / "Projets" / "Sites" / "DisneyComicsHub" / "apps" / "transcript" / "pipeline" / "models",
    ])

    for cand in candidates:
        if cand.exists() and (cand / "character_embeddings.npz").exists():
            return cand
    for cand in candidates:
        if cand.exists():
            return cand
    return _cache_models_dir()


def ensure_vision_model(filename: str) -> Optional[Path]:
    """Return path to a vision model file, downloading from WizyxGH/vision release if absent."""
    local = _default_models_dir() / filename
    if local.exists():
        return local
    cache_path = _cache_models_dir() / filename
    if cache_path.exists():
        return cache_path
    if os.environ.get("DISNEY_VISION_MODELS_DIR") or os.environ.get("INDUCKS_VISION_NO_DOWNLOAD"):
        return None
    base_url = os.environ.get("INDUCKS_VISION_MODELS_BASE_URL", _DEFAULT_VISION_RELEASE_URL).rstrip("/")
    url = f"{base_url}/{filename}"
    try:
        import urllib.request
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        urllib.request.urlretrieve(url, str(tmp_path))
        if tmp_path.exists() and tmp_path.stat().st_size > 1024:
            tmp_path.replace(cache_path)
            return cache_path
        tmp_path.unlink(missing_ok=True)
    except Exception:
        pass
    return None


def _default_cover_index_path() -> Optional[Path]:
    env_cov = os.environ.get("INDUCKS_COVER_INDEX_PATH")
    cov_path = Path(env_cov) if env_cov else (_default_models_dir() / "cover_embeddings.npz")
    return cov_path if cov_path.exists() else None


def _default_story_index_path() -> Optional[Path]:
    env_st = os.environ.get("INDUCKS_STORY_INDEX_PATH")
    st_path = Path(env_st) if env_st else (_default_models_dir() / "story_embeddings.npz")
    return st_path if st_path.exists() else None


def _default_model_paths() -> tuple[Optional[Path], Optional[Path]]:
    """Locates character_embeddings.npz and yolov8n.pt from env, local apps/vision, or WizyxGH/vision release."""
    env_idx = os.environ.get("INDUCKS_VISION_INDEX_PATH")
    env_yolo = os.environ.get("INDUCKS_VISION_YOLO_PATH")

    idx_path = Path(env_idx) if env_idx else ensure_vision_model("character_embeddings.npz")
    yolo_path = Path(env_yolo) if env_yolo else ensure_vision_model("yolov8n.pt")
    return (
        idx_path if idx_path and idx_path.exists() else None,
        yolo_path if yolo_path and yolo_path.exists() else None,
    )


def _build_global_cover_mlp(in_dim: int, num_classes: int, hidden: int = 512):
    """Build the 2-hidden-layer MLP architecture matching global_cover_classifier.pt."""
    import torch.nn as nn

    class _GlobalCoverMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(hidden, hidden // 2),
                nn.LayerNorm(hidden // 2),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(hidden // 2, num_classes),
            )

        def forward(self, x):
            return self.net(x)

    return _GlobalCoverMLP()


def _build_character_mlp(in_dim: int, num_classes: int, hidden: int = 256):
    """Build the 1-hidden-layer MLP architecture matching character_classifier.pt."""
    import torch.nn as nn

    class _CharacterMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(hidden, num_classes),
            )

        def forward(self, x):
            return self.net(x)

    return _CharacterMLP()


class CoverCharacterDetector:
    """Lazy-loaded YOLO + DINOv2 character detector for cover images."""

    def __init__(self, index_path: Path, yolo_model_path: Optional[Path] = None):
        import numpy as np
        import torch

        self.np = np
        self.torch = torch
        self.model, self.transform, self.device = _get_dinov2()

        data = np.load(str(index_path), allow_pickle=True)
        self.embeddings = data["embeddings"]
        raw_meta = data["metadata"].tolist()
        self.metadata = json.loads(raw_meta) if isinstance(raw_meta, str) else list(raw_meta)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.norm_embeddings = self.embeddings / np.maximum(norms, 1e-8)

        self.yolo_model = None
        if yolo_model_path and yolo_model_path.exists():
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(str(yolo_model_path))
            except Exception:
                pass

        self.global_clf = None
        self.global_classes: list[str] = []
        self.local_clf = None
        self.local_classes: list[str] = []
        self._load_classifiers(index_path.parent)

    def _load_classifiers(self, models_dir: Path) -> None:
        """Load optional supervised hybrid classifiers located alongside the index."""
        global_path = models_dir / "global_cover_classifier.pt"
        if global_path.exists():
            try:
                ckpt = self.torch.load(str(global_path), map_location="cpu", weights_only=True)
                net = _build_global_cover_mlp(ckpt["in_dim"], len(ckpt["classes"]), ckpt["hidden"])
                net.load_state_dict(ckpt["state_dict"])
                net.eval()
                self.global_clf = net
                self.global_classes = list(ckpt["classes"])
            except Exception:
                self.global_clf = None

        local_path = models_dir / "character_classifier.pt"
        if local_path.exists():
            try:
                ckpt = self.torch.load(str(local_path), map_location="cpu", weights_only=True)
                net = _build_character_mlp(ckpt["in_dim"], len(ckpt["classes"]), ckpt["hidden"])
                net.load_state_dict(ckpt["state_dict"])
                net.eval()
                self.local_clf = net
                self.local_classes = list(ckpt["classes"])
            except Exception:
                self.local_clf = None

    def _match_crop(self, crop_img, min_score: float = 0.70) -> Optional[tuple[str, float]]:
        tensor = self.transform(crop_img).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            emb = self.model(tensor).cpu().numpy()[0]
        emb = emb / max(float(self.np.linalg.norm(emb)), 1e-8)
        sims = self.np.dot(self.norm_embeddings, emb)

        top_indices = self.np.argsort(sims)[::-1][:10]
        hero_scores: dict[str, float] = {}
        hero_counts: dict[str, int] = {}
        for idx in top_indices:
            sim = float(sims[idx])
            if sim < min_score:
                continue
            code = str(self.metadata[idx].get("hero", "")).strip()
            if not code or code == "--":
                continue
            hero_counts[code] = hero_counts.get(code, 0) + 1
            boosted = sim * (1.03 if code in MAJOR_DISNEY_CHARACTERS else 1.0)
            if boosted > hero_scores.get(code, 0.0):
                hero_scores[code] = boosted

        # Require either top-10 consensus (>=2 hits) or a strong single match to suppress
        # noisy background tiles from the sliding-grid fallback.
        filtered = {
            c: sc for c, sc in hero_scores.items()
            if (c in MAJOR_DISNEY_CHARACTERS and (hero_counts.get(c, 0) >= 2 or sc >= max(min_score + 0.05, 0.77)))
            or (hero_counts.get(c, 0) >= 3 and sc >= max(min_score + 0.06, 0.78))
        }
        if not filtered:
            return None
        best_code = max(filtered, key=filtered.get)
        return best_code, filtered[best_code]

    def _extract_crops(self, work_im, use_fine_grid: bool = False) -> list:
        """Extract YOLO living-entity crops, falling back to a sliding grid when sparse."""
        ww, wh = work_im.size
        crops = []
        if self.yolo_model:
            try:
                results = self.yolo_model(work_im, conf=0.10, verbose=False)
                for r in results:
                    for b in r.boxes:
                        name = self.yolo_model.names[int(b.cls[0])]
                        if name in LIVING_CLASSES:
                            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                            if (x2 - x1) >= 30 and (y2 - y1) >= 30:
                                bw, bh = x2 - x1, y2 - y1
                                crops.append(work_im.crop((
                                    max(0, int(x1 - 0.15 * bw)),
                                    max(0, int(y1 - 0.15 * bh)),
                                    min(ww, int(x2 + 0.15 * bw)),
                                    min(wh, int(y2 + 0.15 * bh)),
                                )))
            except Exception:
                pass

        if len(crops) < 4 and ww >= 200 and wh >= 200:
            if use_fine_grid:
                for frac in (0.45, 0.30):
                    step = frac * 0.65
                    cw, ch = int(ww * frac), int(wh * frac)
                    if cw < 60 or ch < 60:
                        continue
                    y_cur = 0.0
                    while y_cur + frac <= 1.05:
                        y0 = min(int(y_cur * wh), wh - ch)
                        x_cur = 0.0
                        while x_cur + frac <= 1.05:
                            x0 = min(int(x_cur * ww), ww - cw)
                            crops.append(work_im.crop((x0, y0, x0 + cw, y0 + ch)))
                            x_cur += step
                        y_cur += step
            else:
                for wf, hf in ((0.35, 0.35), (0.45, 0.45)):
                    cw, ch = int(ww * wf), int(wh * hf)
                    sx, sy = max(1, cw // 2), max(1, ch // 2)
                    for y in range(0, max(1, wh - ch + 1), sy):
                        for x in range(0, max(1, ww - cw + 1), sx):
                            crops.append(work_im.crop((x, y, x + cw, y + ch)))
        return crops

    def detect(
        self,
        image: Union[bytes, str, Path],
        min_score: float = 0.70,
        global_thresh: float = 0.65,
        local_thresh: float = 0.50,
    ) -> list[str]:
        from PIL import Image
        import torch.nn.functional as F

        if isinstance(image, (bytes, bytearray)):
            im = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            im = Image.open(image).convert("RGB")

        pw, ph = im.size
        # Focus below the top magazine masthead band (y >= 15%)
        work_im = im.crop((0, int(ph * 0.15), pw, ph))

        if self.global_clf is not None or self.local_clf is not None:
            found: dict[str, float] = {}
            if self.global_clf is not None:
                g_tensor = self.transform(im).unsqueeze(0).to(self.device)
                with self.torch.no_grad():
                    g_emb = self.model(g_tensor)
                    g_emb = g_emb / g_emb.norm(dim=1, keepdim=True).clamp(min=1e-8)
                    g_probs = self.torch.sigmoid(self.global_clf(g_emb.cpu()))[0]
                for code, prob in zip(self.global_classes, g_probs.tolist()):
                    if prob >= global_thresh:
                        found[code] = max(found.get(code, 0.0), float(prob))

            if self.local_clf is not None:
                crops = self._extract_crops(work_im, use_fine_grid=True)
                if crops:
                    batch = self.torch.stack([self.transform(c) for c in crops]).to(self.device)
                    with self.torch.no_grad():
                        embs = self.model(batch)
                        embs = embs / embs.norm(dim=1, keepdim=True).clamp(min=1e-8)
                        probs = F.softmax(self.local_clf(embs.cpu()), dim=1)
                        max_p, max_i = probs.max(dim=1)
                    for prob, idx in zip(max_p.tolist(), max_i.tolist()):
                        code = self.local_classes[idx]
                        if code != "__BG__" and prob >= local_thresh:
                            found[code] = max(found.get(code, 0.0), float(prob))

            return sorted(found.keys(), key=lambda c: found[c], reverse=True)

        crops = self._extract_crops(work_im, use_fine_grid=False)
        found = {}
        for crop in crops:
            res = self._match_crop(crop, min_score=min_score)
            if res:
                code, score = res
                if score > found.get(code, 0.0):
                    found[code] = score

        return sorted(found.keys(), key=lambda c: found[c], reverse=True)


def _detect_via_external_python(
    image: Union[bytes, str, Path],
    idx: Path,
    yolo: Optional[Path],
    min_score: float,
) -> list[str]:
    """Run detect_cover_characters in system Python when torch/ultralytics are absent from current .venv."""
    import shutil
    import subprocess
    import sys
    import tempfile

    candidates = [["py", "-3"]] if os.name == "nt" else []
    sys_py = shutil.which("python3") or shutil.which("python")
    if sys_py and Path(sys_py).resolve() != Path(sys.executable).resolve():
        candidates.append([sys_py])
    if not candidates:
        return []

    tmp_file = None
    try:
        if isinstance(image, (bytes, bytearray)):
            tmp_file = tempfile.NamedTemporaryFile(suffix=".img", delete=False)
            tmp_file.write(image)
            tmp_file.close()
            img_arg = tmp_file.name
        else:
            img_arg = str(image)

        src_root = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ)
        env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        code = (
            "import json, sys; "
            "from inducks_dbi.vision.vision import detect_cover_characters; "
            "res = detect_cover_characters(sys.argv[1], index_path=sys.argv[2], "
            "yolo_model_path=(sys.argv[3] or None), min_score=float(sys.argv[4])); "
            "print(json.dumps(res))"
        )
        for cmd in candidates:
            try:
                proc = subprocess.run(
                    [*cmd, "-c", code, img_arg, str(idx), str(yolo or ""), str(min_score)],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=90,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    last_line = proc.stdout.strip().splitlines()[-1]
                    parsed = json.loads(last_line)
                    if isinstance(parsed, list):
                        return [str(x) for x in parsed]
            except Exception:
                continue
    finally:
        if tmp_file is not None:
            try:
                os.unlink(tmp_file.name)
            except OSError:
                pass
    return []


def detect_cover_characters(
    image: Union[bytes, str, Path],
    index_path: Optional[Union[str, Path]] = None,
    yolo_model_path: Optional[Union[str, Path]] = None,
    min_score: float = 0.72,
) -> list[str]:
    """Detects Inducks character codes (xapp) on a cover image.

    Returns an empty list gracefully if vision dependencies or model files are unavailable.
    """
    default_idx, default_yolo = _default_model_paths()
    idx = Path(index_path) if index_path else default_idx
    yolo = Path(yolo_model_path) if yolo_model_path else default_yolo
    if not idx or not idx.exists():
        return []

    key = (str(idx), str(yolo or ""))
    try:
        detector = _DETECTOR_CACHE.get(key)
        if detector is None:
            detector = CoverCharacterDetector(idx, yolo)
            _DETECTOR_CACHE[key] = detector
        return detector.detect(image, min_score=min_score)
    except ImportError:
        return _detect_via_external_python(image, idx, yolo, min_score)
    except Exception:
        return []


def detect_characters_from_archive_story(
    archive,
    start_page: int,
    page_count: int,
    current_hero: str = "",
    min_score: float = 0.78,
) -> tuple[str, list[str], dict]:
    """Detect story characters (`(hero, xapp_list, meta)`) from sampled archive pages."""
    sample_pages = sorted({
        max(1, start_page),
        max(1, start_page + max(0, page_count - 1) // 2),
    })
    counts: dict[str, int] = {}
    for p_num in sample_pages:
        try:
            img_bytes = archive.get_page_bytes(p_num - 1)
        except Exception:
            continue
        for code in detect_cover_characters(img_bytes, min_score=min_score):
            counts[code] = counts.get(code, 0) + 1
    if not counts:
        return current_hero, [], {}
    # For multi-page stories, prefer characters seen or strong on splash; sort by frequency then code
    xapp = sorted(counts.keys(), key=lambda c: (-counts[c], c))
    hero = current_hero or (xapp[0] if len(xapp) == 1 else "")
    return hero, xapp, {"counts": counts}


class CoverEmbeddingIndex:
    """Global DINOv2 cosine-similarity index over Inducks cover or story first-page scans."""

    def __init__(self, index_path: Path):
        import numpy as np

        self.np = np
        data = np.load(str(index_path), allow_pickle=True)
        self.embeddings = data["embeddings"].astype(np.float32)
        self.storycodes = data["storycodes"].tolist()
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.norm_embeddings = self.embeddings / np.maximum(norms, 1e-8)
        self.model, self.transform, self.device = _get_dinov2()

    def search(self, image: Union[bytes, str, Path], min_score: float = 0.84, min_margin: float = 0.04) -> tuple[Optional[str], list[tuple[float, str]]]:
        import torch
        from PIL import Image

        if isinstance(image, (bytes, bytearray)):
            im = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            im = Image.open(image).convert("RGB")

        tensor = self.transform(im).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model(tensor).cpu().numpy()[0]
        emb = emb / max(float(self.np.linalg.norm(emb)), 1e-8)
        sims = self.np.dot(self.norm_embeddings, emb)

        best_by_code: dict[str, float] = {}
        for idx in self.np.argsort(sims)[::-1]:
            code = str(self.storycodes[idx]).strip()
            if not code or code in best_by_code:
                continue
            best_by_code[code] = round(float(sims[idx]), 3)
            if len(best_by_code) >= 10:
                break

        ranked = sorted(((score, code) for code, score in best_by_code.items()), reverse=True)
        if ranked and ranked[0][0] >= min_score and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= min_margin):
            return ranked[0][1], ranked
        return None, ranked

    def embed_images(self, images: list[Union[bytes, str, Path]], batch_size: int = 32):
        """Encode a list of page images into L2-normalized DINOv2 vectors."""
        import torch
        from PIL import Image

        if not images:
            return self.np.zeros((0, self.norm_embeddings.shape[1]), dtype=self.np.float32)

        vecs = []
        for start in range(0, len(images), batch_size):
            batch_imgs = []
            for item in images[start:start + batch_size]:
                if isinstance(item, (bytes, bytearray)):
                    im = Image.open(io.BytesIO(item)).convert("RGB")
                else:
                    im = Image.open(item).convert("RGB")
                batch_imgs.append(self.transform(im))
            tensor = torch.stack(batch_imgs).to(self.device)
            with torch.no_grad():
                emb = self.model(tensor).cpu().numpy().astype(self.np.float32)
            norms = self.np.linalg.norm(emb, axis=1, keepdims=True)
            vecs.append(emb / self.np.maximum(norms, 1e-8))
        return self.np.vstack(vecs)

    def match_expected_stories(
        self,
        pages: list[Union[bytes, str, Path]],
        expected_entries: list[dict],
        min_score: float = 0.76,
    ) -> list[dict]:
        """Align expected issue storycodes against archive pages in monotonic order to detect missing-page shifts."""
        if not pages or not expected_entries:
            return []

        by_code: dict[str, list[int]] = {}
        for idx, code in enumerate(self.storycodes):
            c = str(code).strip()
            if c:
                by_code.setdefault(c, []).append(idx)

        page_vecs = self.embed_images(pages)
        results: list[dict] = []
        min_page_idx = 0

        for entry in expected_entries:
            sc = str(entry.get("storycode") or "").strip()
            exp_page = entry.get("expected_page")
            idxs = by_code.get(sc)
            if not sc or not idxs or min_page_idx >= len(pages):
                results.append({"storycode": sc, "expected_page": exp_page, "detected_page": None, "shift": None, "score": 0.0})
                continue

            sub_emb = self.norm_embeddings[idxs]  # (k, dim)
            sims = page_vecs[min_page_idx:] @ sub_emb.T  # (rem_pages, k)
            per_page = sims.max(axis=1)
            best_rel = int(self.np.argmax(per_page))
            best_score = round(float(per_page[best_rel]), 3)

            if best_score >= min_score:
                det_page = min_page_idx + best_rel + 1
                min_page_idx = min_page_idx + best_rel + 1
                shift = (det_page - exp_page) if isinstance(exp_page, int) else None
                results.append({
                    "storycode": sc,
                    "expected_page": exp_page,
                    "detected_page": det_page,
                    "shift": shift,
                    "score": best_score,
                })
            else:
                results.append({"storycode": sc, "expected_page": exp_page, "detected_page": None, "shift": None, "score": best_score})

        return results


def _get_embedding_index(idx: Optional[Path]) -> Optional[CoverEmbeddingIndex]:
    if not idx or not idx.exists():
        return None
    key = str(idx)
    index = _COVER_INDEX_CACHE.get(key)
    if index is None:
        index = CoverEmbeddingIndex(idx)
        _COVER_INDEX_CACHE[key] = index
    return index  # type: ignore[return-value]


def _find_by_embedding(
    image: Union[bytes, str, Path],
    idx: Optional[Path],
    min_score: float,
    min_margin: float,
) -> tuple[Optional[str], list[tuple[float, str]]]:
    try:
        index = _get_embedding_index(idx)
        if index is None:
            return None, []
        return index.search(image, min_score=min_score, min_margin=min_margin)
    except Exception:
        return None, []


def find_cover_by_embedding(
    image: Union[bytes, str, Path],
    index_path: Optional[Union[str, Path]] = None,
    min_score: float = 0.84,
    min_margin: float = 0.04,
) -> tuple[Optional[str], list[tuple[float, str]]]:
    """Matches a cover image against the global DINOv2 cover index (if built)."""
    idx = Path(index_path) if index_path else _default_cover_index_path()
    return _find_by_embedding(image, idx, min_score, min_margin)


def find_story_by_embedding(
    image: Union[bytes, str, Path],
    index_path: Optional[Union[str, Path]] = None,
    min_score: float = 0.84,
    min_margin: float = 0.04,
) -> tuple[Optional[str], list[tuple[float, str]]]:
    """Matches a story's first page against the global DINOv2 story index (if built)."""
    idx = Path(index_path) if index_path else _default_story_index_path()
    return _find_by_embedding(image, idx, min_score, min_margin)


def align_issue_stories(
    pages: list[Union[bytes, str, Path]],
    expected_entries: list[dict],
    index_path: Optional[Union[str, Path]] = None,
    min_score: float = 0.76,
) -> list[dict]:
    """Aligns expected issue storycodes against archive pages using story_embeddings.npz."""
    idx = Path(index_path) if index_path else _default_story_index_path()
    try:
        index = _get_embedding_index(idx)
        if index is None:
            return []
        return index.match_expected_stories(pages, expected_entries, min_score=min_score)
    except Exception:
        return []


def _build_embedding_index(
    rows: list[tuple[str, str]],
    fetch,
    output_path: Union[str, Path],
    *,
    label: str = "cover-index",
    log=print,
    workers: int = 12,
    batch_size: int = 64,
    resume: bool = True,
    float16: bool = False,
) -> int:
    """Shared streaming builder for cover/story DINOv2 ``.npz`` indexes with checkpoints."""
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    import queue
    import threading
    import time
    import warnings
    import numpy as np
    import torch
    from PIL import Image

    warnings.filterwarnings("ignore", message="Corrupt EXIF data", module=r"PIL\.")

    out_path = Path(output_path)
    ckpt_path = out_path.with_suffix(".ckpt.npz")
    save_dtype = np.float16 if float16 else np.float32

    embs = []
    codes: list[str] = []
    seen_counts: Counter[str] = Counter()
    if resume:
        src_ckpt = ckpt_path if ckpt_path.exists() else (out_path if out_path.exists() else None)
        if src_ckpt is not None:
            try:
                with np.load(str(src_ckpt), allow_pickle=True) as prev:
                    prev_embs = prev["embeddings"].astype(save_dtype)
                    prev_codes = [str(c) for c in prev["storycodes"].tolist()]
                if len(prev_embs) == len(prev_codes) and len(prev_codes) > 0:
                    embs.append(prev_embs)
                    codes.extend(prev_codes)
                    seen_counts = Counter(prev_codes)
                    log(f"[{label}] Reprise depuis {src_ckpt.name} : {len(codes)} entrées déjà indexées")
            except Exception as err:
                log(f"[{label}] WARN: impossible de relire {src_ckpt.name} ({type(err).__name__}: {err})")
                try:
                    src_ckpt.rename(src_ckpt.with_suffix(".bad.npz"))
                except OSError:
                    pass

    pending: list[tuple[str, str]] = []
    for sc, url_path in rows:
        sc_str = str(sc)
        if seen_counts[sc_str] > 0:
            seen_counts[sc_str] -= 1
            continue
        pending.append((sc_str, url_path))

    if not pending:
        if embs and ckpt_path.exists() and not out_path.exists():
            np.savez_compressed(str(out_path), embeddings=np.vstack(embs), storycodes=np.array(codes))
            try:
                ckpt_path.unlink(missing_ok=True)
            except OSError:
                pass
        return len(codes)

    model, transform, device = _get_dinov2()
    if device == "cpu" and batch_size > 32:
        batch_size = 32

    err_samples = 0
    err_lock = threading.Lock()

    def _fetch_one(row):
        nonlocal err_samples
        from .covers import scan_url

        sc, url_path = row
        url = scan_url(url_path)
        for attempt in range(2):
            try:
                data = fetch(url)
                if not data:
                    return None
                with Image.open(io.BytesIO(data)) as raw_im:
                    im = raw_im.convert("RGB")
                del data
                return sc, transform(im)
            except Exception as err:
                if attempt == 0 and any(k in str(err) for k in ("429", "502", "503", "504", "timed out", "Connection")):
                    time.sleep(1.5)
                    continue
                with err_lock:
                    if err_samples < 5:
                        err_samples += 1
                        log(f"[{label}] fetch error ({url_path}): {type(err).__name__}: {err}")
                return None

    total = len(pending)
    batch_q: queue.Queue = queue.Queue(maxsize=3)
    stop_event = threading.Event()

    def _producer():
        try:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                for i in range(0, total, batch_size):
                    if stop_event.is_set():
                        break
                    chunk = pending[i:i + batch_size]
                    futs = [pool.submit(_fetch_one, r) for r in chunk]
                    tensors = []
                    chunk_codes = []
                    for fut in futs:
                        try:
                            res = fut.result(timeout=20.0)
                        except Exception:
                            res = None
                        if res is not None:
                            chunk_codes.append(res[0])
                            tensors.append(res[1])
                    done = min(i + batch_size, total)
                    batch_t = torch.stack(tensors) if tensors else None
                    batch_q.put((done, chunk_codes, batch_t))
        finally:
            batch_q.put(None)

    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()

    t_start = time.perf_counter()
    new_since_ckpt = 0
    batch_idx = 0
    try:
        while True:
            item = batch_q.get()
            if item is None:
                break
            done, chunk_codes, batch_t = item
            batch_idx += 1
            if batch_t is not None:
                # Cap CPU forward micro-batch to avoid attention buffer OOM on long runs
                micro_bs = 16 if str(device) == "cpu" else len(batch_t)
                with torch.inference_mode():
                    for s0 in range(0, len(batch_t), micro_bs):
                        sub = batch_t[s0:s0 + micro_bs].to(device)
                        out = torch.nn.functional.normalize(model(sub), p=2, dim=1)
                        embs.append(out.cpu().numpy().astype(save_dtype))
                        del sub, out
                del batch_t
                codes.extend(chunk_codes)
                new_since_ckpt += len(chunk_codes)

            if new_since_ckpt >= 2560:
                import gc
                out_path.parent.mkdir(parents=True, exist_ok=True)
                merged = np.vstack(embs)
                embs = [merged]
                ckpt_tmp = ckpt_path.with_name(ckpt_path.stem + ".tmp.npz")
                np.savez(str(ckpt_tmp), embeddings=merged, storycodes=np.array(codes))
                os.replace(str(ckpt_tmp), str(ckpt_path))
                del merged
                new_since_ckpt = 0
                gc.collect()

            if done == total or batch_idx % 5 == 0:
                dt = max(0.1, time.perf_counter() - t_start)
                rate = done / dt
                eta_min = (total - done) / max(rate, 0.01) / 60.0
                log(f"[{label}] {done}/{total} ({len(codes)} total | {rate:.1f} img/s | ETA ~{eta_min:.0f} min)")
    finally:
        stop_event.set()
        prod_thread.join(timeout=5.0)

    if not embs:
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), embeddings=np.vstack(embs), storycodes=np.array(codes))
    try:
        ckpt_path.unlink(missing_ok=True)
    except OSError:
        pass
    log(f"[{label}] Saved {len(codes)} embeddings to {out_path}")
    return len(codes)


def _has_sv_kind(query) -> bool:
    try:
        cols = query("PRAGMA table_info(inducks_storyversion)") or []
        return any(str(c[1]).lower() == "kind" for c in cols)
    except Exception:
        return False


def build_cover_index(
    query,
    fetch,
    output_path: Union[str, Path],
    limit: int = 0,
    log=print,
    workers: int = 12,
    batch_size: int = 64,
    resume: bool = True,
) -> int:
    """Builds or resumes ``cover_embeddings.npz`` over all matching Inducks cover scans."""
    has_kind = _has_sv_kind(query)
    if has_kind:
        sql = (
            "SELECT COALESCE(NULLIF(e.storycode, ''), sv.storycode) AS sc, e.url "
            "FROM inducks_entryurl e "
            "JOIN inducks_entry en ON en.entrycode = e.entrycode "
            "LEFT JOIN inducks_storyversion sv ON sv.storyversioncode = en.storyversioncode "
            "WHERE e.sitecode = 'webusers' AND e.pagenumber = '1' "
            "AND (en.position = 'a' OR sv.kind = 'c') "
            "AND COALESCE(NULLIF(e.storycode, ''), sv.storycode, '') <> '' "
            "ORDER BY (en.storyversioncode = COALESCE(NULLIF(e.storycode, ''), sv.storycode)) DESC, e.url DESC"
        )
    else:
        sql = (
            "SELECT e.storycode, e.url FROM inducks_entryurl e "
            "JOIN inducks_entry en ON en.entrycode = e.entrycode "
            "WHERE e.sitecode = 'webusers' AND e.pagenumber = '1' AND en.position = 'a' "
            "AND e.storycode IS NOT NULL AND e.storycode <> '' "
            "ORDER BY (en.storyversioncode = e.storycode) DESC, e.url DESC"
        )
    rows = query(f"{sql} LIMIT ?", (limit,)) if limit and limit > 0 else query(sql)
    all_rows = [(str(sc), url_path) for sc, url_path in (rows or [])]
    return _build_embedding_index(
        all_rows, fetch, output_path,
        label="cover-index", log=log, workers=workers, batch_size=batch_size,
        resume=resume, float16=False,
    )


def build_story_index(
    query,
    fetch,
    output_path: Union[str, Path],
    limit: int = 0,
    max_per_story: int = 0,
    log=print,
    workers: int = 12,
    batch_size: int = 64,
    resume: bool = True,
) -> int:
    """Builds ``story_embeddings.npz`` in float16 (``max_per_story=0`` indexes all matching scans)."""
    has_kind = _has_sv_kind(query)
    kind_filter = "AND sv.kind = 'n' " if has_kind else ""
    sql = (
        "SELECT sv.storycode, e.url, COALESCE(sv.rowsperpage, '') "
        "FROM inducks_entryurl e "
        "JOIN inducks_entry en ON en.entrycode = e.entrycode "
        "JOIN inducks_storyversion sv ON sv.storyversioncode = en.storyversioncode "
        f"WHERE e.sitecode = 'webusers' AND e.pagenumber = '1' AND en.position <> 'a' {kind_filter}"
        "AND sv.storycode IS NOT NULL AND sv.storycode <> '' "
        "ORDER BY (sv.storyversioncode = sv.storycode) DESC, e.url DESC"
    )
    raw = query(sql) or []
    if max_per_story and max_per_story > 0:
        seen_layouts: dict[str, set[str]] = {}
        selected: list[tuple[str, str]] = []
        for sc, url_path, rows_per_page in raw:
            sc_str = str(sc)
            rpp = str(rows_per_page or "")
            layouts = seen_layouts.setdefault(sc_str, set())
            if len(layouts) >= max_per_story or rpp in layouts:
                continue
            layouts.add(rpp)
            selected.append((sc_str, url_path))
            if limit and limit > 0 and len(selected) >= limit:
                break
    else:
        selected = [(str(sc), url_path) for sc, url_path, _ in (raw[:limit] if limit and limit > 0 else raw)]
    return _build_embedding_index(
        selected, fetch, output_path,
        label="story-index", log=log, workers=workers, batch_size=batch_size,
        resume=resume, float16=True,
    )
