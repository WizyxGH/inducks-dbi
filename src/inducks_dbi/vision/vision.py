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


def _default_artist_index_path() -> Optional[Path]:
    env_art = os.environ.get("INDUCKS_ARTIST_INDEX_PATH")
    art_path = Path(env_art) if env_art else (_default_models_dir() / "artist_embeddings.npz")
    return art_path if art_path.exists() else None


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

    def detect(self, image: Union[bytes, str, Path], min_score: float = 0.70) -> list[str]:
        from PIL import Image

        if isinstance(image, (bytes, bytearray)):
            im = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            im = Image.open(image).convert("RGB")

        pw, ph = im.size
        # Focus below the top magazine masthead band (y >= 15%)
        work_im = im.crop((0, int(ph * 0.15), pw, ph))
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
            for wf, hf in ((0.35, 0.35), (0.45, 0.45)):
                cw, ch = int(ww * wf), int(wh * hf)
                sx, sy = max(1, cw // 2), max(1, ch // 2)
                for y in range(0, max(1, wh - ch + 1), sy):
                    for x in range(0, max(1, ww - cw + 1), sx):
                        crops.append(work_im.crop((x, y, x + cw, y + ch)))

        found: dict[str, float] = {}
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


def _artwork_crop(im, box=(0.1, 0.3, 0.9, 0.9)):
    """Crops out the magazine logo band and outer margins, matching covers.ARTWORK."""
    w, h = im.size
    return im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))


class CoverEmbeddingIndex:
    """Global DINOv2 cosine-similarity index over Inducks cover scans (What-The-Duck style)."""

    def __init__(self, index_path: Path):
        import numpy as np

        self.np = np
        data = np.load(str(index_path), allow_pickle=True)
        self.embeddings = data["embeddings"]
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

        crop = _artwork_crop(im)
        tensor = self.transform(crop).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model(tensor).cpu().numpy()[0]
        emb = emb / max(float(self.np.linalg.norm(emb)), 1e-8)
        sims = self.np.dot(self.norm_embeddings, emb)

        top_k = self.np.argsort(sims)[::-1][:20]
        best_by_code: dict[str, float] = {}
        for idx in top_k:
            code = str(self.storycodes[idx]).strip()
            score = round(float(sims[idx]), 3)
            if code and score > best_by_code.get(code, 0.0):
                best_by_code[code] = score

        ranked = sorted(((score, code) for code, score in best_by_code.items()), reverse=True)
        if ranked and ranked[0][0] >= min_score and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= min_margin):
            return ranked[0][1], ranked
        return None, ranked


def find_cover_by_embedding(
    image: Union[bytes, str, Path],
    index_path: Optional[Union[str, Path]] = None,
    min_score: float = 0.84,
    min_margin: float = 0.04,
) -> tuple[Optional[str], list[tuple[float, str]]]:
    """Matches a cover image against the global DINOv2 cover index (if built)."""
    idx = Path(index_path) if index_path else _default_cover_index_path()
    if not idx or not idx.exists():
        return None, []
    try:
        key = str(idx)
        index = _COVER_INDEX_CACHE.get(key)
        if index is None:
            index = CoverEmbeddingIndex(idx)
            _COVER_INDEX_CACHE[key] = index
        return index.search(image, min_score=min_score, min_margin=min_margin)
    except Exception:
        return None, []


def build_cover_index(
    query,
    fetch,
    output_path: Union[str, Path],
    limit: int = 20000,
    log=print,
    workers: int = 12,
    batch_size: int = 64,
    resume: bool = True,
) -> int:
    """Builds or resumes ``cover_embeddings.npz`` using overlapped prefetching, batched DINOv2, and checkpoints."""
    from concurrent.futures import ThreadPoolExecutor
    import queue
    import threading
    import time
    import numpy as np
    import torch
    from PIL import Image

    out_path = Path(output_path)
    ckpt_path = out_path.with_suffix(".ckpt.npz")

    embs = []
    codes: list[str] = []
    seen_codes: set[str] = set()
    if resume:
        src_ckpt = ckpt_path if ckpt_path.exists() else (out_path if out_path.exists() else None)
        if src_ckpt is not None:
            try:
                prev = np.load(str(src_ckpt), allow_pickle=True)
                prev_embs = prev["embeddings"].astype(np.float32)
                prev_codes = [str(c) for c in prev["storycodes"].tolist()]
                if len(prev_embs) == len(prev_codes) and len(prev_codes) > 0:
                    embs.append(prev_embs)
                    codes.extend(prev_codes)
                    seen_codes = set(prev_codes)
                    log(f"[cover-index] Reprise depuis {src_ckpt.name} : {len(codes)} couvertures déjà indexées")
            except Exception:
                pass

    sql = (
        "SELECT e.storycode, e.url FROM inducks_entryurl e "
        "JOIN inducks_entry en ON en.entrycode = e.entrycode "
        "WHERE e.sitecode = 'webusers' AND e.pagenumber = '1' AND en.position = 'a' "
        "AND e.storycode IS NOT NULL AND e.storycode <> '' "
        "ORDER BY e.url DESC"
    )
    rows = query(f"{sql} LIMIT ?", (limit,)) if limit and limit > 0 else query(sql)
    rows = [r for r in (rows or []) if str(r[0]) not in seen_codes]
    if not rows:
        if embs and ckpt_path.exists() and not out_path.exists():
            np.savez_compressed(str(out_path), embeddings=np.vstack(embs), storycodes=np.array(codes))
            ckpt_path.unlink(missing_ok=True)
        return len(codes)

    model, transform, device = _get_dinov2()

    def _fetch_one(row):
        from .covers import scan_url

        sc, url_path = row
        url = scan_url(url_path)
        try:
            data = fetch(url)
            if not data:
                return None
            im = Image.open(io.BytesIO(data)).convert("RGB")
            return sc, transform(_artwork_crop(im))
        except Exception:
            return None

    total = len(rows)
    batch_q: queue.Queue = queue.Queue(maxsize=3)
    stop_event = threading.Event()

    def _producer():
        try:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                for i in range(0, total, batch_size):
                    if stop_event.is_set():
                        break
                    chunk = rows[i:i + batch_size]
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
                with torch.inference_mode():
                    out = torch.nn.functional.normalize(model(batch_t.to(device)), p=2, dim=1)
                    embs.append(out.cpu().numpy().astype(np.float32))
                codes.extend(chunk_codes)
                new_since_ckpt += len(chunk_codes)

            if new_since_ckpt >= 2560:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(str(ckpt_path), embeddings=np.vstack(embs), storycodes=np.array(codes))
                new_since_ckpt = 0

            if done == total or batch_idx % 5 == 0:
                dt = max(0.1, time.perf_counter() - t_start)
                rate = done / dt
                eta_min = (total - done) / max(rate, 0.01) / 60.0
                log(f"[cover-index] {done}/{total} ({len(codes)} total | {rate:.1f} img/s | ETA ~{eta_min:.0f} min)")
    finally:
        stop_event.set()
        prod_thread.join(timeout=5.0)

    if not embs:
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), embeddings=np.vstack(embs), storycodes=np.array(codes))
    ckpt_path.unlink(missing_ok=True)
    log(f"[cover-index] Saved {len(codes)} cover embeddings to {out_path}")
    return len(codes)


class ArtistStyleDetector:
    """Predicts probable artist and Inducks origin prefix from a cover/illustration via DINOv2 prototypes."""

    def __init__(self, index_path: Path):
        import numpy as np

        self.np = np
        data = np.load(str(index_path), allow_pickle=True)
        self.prototypes = data["prototypes"]
        raw_artists = data["prototype_artists"].tolist()
        self.artists = json.loads(raw_artists) if isinstance(raw_artists, str) else list(raw_artists)
        p_norms = np.linalg.norm(self.prototypes, axis=1, keepdims=True)
        self.norm_prototypes = self.prototypes / np.maximum(p_norms, 1e-8)

        self.origin_codes: list[str] = []
        self.norm_origin_prototypes = None
        if "origin_prototypes" in data and "origin_codes" in data:
            orig_p = data["origin_prototypes"]
            raw_orig = data["origin_codes"].tolist()
            self.origin_codes = json.loads(raw_orig) if isinstance(raw_orig, str) else list(raw_orig)
            o_norms = np.linalg.norm(orig_p, axis=1, keepdims=True)
            self.norm_origin_prototypes = orig_p / np.maximum(o_norms, 1e-8)

        self.model, self.transform, self.device = _get_dinov2()

    def predict(
        self,
        image: Union[bytes, str, Path],
        top_k: int = 3,
        min_score: float = 0.45,
    ) -> dict:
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

        artists_out: list[tuple[str, float]] = []
        if len(self.norm_prototypes) > 0:
            sims = self.np.dot(self.norm_prototypes, emb)
            for idx in self.np.argsort(sims)[::-1][:top_k]:
                sc = float(sims[idx])
                if sc >= min_score:
                    artists_out.append((str(self.artists[idx]), round(sc, 4)))

        origins_out: list[tuple[str, float]] = []
        if self.norm_origin_prototypes is not None and len(self.norm_origin_prototypes) > 0:
            osims = self.np.dot(self.norm_origin_prototypes, emb)
            for idx in self.np.argsort(osims)[::-1][:2]:
                sc = float(osims[idx])
                if sc >= min_score:
                    origins_out.append((str(self.origin_codes[idx]), round(sc, 4)))

        return {"artists": artists_out, "origins": origins_out}


def detect_cover_artist(
    image: Union[bytes, str, Path],
    index_path: Optional[Union[str, Path]] = None,
    top_k: int = 3,
    min_score: float = 0.45,
) -> dict:
    """Predicts probable (artist, score) and (origin, score) for an unpublished cover/illustration.

    Returns {'artists': [], 'origins': []} gracefully if model/dependencies are unavailable.
    """
    idx = Path(index_path) if index_path else _default_artist_index_path()
    if not idx or not idx.exists():
        return {"artists": [], "origins": []}
    key = f"artist:{idx}"
    try:
        det = _DETECTOR_CACHE.get(key)
        if det is None:
            det = ArtistStyleDetector(idx)
            _DETECTOR_CACHE[key] = det
        return det.predict(image, top_k=top_k, min_score=min_score)
    except Exception:
        return {"artists": [], "origins": []}
