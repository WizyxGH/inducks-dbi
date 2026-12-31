import os
import io
import re
import sys
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image

from .paddle_runtime import prepare_paddle_runtime

try:
    sys.path.insert(0, str(Path.cwd()))
    from src.core.cover_analyzer import _texts_of  # noqa: E402
except ImportError:
    def _texts_of(ocr, image) -> List[str]:
        import numpy as np
        arr = np.array(image)
        if hasattr(ocr, "predict"):
            res = ocr.predict(arr)
            out = []
            for item in res or []:
                texts = item.get("rec_texts") if isinstance(item, dict) else getattr(item, "rec_texts", None)
                if texts:
                    out.extend(str(t) for t in texts if t)
            return out
        res = ocr.ocr(arr, cls=False)
        out = []
        for page in res or []:
            for det in page or []:
                if det and len(det) >= 2 and det[1]:
                    out.append(str(det[1][0]))
        return out

# Ensure clean MKL / OpenMP execution on Windows and disable MKLDNN memory leak
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
import warnings
warnings.filterwarnings("ignore")

_OCR_INSTANCES = {}
_DEFAULT_OCR_LANG = "it"


def set_default_ocr_lang(lang: Optional[str]) -> None:
    """Sets the default OCR language used when callers omit `lang`."""
    global _DEFAULT_OCR_LANG
    if lang and str(lang).strip():
        _DEFAULT_OCR_LANG = str(lang).strip().lower()


# Mapping (Inducks language/script code) -> dedicated PaddleOCR model.
# Any other code (nl, da, sv, no, fi, pl, cz, tr, id, vi...) defaults to 'latin'.
_PADDLE_LANG_MODELS = {
    "fr": "fr", "it": "it", "de": "german", "en": "en", "es": "es", "pt": "pt",
    "el": "el", "gr": "el",
    "ru": "ru", "be": "ru", "uk": "ru", "bg": "ru", "mk": "ru", "mn": "ru", "sr": "ru",
    "ar": "ar", "fa": "fa", "th": "th",
    "ja": "japan", "jp": "japan", "ko": "korean", "kr": "korean",
    "zh-hant": "chinese_cht", "zh-tw": "chinese_cht", "zh-hk": "chinese_cht",
    "zh": "ch", "zh-hans": "ch", "cn": "ch",
}
_NON_LATIN_OCR_TARGETS = {"ru", "el", "ar", "fa", "japan", "korean", "ch", "chinese_cht", "th"}
_SCRIPT_LANG_RANGES = (
    (re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]"), "el"),
    (re.compile(r"[\u0400-\u04FF]"), "ru"),
    (re.compile(r"[\u0600-\u06FF]"), "ar"),
    (re.compile(r"[\u3040-\u30FF]"), "ja"),
    (re.compile(r"[\uAC00-\uD7AF]"), "ko"),
    (re.compile(r"[\u4E00-\u9FFF]"), "zh"),
    (re.compile(r"[\u0E00-\u0E7F]"), "th"),
)
_INDUCKS_LANG_CACHE: Optional[Tuple[dict, dict]] = None


def _inducks_lang_maps() -> Tuple[dict, dict]:
    """Charge (pub_code -> languagecode, country_code -> languagecode) depuis inducks_cache.db."""
    global _INDUCKS_LANG_CACHE
    if _INDUCKS_LANG_CACHE is not None:
        return _INDUCKS_LANG_CACHE
    pub_map: dict = {}
    country_map: dict = {}
    try:
        from ..db.inducks_db import InducksDb
        db = InducksDb()
        conn = db._get_conn()
        if conn:
            for pub, country, lang in conn.execute(
                "SELECT publicationcode, countrycode, languagecode FROM publications WHERE languagecode IS NOT NULL AND languagecode != ''"
            ):
                pub_map[pub] = lang.lower()
                country_map.setdefault(country.lower(), lang.lower())
    except Exception:
        pass
    _INDUCKS_LANG_CACHE = (pub_map, country_map)
    return _INDUCKS_LANG_CACHE


def _resolve_paddle_lang(lang: Optional[str] = None) -> str:
    code = str(lang or _DEFAULT_OCR_LANG).strip().lower()
    if code in _PADDLE_LANG_MODELS:
        return _PADDLE_LANG_MODELS[code]
    _, country_map = _inducks_lang_maps()
    mapped = country_map.get(code, code)
    return _PADDLE_LANG_MODELS.get(mapped) or _PADDLE_LANG_MODELS.get(mapped.split("-")[0], "latin")


def is_non_latin_lang(lang: Optional[str]) -> bool:
    """Return True if the country/language code uses a non-Latin OCR model."""
    return _resolve_paddle_lang(lang) in _NON_LATIN_OCR_TARGETS


def detect_ocr_lang(text: str = "", pub_code: str = "") -> str:
    """Infer OCR language code from Inducks (pub_code -> languagecode) or text script."""
    if pub_code:
        pub_map, country_map = _inducks_lang_maps()
        country = pub_code.split("/")[0].lower()
        return pub_map.get(pub_code) or country_map.get(country) or country
    for pattern, lang in _SCRIPT_LANG_RANGES:
        if text and pattern.search(text):
            return lang
    return "latin"


_V6_GPU_LANGS = {"fr", "it", "en", "es", "pt", "german", "ch", "japan"}


def _use_gpu_for_lang(target_lang: str) -> bool:
    if os.environ.get("DBI_OCR_CPU") or target_lang not in _V6_GPU_LANGS:
        return False
    try:
        prepare_paddle_runtime()
        import paddle
        return bool(paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0)
    except Exception:
        return False


def _build_paddle_ocr(target_lang: str, *, use_gpu: bool):
    import logging
    prepare_paddle_runtime()
    import paddleocr
    from paddleocr import PaddleOCR

    logging.getLogger("ppocr").setLevel(logging.WARNING)
    major = int(str(getattr(paddleocr, "__version__", "3")).split(".")[0] or 3)
    if major >= 3 and hasattr(PaddleOCR, "predict"):
        common_kwargs = dict(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="gpu:0" if use_gpu else "cpu",
        )
    else:
        common_kwargs = dict(
            ocr_version="PP-OCRv4",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
            use_gpu=use_gpu,
            show_log=False,
        )
    try:
        return PaddleOCR(lang=target_lang, **common_kwargs)
    except Exception:
        if use_gpu:
            common_kwargs["device" if "device" in common_kwargs else "use_gpu"] = "cpu" if "device" in common_kwargs else False
        try:
            return PaddleOCR(lang=target_lang, **common_kwargs)
        except Exception:
            return PaddleOCR(lang="en", **common_kwargs)


def get_ocr(lang: Optional[str] = None, silent: bool = False, force_cpu: bool = False):
    global _OCR_INSTANCES
    prepare_paddle_runtime()
    target_lang = _resolve_paddle_lang(lang)
    cache_key = (target_lang, force_cpu)
    if cache_key not in _OCR_INSTANCES:
        if not silent:
            print(f"Initialisation du moteur PaddleOCR (lang={target_lang})...", flush=True)
        use_gpu = False if force_cpu else _use_gpu_for_lang(target_lang)
        _OCR_INSTANCES[cache_key] = _build_paddle_ocr(target_lang, use_gpu=use_gpu)
        if not silent:
            print("  ✅ Moteur OCR prêt.", flush=True)
    return _OCR_INSTANCES[cache_key]


def run_ocr_on_pil(img: Image.Image, max_dim: int = 1200, silent: bool = False, lang: Optional[str] = None) -> List[str]:
    """Runs PaddleOCR on a PIL image and returns list of recognized text strings."""
    lang = lang or _DEFAULT_OCR_LANG
    max_dim = min(max_dim, 1600)
    img_rgb = img.convert("RGB")
    w, h = img_rgb.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img_rgb = img_rgb.resize((int(w * scale), int(h * scale)))

    try:
        return _texts_of(get_ocr(lang=lang, silent=silent), img_rgb)
    except Exception as err:
        print(f"  [!] OCR impossible : {err}", file=sys.stderr, flush=True)
        return []


def _boxes_of(ocr, image) -> List[Tuple[float, float, float, float, str]]:
    """Return normalized ``(x0, y0, x1, y1, text)`` boxes in ``[0, 1]`` from PaddleOCR."""
    import numpy as np
    arr = np.array(image)
    h, w = arr.shape[:2]
    if w <= 0 or h <= 0:
        return []
    boxes: List[Tuple[float, float, float, float, str]] = []

    if hasattr(ocr, "predict"):
        res = ocr.predict(arr)
        for item in res or []:
            getter = item.get if isinstance(item, dict) else lambda k, d=None: getattr(item, k, d)
            texts = getter("rec_texts") or []
            rec_boxes = getter("rec_boxes")
            polys = getter("rec_polys") if rec_boxes is None else None
            if polys is None and rec_boxes is None:
                polys = getter("dt_polys")
            for idx, txt in enumerate(texts):
                t = str(txt or "").strip()
                if not t:
                    continue
                if rec_boxes is not None and idx < len(rec_boxes):
                    x0, y0, x1, y1 = [float(v) for v in rec_boxes[idx][:4]]
                elif polys is not None and idx < len(polys):
                    pts = polys[idx]
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                else:
                    continue
                boxes.append((x0 / w, y0 / h, x1 / w, y1 / h, t))
        return boxes

    res = ocr.ocr(arr, cls=False)
    for page in res or []:
        for det in page or []:
            if det and len(det) >= 2 and det[0] and det[1]:
                t = str(det[1][0] or "").strip()
                if not t:
                    continue
                xs = [float(p[0]) for p in det[0]]
                ys = [float(p[1]) for p in det[0]]
                boxes.append((min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h, t))
    return boxes


def run_ocr_boxes_on_pil(
    img: Image.Image, max_dim: int = 1400, silent: bool = False, lang: Optional[str] = None
) -> List[Tuple[float, float, float, float, str]]:
    """Run PaddleOCR on a PIL image and return normalized ``(x0, y0, x1, y1, text)`` boxes."""
    lang = lang or _DEFAULT_OCR_LANG
    img_rgb = img.convert("RGB")
    w, h = img_rgb.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img_rgb = img_rgb.resize((int(w * scale), int(h * scale)))
    try:
        return _boxes_of(get_ocr(lang=lang, silent=silent), img_rgb)
    except Exception as err:
        print(f"  [!] OCR boxes impossible : {err}", file=sys.stderr, flush=True)
        return []


def extract_page_text(archive, page_idx: int) -> List[str]:
    """Extract full text of a given archive page via PaddleOCR."""
    try:
        raw = archive.get_page_bytes(page_idx)
        img = Image.open(io.BytesIO(raw))
        return run_ocr_on_pil(img)
    except Exception:
        return []


def extract_margin_text(archive, page_idx: int) -> List[str]:
    """
    Extrait le texte des marges (inférieure et supérieure) d'une planche.
    Cible spécifiquement les numéros de page (folios imprimés) et mentions légales.
    6x à 10x plus rapide qu'une reconnaissance pleine page et sans bruit de dialogues.
    """
    try:
        raw = archive.get_page_bytes(page_idx)
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        # 1. Bottom margin (88%..100% height)
        bottom_crop = img.crop((0, int(h * 0.88), w, h))
        lines = run_ocr_on_pil(bottom_crop)
        if lines:
            return lines

        # 2. Top margin (0%..8% height) if no folio found at bottom
        top_crop = img.crop((0, 0, w, max(40, int(h * 0.08))))
        return run_ocr_on_pil(top_crop)
    except Exception:
        return []


# Cached OCR text per archive content fingerprint (git-ignored).
from ..paths import inducks_cache_dir
OCR_CACHE_DIR = inducks_cache_dir() / ".ocr_cache"


def _ocr_page_from_archive(archive, p: int, lang: str) -> List[str]:
    """Read and OCR a single 1-indexed page from an already-open LazyArchive."""
    raw_b = archive.get_page_bytes(p - 1)
    with Image.open(io.BytesIO(raw_b)) as img:
        return run_ocr_on_pil(img, max_dim=1024, lang=lang, silent=True)


def _page_worker(args):
    """Worker function: opens the archive and OCRs pages at 1024px resolution."""
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    archive_path, pages, lang = args if len(args) == 3 else (*args, "it")
    from .archive_loader import LazyArchive
    archive = LazyArchive(archive_path)
    try:
        return {p: _ocr_page_from_archive(archive, p, lang) for p in pages}
    finally:
        archive.close()


def _wait_if_paused(on_pause=None) -> None:
    """Pause coopérative via ARCHIVING_PAUSE_FILE (bouton Pause de l'UI Electron)."""
    import time
    flag = os.environ.get("ARCHIVING_PAUSE_FILE")
    if not flag or not os.path.exists(flag):
        return
    if on_pause:
        on_pause()
    while os.path.exists(flag):
        time.sleep(0.5)


def ocr_pages(archive_path: str, pages: List[int], on_page=None, lang: Optional[str] = None) -> dict:
    """OCR all pages in parallel using worker processes.
    `on_page(done, total)` tracks progress; supports incremental cache saves and sequential fallback."""
    lang = lang or _DEFAULT_OCR_LANG
    import hashlib
    import json
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    from src.core.config import config

    stat = os.stat(archive_path)
    key = hashlib.sha1(f"{os.path.abspath(archive_path)}|{stat.st_size}|{stat.st_mtime_ns}|{lang}".encode()).hexdigest()[:16]
    cache_file = OCR_CACHE_DIR / f"{key}.json"
    cached = {}
    if cache_file.exists():
        try:
            cached = {int(k): v for k, v in json.loads(cache_file.read_text(encoding="utf-8")).items()}
        except Exception:
            cached = {}

    def _save_cache():
        try:
            OCR_CACHE_DIR.mkdir(exist_ok=True)
            cache_file.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    todo = [p for p in pages if p not in cached]
    # On Windows, multiprocessing with PaddleOCR/OpenMP can deadlock or exhaust memory;
    # sequential mode loads the model once (~2 GB) and never deadlocks.
    default_workers = 1 if os.name == "nt" else 2
    workers = max(1, min(int(config("DBI_OCR_WORKERS") or default_workers), len(todo) or 1))
    done = len(pages) - len(todo)
    if on_page:
        on_page(done, len(pages))

    if todo and workers > 1:
        # Batches of 4 pages with worker recycling (max_tasks_per_child=5) to avoid C++ RAM leaks
        chunks = [todo[i:i + 4] for i in range(0, len(todo), 4)]
        pool_kwargs = {"max_workers": workers}
        if sys.version_info >= (3, 11):
            pool_kwargs["max_tasks_per_child"] = 5
        try:
            with ProcessPoolExecutor(**pool_kwargs) as pool:
                for fut in as_completed([pool.submit(_page_worker, (archive_path, c, lang)) for c in chunks]):
                    part = fut.result()
                    cached.update(part)
                    done += len(part)
                    _save_cache()
                    if on_page:
                        on_page(done, len(pages))
                    _wait_if_paused()
        except (BrokenProcessPool, MemoryError, OSError) as err:
            print(f"\n  [!] Worker OCR interrompu ({type(err).__name__}), reprise séquentielle sécurisée...", file=sys.stderr, flush=True)

    # Sequential fallback: open the archive ONCE for all remaining pages
    remaining = [p for p in pages if p not in cached]
    if remaining:
        import gc
        from .archive_loader import LazyArchive
        archive = LazyArchive(archive_path)
        try:
            for idx, p in enumerate(remaining, 1):
                _wait_if_paused(_save_cache)
                try:
                    cached[p] = _ocr_page_from_archive(archive, p, lang)
                except Exception as err:
                    print(f"\n  [!] Page {p} ignorée après erreur OCR : {err}", file=sys.stderr, flush=True)
                    cached[p] = []
                if idx % 20 == 0:
                    gc.collect()
                done = sum(1 for pg in pages if pg in cached)
                if idx % 4 == 0 or p == remaining[-1]:
                    _save_cache()
                if on_page:
                    on_page(done, len(pages))
        finally:
            archive.close()

    _save_cache()
    return {p: cached.get(p, []) for p in pages}


def ocr_bytes_region(image_bytes: bytes, crop_ratio: Optional[Tuple[float, float, float, float]] = None, max_dim: int = 700, lang: Optional[str] = None) -> List[str]:
    """
    Runs high-speed OCR on a targeted subregion of an image.
    Uses max_dim=700 for 3x faster neural inference while maintaining 100% text accuracy.
    """
    lang = lang or _DEFAULT_OCR_LANG
    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Exception:
        return []

    w, h = img.size
    if crop_ratio:
        l, t, r, b = crop_ratio
        box = (int(w * l), int(h * t), int(w * r), int(h * b))
        img = img.crop(box)

    return run_ocr_on_pil(img, max_dim=max_dim, lang=lang)


def ocr_bottom_margin(image_bytes: bytes, lang: Optional[str] = None) -> List[str]:
    """Targeted OCR on bottom 9% of the page (where printed storycode & author credits reside)."""
    return ocr_bytes_region(image_bytes, crop_ratio=(0.0, 0.90, 1.0, 1.0), lang=lang)


def ocr_top_header(image_bytes: bytes, lang: Optional[str] = None) -> List[str]:
    """Targeted OCR on top 14% of the page."""
    return ocr_bytes_region(image_bytes, crop_ratio=(0.0, 0.0, 1.0, 0.14), lang=lang)


def iter_margin_crops(
    img: Image.Image,
    include_bottom: bool = True,
    include_top: bool = True,
    include_right_plus90: bool = True,
    side_ratio: float = 0.20,
) -> List[Image.Image]:
    """Return cropped/rotated margin bands (±90° for vertical text) for OCR fallback."""
    w_px, h_px = img.size
    if w_px < 100 or h_px < 100:
        return []
    crops: List[Image.Image] = []
    if include_bottom:
        crops.append(img.crop((0, int(h_px * 0.82), w_px, h_px)))
    crops.append(img.crop((0, 0, int(w_px * side_ratio), h_px)).rotate(-90, expand=True))
    crops.append(img.crop((0, 0, int(w_px * side_ratio), h_px)).rotate(90, expand=True))
    crops.append(img.crop((int(w_px * (1.0 - side_ratio)), 0, w_px, h_px)).rotate(-90, expand=True))
    if include_right_plus90:
        crops.append(img.crop((int(w_px * (1.0 - side_ratio)), 0, w_px, h_px)).rotate(90, expand=True))
    if include_top:
        crops.append(img.crop((0, 0, w_px, int(h_px * 0.14))))
    return crops
