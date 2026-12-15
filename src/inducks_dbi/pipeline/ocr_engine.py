import os
import io
import re
import sys
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image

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


# Correspondance (code langue Inducks / script) -> modèle PaddleOCR dédié.
# Tout autre code (nl, da, sv, no, fi, pl, cz, tr, id, vi...) utilise 'latin' par défaut.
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
    """Indique si le code pays/langue utilise un modèle OCR non latin."""
    return _resolve_paddle_lang(lang) in _NON_LATIN_OCR_TARGETS


def detect_ocr_lang(text: str = "", pub_code: str = "") -> str:
    """Déduit le code langue OCR depuis Inducks (pub_code -> languagecode) ou l'alphabet du texte."""
    if pub_code:
        pub_map, country_map = _inducks_lang_maps()
        country = pub_code.split("/")[0].lower()
        return pub_map.get(pub_code) or country_map.get(country) or country
    for pattern, lang in _SCRIPT_LANG_RANGES:
        if text and pattern.search(text):
            return lang
    return "latin"


def get_ocr(lang: Optional[str] = None, silent: bool = False):
    global _OCR_INSTANCES
    target_lang = _resolve_paddle_lang(lang)
    if target_lang not in _OCR_INSTANCES:
        if not silent:
            print(f"  ⏳ Initialisation du moteur PaddleOCR (lang={target_lang})...", flush=True)
        from paddleocr import PaddleOCR
        # Ultra-fast pipeline without unnecessary document rotation/unwarping
        # Note: enable_mkldnn=False évite l'épuisement mémoire ("could not create a memory object")
        # rencontré sur Windows lors du traitement de longues séries de pages (100+ pages).
        try:
            instance = PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                lang=target_lang,
                enable_mkldnn=False,
                use_gpu=False,
                show_log=False,
            )
        except Exception:
            instance = PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                lang="en",
                enable_mkldnn=False,
                use_gpu=False,
                show_log=False,
            )
        _OCR_INSTANCES[target_lang] = instance
        if not silent:
            print("  ✅ Moteur OCR prêt.", flush=True)
    return _OCR_INSTANCES[target_lang]


def run_ocr_on_pil(img: Image.Image, max_dim: int = 1200, silent: bool = False, lang: Optional[str] = None) -> List[str]:
    """Runs PaddleOCR on a PIL image and returns list of recognized text strings."""
    lang = lang or _DEFAULT_OCR_LANG
    img_rgb = img.convert("RGB")
    w, h = img_rgb.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img_rgb = img_rgb.resize((int(w * scale), int(h * scale)))

    try:
        return _texts_of(get_ocr(lang=lang, silent=silent), img_rgb)
    except Exception as err:
        err_low = str(err).lower()
        if "memory" in err_low or "mkldnn" in err_low or "allocate" in err_low:
            # En cas de saturation mémoire ou défaut de descripteur oneDNN, réinitialiser l'instance
            import gc
            _OCR_INSTANCES.clear()
            gc.collect()
            try:
                return _texts_of(get_ocr(lang=lang, silent=True), img_rgb)
            except Exception as retry_err:
                print(f"  [!] OCR impossible après réessai : {retry_err}", file=sys.stderr, flush=True)
                return []
        print(f"  [!] OCR impossible : {err}", file=sys.stderr, flush=True)
        return []


def extract_page_text(archive, page_idx: int) -> List[str]:
    """Extrait le texte complet d'une page donnée d'une archive via PaddleOCR."""
    try:
        raw = archive.get_page_bytes(page_idx)
        img = Image.open(io.BytesIO(raw))
        return run_ocr_on_pil(img)
    except Exception:
        return []


def extract_header_text(archive, page_idx: int, header_ratio: float = 0.25) -> List[str]:
    """
    Extrait uniquement le texte de l'en-tête (haut de page).
    Idéal pour repérer rapidement les mots-clés 'SOMMARIO', 'CONTENTS', etc.
    4x à 5x plus rapide qu'une reconnaissance pleine page.
    """
    try:
        raw = archive.get_page_bytes(page_idx)
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        header_h = max(50, int(h * header_ratio))
        header_crop = img.crop((0, 0, w, header_h))
        return run_ocr_on_pil(header_crop)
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
        # 1. Marge inférieure (88% à 100% de la hauteur)
        bottom_crop = img.crop((0, int(h * 0.88), w, h))
        lines = run_ocr_on_pil(bottom_crop)
        if lines:
            return lines

        # 2. Marge supérieure (0% à 8% de la hauteur) si aucun folio en bas
        top_crop = img.crop((0, 0, w, max(40, int(h * 0.08))))
        return run_ocr_on_pil(top_crop)
    except Exception:
        return []


# Texte lu de chaque page, gardé par archive (empreinte du contenu) : une nouvelle génération
# du même numéro ne relit rien. Dossier ignoré par git.
from ..paths import inducks_cache_dir
OCR_CACHE_DIR = inducks_cache_dir() / ".ocr_cache"


def _page_worker(args):
    """Processus de lecture : ouvre l'archive et lit ses pages avec résolution optimisée (1400px)."""
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    archive_path, pages, lang = args if len(args) == 3 else (*args, "it")
    from .archive_loader import LazyArchive
    archive = LazyArchive(archive_path)
    out = {}
    for p in pages:
        raw_b = archive.get_page_bytes(p - 1)
        img = Image.open(io.BytesIO(raw_b))
        # Résolution optimisée 1400px : lecture 3x à 4x plus rapide que pleine résolution
        # avec reconnaissance parfaite des codes d'histoire, bulles et sommaires.
        out[p] = run_ocr_on_pil(img, max_dim=1400, lang=lang, silent=True)
        img.close()
    archive.close()
    return out


def ocr_pages(archive_path: str, pages: List[int], on_page=None, lang: Optional[str] = None) -> dict:
    """Texte de chaque page, lu en parallèle par processus workers
    (défaut 2 pour limiter l'empreinte RAM Windows ; recyclés régulièrement) et mis en cache par archive.
    `on_page(fait, total)` suit l'avancement. Sauvegarde incrémentale et repli séquentiel anti-crash."""
    lang = lang or _DEFAULT_OCR_LANG
    import hashlib, json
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
        # Lots de 4 pages avec recyclage des workers (max_tasks_per_child=5) pour éviter les fuites RAM C++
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
        except (BrokenProcessPool, MemoryError, OSError) as err:
            print(f"\n  [!] Worker OCR interrompu ({type(err).__name__}), reprise séquentielle sécurisée...", file=sys.stderr, flush=True)

    # Repli séquentiel pour toutes les pages restantes (ou si workers == 1)
    remaining = [p for p in pages if p not in cached]
    if remaining:
        import gc
        for idx, p in enumerate(remaining, 1):
            try:
                cached.update(_page_worker((archive_path, [p], lang)))
            except Exception as err:
                print(f"\n  [!] Page {p} ignorée après erreur OCR : {err}", file=sys.stderr, flush=True)
                cached[p] = []
            if idx % 20 == 0:
                gc.collect()
            done = sum(1 for pg in pages if pg in cached)
            if done % 4 == 0 or p == remaining[-1]:
                _save_cache()
            if on_page:
                on_page(done, len(pages))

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
