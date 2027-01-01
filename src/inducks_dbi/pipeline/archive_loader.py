import os
import re
import io
import sys
import zipfile
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Point rarfile at the configured UnRAR binary (otherwise it looks for 'unrar' on PATH and fails)
# and use a single shared list of image extensions.
try:
    sys.path.insert(0, str(Path.cwd()))
    from src.core.archive_content import IMAGE_EXTENSIONS, _rarfile  # noqa: E402
except ImportError:
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    def _rarfile():
        import rarfile
        return rarfile

class LazyArchive:
    """
    High-performance lazy comic archive reader.
    Never decompresses 250+ full images into memory up front.
    Only extracts the exact pages needed on demand (Cover, Table of Contents, Splash pages).
    Consumes < 50MB RAM instead of 1.5GB.
    """
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.ext = os.path.splitext(file_path)[1].lower()
        self.page_names: List[str] = []
        self._doc = None
        self._zip = None
        self._rar = None

        if os.path.isdir(file_path):
            files = [f for f in os.listdir(file_path) if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]
            files.sort(key=lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)])
            self.page_names = files
        elif self.ext in [".cbz", ".zip"]:
            self._zip = zipfile.ZipFile(file_path, "r")
            names = [
                n for n in self._zip.namelist()
                if not n.startswith("__MACOSX") and os.path.splitext(n)[1].lower() in IMAGE_EXTENSIONS
            ]
            names.sort(key=lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)])
            self.page_names = names
        elif self.ext in [".cbr", ".rar"]:
            self._rar = _rarfile().RarFile(file_path, "r")
            names = [
                n for n in self._rar.namelist()
                if not n.startswith("__MACOSX") and os.path.splitext(n)[1].lower() in IMAGE_EXTENSIONS
            ]
            names.sort(key=lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)])
            self.page_names = names
        elif self.ext == ".pdf":
            import fitz
            self._doc = fitz.open(file_path)
            self.page_names = [f"page_{i+1:04d}.jpg" for i in range(len(self._doc))]
        else:
            raise ValueError(f"Unsupported archive format: {self.ext}")

    def __len__(self) -> int:
        return len(self.page_names)

    @property
    def total_pages(self) -> int:
        return len(self.page_names)

    def get_page_bytes(self, page_index: int) -> bytes:
        """Extracts and returns raw JPEG/PNG image bytes for a specific 0-based page index."""
        if page_index < 0 or page_index >= len(self.page_names):
            raise IndexError(f"Page index {page_index} out of range (total: {len(self.page_names)})")

        if os.path.isdir(self.file_path):
            with open(os.path.join(self.file_path, self.page_names[page_index]), "rb") as f:
                return f.read()
        elif self._zip:
            return self._zip.read(self.page_names[page_index])
        elif self._rar:
            return self._rar.read(self.page_names[page_index])
        elif self._doc:
            page = self._doc[page_index]
            # Fast path: extract embedded raw image directly (instantaneous ~0.001s vs ~0.3s pixmap render)
            try:
                images = page.get_images(full=True)
                if images:
                    # Select largest embedded image on page (avoids small decorative icons/metadata thumbnails)
                    largest_img = max(
                        (self._doc.extract_image(img[0]) for img in images),
                        key=lambda x: x.get("width", 0) * x.get("height", 0),
                        default=None
                    )
                    if largest_img and "image" in largest_img and largest_img.get("width", 0) >= 300:
                        return largest_img["image"]
            except Exception:
                pass
            pix = page.get_pixmap(dpi=150)
            return pix.tobytes("jpeg")

        raise RuntimeError("Archive source closed or unavailable.")

    def get_page_image(self, page_index: int):
        """Return a PIL.Image for the requested page."""
        from PIL import Image
        b = self.get_page_bytes(page_index)
        return Image.open(io.BytesIO(b)) if b else None

    def detect_double_pages(self) -> List[int]:
        """Retourne les indices (0-based) des planches en double page (ratio largeur/hauteur)."""
        ratios: List[tuple] = []
        for idx in range(len(self)):
            try:
                im = self.get_page_image(idx)
                if im is None:
                    continue
                with im:
                    w, h = im.size
                if w > 0 and h > 0:
                    ratios.append((idx, w / h))
            except Exception:
                continue
        if not ratios:
            return []
        sorted_r = sorted(r for _, r in ratios)
        med = sorted_r[len(sorted_r) // 2]
        min_r = sorted_r[0]
        ref = min_r if (med >= 1.0 and min_r < 0.95 and med >= 1.65 * min_r) else med
        if ref >= 1.0:
            return []
        return [idx for idx, r in ratios if r >= 1.15 and r >= 1.65 * ref]

    def effective_page_count(self) -> int:
        """Nombre de pages Inducks effectif (chaque double page compte pour 2)."""
        return len(self) + len(self.detect_double_pages())


RTL_COUNTRIES = {
    "eg", "sa", "ae", "lb", "kw", "qa", "om", "bh", "jo", "sy", "iq", "ye",
    "ly", "tn", "dz", "ma", "sd", "ps", "jp", "il",
}


def is_rtl_country(country_code: str) -> bool:
    """Vrai pour les pays à lecture de droite à gauche (arabe, hébreu, japonais)."""
    return str(country_code or "").strip().lower().split("/", 1)[0] in RTL_COUNTRIES


def double_page_halves_order(country_code: str) -> tuple[str, str]:
    """Ordre de numérotation des deux moitiés d'une double page : ('right', 'left') en RTL, ('left', 'right') en LTR."""
    return ("right", "left") if is_rtl_country(country_code) else ("left", "right")

    def close(self):
        if self._zip:
            self._zip.close()
        if self._rar:
            self._rar.close()
        if self._doc:
            self._doc.close()

