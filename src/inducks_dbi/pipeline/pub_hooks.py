"""
pub_hooks.py - Spécialisations éditoriales par publication (ex: it/TL).

Isole du pipeline générique de `generator.py` les règles propres à certains magazines :
- Illustration fixe de page 2 (`IC <pub> <num>D`)
- Gag récurrent de page 3 (« Che aria tira... »)
- Crayonné de couverture (« Prima della copertina »)
- Éditorial de début de numéro
- Gag de dernière page BD (`Topolino` p. 162)
"""

from __future__ import annotations

import io
import re
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image

from .disney_filter import _AD_PROMO_RE
from ..db.inducks_db import InducksDb
from ..models import DbiEntry
from .ocr_engine import ocr_bytes_region, ocr_top_header, run_ocr_on_pil

_SKETCH_RE = re.compile(
    r"prima\s*della\s*copertina|bozzetto(?:\s*di|\s*della)?\s*copertina|crayonn[eé](?:\s*de\s*(?:la\s*)?)?couverture",
    re.I,
)
_SKETCH_AUTHOR_RE = re.compile(r"(?:di|par|by)\s+([A-Za-z\s]+?)(?:$|\n|\s+topolino|\s+disney)", re.I)
_EDITORIAL_RE = re.compile(r"\b(?:di\s+Alex\s+Bertani|editoriale|mot\s+du\s+r[ée]dacteur)\b", re.I)
_EDITORIAL_AUTHOR_RE = re.compile(r"\bdi\s+([A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+)+)")


def add_p2_illustration(
    archive,
    db: InducksDb,
    short_pub: str,
    issue_num: str,
    total_pages: int,
    add_entry: Callable[[DbiEntry, int], None],
) -> None:
    """Add the fixed page-2 illustration on Topolino (excluding ads)."""
    if short_pub != "TL" or total_pages < 4:
        return
    p2_bytes = archive.get_page_bytes(1)
    p2_ocr = " ".join(ocr_bytes_region(p2_bytes, max_dim=800)).lower()
    if _AD_PROMO_RE.search(p2_ocr):
        return
    p2_code = f"IC {short_pub} {issue_num}D"
    det_p2 = db.get_story_details(p2_code, target_pages=1)
    add_entry(
        DbiEntry(
            entry_code=f"{short_pub} {issue_num}p002",
            story_code=det_p2.get("storycode") or p2_code,
            pages=1,
            layout="i",
            plot=det_p2.get("plot", ""),
            writ=det_p2.get("writ", ""),
            art=det_p2.get("art", ""),
            ink=det_p2.get("ink", ""),
            hero=det_p2.get("hero", ""),
            title=det_p2.get("title", ""),
            tags={"xref": f"I {short_pub} {issue_num}-1P(illustration),IC {short_pub} {issue_num}(same idea)"},
        ),
        2,
    )


def add_p3_gag(
    archive,
    db: InducksDb,
    short_pub: str,
    issue_num: str,
    total_pages: int,
    detect_gag_chars: Callable[..., List[str]],
    add_entry: Callable[[DbiEntry, int], None],
) -> None:
    """Detect the recurring page-3 gag on Topolino ('Che aria tira...')."""
    if short_pub != "TL" or total_pages < 3:
        return
    p3_bytes = archive.get_page_bytes(2)
    p3_top = ocr_top_header(p3_bytes)
    top_str = " ".join(p3_top).lower()
    if "che aria tira" not in top_str and "aria tira" not in top_str:
        return

    city = "Topolinia" if "topolinia" in top_str else "Paperopoli"
    default_title = f"Che aria tira a... {city}"
    gag_code = f"I {short_pub} {issue_num}-00"
    det = db.get_story_details(gag_code, target_pages=1, title=default_title)
    tmpl = det if (det.get("plot") or det.get("writ")) else (db.find_latest_story_template("Che aria tira", target_pages=1) or {})

    xapp_val = det.get("xapp", "")
    if not xapp_val:
        p3_img = Image.open(io.BytesIO(p3_bytes))
        p3_full_lines = run_ocr_on_pil(p3_img, max_dim=1400, silent=True)
        xapp_val = ",".join(detect_gag_chars(p3_full_lines, city, db=db))

    rows_pg = tmpl.get("rowsperpage") or 0
    layout_val = "1a" if tmpl.get("kind") == "a" or rows_pg <= 1 else str(rows_pg)
    add_entry(
        DbiEntry(
            entry_code=f"{short_pub} {issue_num}p003",
            story_code=det.get("storycode") or gag_code,
            pages=1,
            layout=layout_val,
            plot=tmpl.get("plot") or "SZi",
            writ=tmpl.get("writ") or "SZi",
            art=tmpl.get("art") or "",
            ink=tmpl.get("ink") or "",
            title=det.get("title") or default_title,
            tags={"xapp": xapp_val} if xapp_val else {},
        ),
        3,
    )


def detect_cover_sketch(
    page_lines: Dict[int, List[str]],
    total_pages: int,
    pub_code: str,
    short_pub: str,
    issue_code: str,
    cover_story_code: str,
    c_art: str,
    c_hero: str,
    db: InducksDb,
    add_entry: Callable[[DbiEntry, int], None],
    log_progress: Callable[[str], None],
) -> Tuple[Optional[int], str]:
    """Detect cover sketch/bozzetto (pages 4..8) and return (page, c_art)."""
    for p_chk in range(4, min(9, total_pages + 1)):
        p_txt = " ".join(page_lines.get(p_chk, []))
        if not _SKETCH_RE.search(p_txt):
            continue
        m_art = _SKETCH_AUTHOR_RE.search(p_txt)
        sketch_art = c_art
        if m_art:
            res = db.resolve_person(m_art.group(1).strip())
            if res and res[0]:
                sketch_art = res[0]
                if not c_art:
                    c_art = sketch_art

        sc_code = cover_story_code or f"{db.cover_code_prefix(pub_code)} {issue_code}"
        add_entry(
            DbiEntry(
                entry_code=f"{issue_code}p{p_chk:03d}",
                story_code=sc_code,
                pages=1,
                layout="i",
                art=sketch_art or "AFr",
                hero=c_hero or ("MM" if short_pub == "TL" else ""),
                title="",
                tags={"changes": "pencil layout"},
            ),
            p_chk,
        )
        log_progress(f"[*] p.{p_chk} : crayonné de couverture détecté ({sc_code}) par {sketch_art or '?'}")
        return p_chk, c_art
    return None, c_art


def detect_editorial(
    page_lines: Dict[int, List[str]],
    total_pages: int,
    pub_code: str,
    short_pub: str,
    issue_code: str,
    db: InducksDb,
    add_entry: Callable[[DbiEntry, int], None],
    log_progress: Callable[[str], None],
) -> Optional[int]:
    """Detect editorial page (pages 4..6) and return its page number."""
    for p_chk in range(4, min(7, total_pages + 1)):
        p_txt = " ".join(page_lines.get(p_chk, []))
        if not _EDITORIAL_RE.search(p_txt):
            continue
        ed_writer = "Alex Bertani" if short_pub == "TL" else ""
        m_ed_auth = _EDITORIAL_AUTHOR_RE.search(p_txt)
        if m_ed_auth:
            res_auth = db.resolve_person(m_ed_auth.group(1).strip())
            if res_auth:
                ed_writer = res_auth[1]
        letter = chr(ord("A") + 2)
        ed_sc = f"Q{pub_code.split('/')[0]}/{issue_code}{letter}"
        add_entry(
            DbiEntry(
                entry_code=f"{issue_code}p{p_chk:03d}",
                story_code=ed_sc,
                pages=1,
                layout="a",
                writ="",
                art="",
                hero="",
                title="",
                tags={"writ": ed_writer} if ed_writer else {},
            ),
            p_chk,
        )
        log_progress(f"[*] p.{p_chk} : éditorial détecté ({ed_sc}) par {ed_writer}")
        return p_chk
    return None


def apply_pre_toc_hooks(
    archive,
    db: InducksDb,
    short_pub: str,
    issue_num: str,
    total_pages: int,
    detect_gag_chars: Callable[..., List[str]],
    add_entry: Callable[[DbiEntry, int], None],
) -> None:
    """Run publication-specific hooks before TOC analysis (p.2 and p.3)."""
    add_p2_illustration(archive, db, short_pub, issue_num, total_pages, add_entry)
    add_p3_gag(archive, db, short_pub, issue_num, total_pages, detect_gag_chars, add_entry)


def apply_post_toc_hooks(
    page_lines: Dict[int, List[str]],
    total_pages: int,
    pub_code: str,
    short_pub: str,
    issue_code: str,
    cover_story_code: str,
    c_art: str,
    c_hero: str,
    db: InducksDb,
    add_entry: Callable[[DbiEntry, int], None],
    log_progress: Callable[[str], None],
) -> Tuple[Optional[int], Optional[int], str]:
    """Run early-issue hooks (cover sketch + editorial)."""
    cover_sketch_p, c_art = detect_cover_sketch(
        page_lines, total_pages, pub_code, short_pub, issue_code, cover_story_code, c_art, c_hero, db, add_entry, log_progress
    )
    editorial_p = detect_editorial(
        page_lines, total_pages, pub_code, short_pub, issue_code, db, add_entry, log_progress
    )
    return cover_sketch_p, editorial_p, c_art
