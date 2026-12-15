"""
subpage_matcher.py - Detection, Visual Matching and Cropping for Subpage Entries (< 1 page).

Inspired by:
- WhatTheDuck (DucksManager Duck Cover ID / Pastec visual indexing)
- InducksScansManager (locate.js NCC multi-scale pyramid matching & subpage.js)

Enables automatic detection of subpage illustrations, finding their Inducks storycode
(e.g., IC TL 3462F, IC TL 2453, IC SUD 39), and computing exact bounding boxes for cropping.
"""

import os
import re
import io
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import cv2
from PIL import Image

from ..paths import inducks_cache_dir
CACHE_DIR = inducks_cache_dir() / ".ocr_cache" / "subpages"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


_PUB_REF_CACHE: Dict[str, Tuple[re.Pattern, Dict[str, List[str]]]] = {}
_SHORT_2LETTER_CODES = {"tl", "zp", "jm", "pm", "mm", "jp"}


def _get_pub_ref_matcher(db=None, country: str = "") -> Optional[Tuple[re.Pattern, Dict[str, List[str]]]]:
    """Construit et met en cache une regex globale depuis la table Inducks `publications`."""
    c_key = (country or "").lower()
    if c_key in _PUB_REF_CACHE:
        return _PUB_REF_CACHE[c_key]
    alias_to_pcodes: Dict[str, List[str]] = {}
    try:
        if db is None:
            from ..db.inducks_db import InducksDb
            db = InducksDb()
        conn = getattr(db, "conn", None) or db._get_conn()
        if conn:
            if c_key:
                rows = conn.execute("SELECT publicationcode, title FROM publications WHERE LOWER(countrycode) = ?", (c_key,)).fetchall()
            else:
                rows = conn.execute("SELECT publicationcode, title FROM publications").fetchall()
            for pcode, title in rows:
                short = pcode.split("/")[-1].upper()
                if len(short) >= 3 or short.lower() in _SHORT_2LETTER_CODES:
                    alias_to_pcodes.setdefault(short.lower(), []).append(pcode)
                t_clean = re.sub(r"\s*\([^)]*\)\s*", " ", title or "").strip()
                if len(t_clean) >= 5:
                    alias_to_pcodes.setdefault(t_clean.lower(), []).append(pcode)
    except Exception:
        pass
    if not alias_to_pcodes:
        return None
    ordered = sorted(alias_to_pcodes.keys(), key=len, reverse=True)
    alt = "|".join(re.escape(a).replace(r"\ ", r"\s+") for a in ordered)
    pat = re.compile(rf"\b({alt})\s*(?:n[°\.\s]*|#)?(\d{{1,5}})\b", re.IGNORECASE)
    _PUB_REF_CACHE[c_key] = (pat, alias_to_pcodes)
    return _PUB_REF_CACHE[c_key]


def extract_referenced_issues_from_text(text: str, db=None, country: str = "") -> List[Tuple[str, str]]:
    """
    Scans OCR text of a page to detect references to past comic issues globally via Inducks `publications`.
    Returns list of (pub_prefix, issue_number), e.g. [('TL', '3462'), ('JM', '3880')].
    """
    if not text:
        return []
    if db is None:
        try:
            from ..db.inducks_db import InducksDb
            db = InducksDb()
        except Exception:
            db = None
    matcher = _get_pub_ref_matcher(db=db, country=country)
    if not matcher:
        return []
    pat, alias_to_pcodes = matcher
    conn = (getattr(db, "conn", None) or db._get_conn()) if db else None
    candidates: List[Tuple[str, str]] = []
    for m in pat.finditer(text):
        key = re.sub(r"\s+", " ", m.group(1).lower()).strip()
        num = m.group(2)
        pcodes = alias_to_pcodes.get(key) or []
        if not pcodes:
            continue
        chosen = pcodes[0]
        if conn and len(pcodes) > 1:
            placeholders = ",".join("?" for _ in pcodes)
            row = conn.execute(
                f"SELECT publicationcode FROM issues WHERE publicationcode IN ({placeholders}) AND issuenumber = ? LIMIT 1",
                (*pcodes, num),
            ).fetchone()
            if row:
                chosen = row[0]
        candidates.append((chosen.split("/")[-1].upper(), num))
    return list(dict.fromkeys(candidates))


def get_candidate_scans_for_issue(db, pub: str, num: str) -> List[Dict[str, str]]:
    """
    Queries inducks_cache.db (inducks_entryurl) for existing scans belonging to an issue.
    """
    results = []
    if not hasattr(db, "conn") or not db.conn:
        return results

    try:
        cur = db.conn.cursor()
        like_pat = f"%/{pub} %{num}%"
        rows = cur.execute("""
            SELECT entrycode, sitecode, url, storycode
            FROM inducks_entryurl
            WHERE entrycode LIKE ? OR storycode LIKE ?
        """, (like_pat, f"%{pub} %{num}%")).fetchall()

        for ecode, sitecode, url, scode in rows:
            results.append({
                "entrycode": ecode,
                "sitecode": sitecode,
                "url": url,
                "storycode": scode or ""
            })
    except Exception:
        pass
    return results


def build_inducks_image_url(sitecode: str, url_path: str) -> str:
    """Constructs direct download URL for an Inducks / Outducks scan."""
    clean_path = url_path.lstrip("/")
    if sitecode == "webusers":
        return f"https://outducks.org/webusers/{clean_path}"
    elif sitecode in ("covers", "covers2"):
        return f"https://outducks.org/covers2/{clean_path}"
    return f"https://outducks.org/{sitecode}/{clean_path}"


def fetch_cached_image(url: str, filename_hint: str) -> Optional[np.ndarray]:
    """
    Downloads and caches an image from Inducks/Outducks.
    Returns OpenCV image (BGR).
    """
    safe_name = re.sub(r"[^\w\.-]", "_", filename_hint)
    local_path = CACHE_DIR / safe_name
    if local_path.exists():
        try:
            return cv2.imread(str(local_path))
        except Exception:
            pass

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Archiving-Helper/1.0"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = resp.read()
            local_path.write_bytes(data)
            return cv2.imread(str(local_path))
    except Exception:
        return None


def match_template_multiscale(
    page_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    min_scale: float = 0.1,
    max_scale: float = 1.0,
    steps: int = 15,
    threshold: float = 0.70
) -> Optional[Dict[str, Any]]:
    """
    Performs multi-scale Normalized Cross-Correlation (NCC) template matching
    similar to locate.js in InducksScansManager.
    """
    page_gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)

    pH, pW = page_gray.shape
    rH, rW = ref_gray.shape

    best_val = -1.0
    best_loc = (0, 0)
    best_scale = 1.0
    best_box = None

    scales = np.linspace(min_scale, max_scale, steps)
    for scale in scales:
        tW = int(rW * scale)
        tH = int(rH * scale)
        if tW >= pW or tH >= pH or tW < 30 or tH < 30:
            continue

        resized_ref = cv2.resize(ref_gray, (tW, tH), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        res = cv2.matchTemplate(page_gray, resized_ref, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if max_val > best_val:
            best_val = max_val
            best_loc = max_loc
            best_scale = scale
            best_box = (max_loc[0], max_loc[1], tW, tH)

    if best_val >= threshold and best_box is not None:
        return {
            "score": float(best_val),
            "scale": float(best_scale),
            "box": best_box,  # (x, y, w, h)
        }
    return None


def match_subpage_in_page(
    page_img: Image.Image,
    page_text: str,
    db,
    min_score: float = 0.65
) -> List[Dict[str, Any]]:
    """
    Identifies if a page contains known reused illustrations or covers
    from other Inducks issues by cross-referencing text clues and visual matching.
    """
    found_matches = []
    referenced_issues = extract_referenced_issues_from_text(page_text, db=db)
    if not referenced_issues:
        return found_matches

    # Convert PIL Image to OpenCV BGR
    page_cv = cv2.cvtColor(np.array(page_img), cv2.COLOR_RGB2BGR)

    for pub, num in referenced_issues:
        candidate_scans = get_candidate_scans_for_issue(db, pub, num)
        for cand in candidate_scans:
            # We prioritize covers and illustrations
            scode = cand["storycode"]
            ecode = cand["entrycode"]
            is_illustration = scode.startswith("IC ") or scode.startswith("I ") or "/p" in ecode or "a" in ecode

            if not is_illustration:
                continue

            img_url = build_inducks_image_url(cand["sitecode"], cand["url"])
            hint = f"{pub}_{num}_{os.path.basename(cand['url'])}"
            ref_cv = fetch_cached_image(img_url, hint)
            if ref_cv is None:
                continue

            match = match_template_multiscale(page_cv, ref_cv, threshold=min_score)
            if match:
                found_matches.append({
                    "story_code": scode or f"IC {pub} {num}",
                    "entry_code": ecode,
                    "box": match["box"],
                    "score": match["score"],
                    "referenced_issue": f"{pub} {num}"
                })
                break  # Matched for this referenced issue

    return found_matches
