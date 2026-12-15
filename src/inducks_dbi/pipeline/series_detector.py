"""
series_detector.py - Detection of Comic Series and Episode Title Extraction.

Uses known series from Inducks to:
1. Detect recurring series on gags and stories (e.g. "Un deposito per quattro", "Minima Paperalia", "Il Commissario indaga").
2. Separate the series name ([ser:...]) from the individual episode title (e.g. "Perseveranza").
3. Prevent polluting the story title with the series logo name.
"""

import json
import re
import difflib
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from ..accents import language, plain

SERIES_FILE = Path(__file__).resolve().parent.parent / "data" / "known_series.json"

_CACHED_SERIES: Dict[str, List[Tuple[str, str]]] = {}


def load_series_for_country(country: str = "it") -> List[Tuple[str, str]]:
    """
    Returns list of (normalized_series, original_series) for the specified country.
    Reads Inducks `subseries` table from inducks_cache.db when available, falling back to known_series.json.
    """
    c_key = country.lower()
    if c_key in _CACHED_SERIES:
        return _CACHED_SERIES[c_key]

    raw_list: List[str] = []
    try:
        from ..db.inducks_db import InducksDb
        conn = InducksDb()._get_conn()
        if conn:
            has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='subseries'").fetchone()
            if has_tbl:
                lang = language(c_key).split("-")[0]
                rows = conn.execute(
                    "SELECT name FROM subseries WHERE LOWER(lang) = ? OR LOWER(lang) LIKE ? OR LOWER(lang) = 'xx'",
                    (lang, f"{lang}-%"),
                ).fetchall()
                raw_list = [r[0] for r in rows if r and r[0]]
    except Exception:
        pass

    if not raw_list and SERIES_FILE.exists():
        try:
            with open(SERIES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                raw_list = data.get(c_key, []) + data.get("xx", [])
        except Exception:
            pass

    series_list = []
    seen = set()
    for s in raw_list:
        s_clean = s.strip()
        if s_clean and len(s_clean) >= 3:
            s_norm = plain(s_clean).upper().replace(" ", "")
            if s_norm not in seen:
                seen.add(s_norm)
                series_list.append((s_norm, s_clean))

    _CACHED_SERIES[c_key] = series_list
    return series_list


def detect_series_in_lines(ocr_lines: List[str], country: str = "it", min_ratio: float = 0.78) -> Tuple[Optional[str], Optional[str]]:
    """
    Scans lines of a splash or gag page to find a matching series logo.
    Returns (series_name, candidate_episode_title).
    """
    series_db = load_series_for_country(country)
    if not series_db or not ocr_lines:
        return None, None

    cleaned_lines = [l.strip() for l in ocr_lines if l.strip()]

    best_match = None
    best_score = -1.0
    best_end_idx = -1

    for norm_ser, orig_ser in series_db:
        # Check single lines and 2-line chunks
        for i in range(len(cleaned_lines)):
            for j in range(i + 1, min(i + 3, len(cleaned_lines) + 1)):
                chunk = "".join(cleaned_lines[i:j])
                chunk_norm = plain(chunk).upper().replace(" ", "")

                # Exact substring or high fuzzy ratio
                if norm_ser in chunk_norm or chunk_norm in norm_ser:
                    score = min(len(norm_ser), len(chunk_norm)) / max(len(norm_ser), len(chunk_norm))
                else:
                    score = difflib.SequenceMatcher(None, norm_ser, chunk_norm).ratio()

                if score >= min_ratio and score > best_score:
                    best_score = score
                    best_match = orig_ser
                    best_end_idx = j

    if best_match:
        # Candidate title is the next non-empty, non-technical line
        candidate_title = None
        for k in range(best_end_idx, len(cleaned_lines)):
            cand = cleaned_lines[k]
            # Ignore numbers, technical text or short words
            if len(cand) >= 3 and not re.match(r"^[\d\W]+$", cand):
                candidate_title = cand
                break
        return best_match, candidate_title

    return None, None


def split_series_and_title(text: str, country: str = "it") -> Tuple[Optional[str], str]:
    """
    If a text contains both series and episode title (e.g. "Un deposito per quattro: Perseveranza"
    or "P.d.P. River sharks"), separates them into (series, clean_title).
    """
    if not text:
        return None, ""

    # Known prefixes / patterns
    m_pdp = re.match(r"^(?:P\.?D\.?P\.?|Zio\s+Paperone)\s*[:\-\s]\s*(.+)$", text, re.I)
    if m_pdp:
        return "P.d.P.", m_pdp.group(1).strip()

    series_db = load_series_for_country(country)
    text_norm = plain(text).upper().replace(" ", "")

    for norm_ser, orig_ser in series_db:
        if norm_ser in text_norm:
            # Strip the series name
            pattern = re.compile(re.escape(orig_ser) + r"\s*[:\-\s]\s*", re.I)
            clean_t = pattern.sub("", text).strip()
            if clean_t and len(clean_t) >= 2:
                return orig_ser, clean_t

    return None, text
