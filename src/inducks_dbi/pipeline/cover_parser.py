"""Extraction des métadonnées de couverture (publication, numéro, date, prix)."""

from datetime import date as _date
import json
import os
import re
from statistics import median
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from ..db.inducks_db import InducksDb
from .metadata_extractor import (
    _strip_accents,
    extract_date_from_path,
    extract_date_from_text,
    extract_price_from_text,
    strip_dates,
)
from .ocr_engine import detect_ocr_lang, is_non_latin_lang, ocr_bottom_margin, ocr_bytes_region, set_default_ocr_lang

_COVER_ISSUE_NUM_RE = re.compile(
    r"(?:(?<!\w)#|\b(?:n\.|n°|numero|no\.|tập|tap|band|nr\.?|heft|τε[ύυ]χος|τ\.))\s*([0-9]+(?:-[0-9]+|[A-Za-z]+)?)\b",
    re.IGNORECASE,
)

# Abréviations courtes ambiguës (lorsqu'un fichier est nommé uniquement ex. "JDM 3880" ou "JP 1")
_AMBIGUOUS_SHORT_TOKENS = {
    "JDM": "fr/JM",
    "JP": "fr/JP",
    "LTB": "de/LTB",
    "TL": "it/TL",
    "DNO": "it/DNO",
}


def _publication_overrides_path() -> str:
    """Emplacement de la table fichier -> code publication (configurable)."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "publication_overrides.json")


def load_publication_overrides() -> Dict[str, str]:
    """Lit la table fichier -> code publication (fichier JSON, rien d'écrit en dur)."""
    path = _publication_overrides_path()
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    overrides: Dict[str, str] = {}
    for pub_code, stems in data.items():
        for stem in stems:
            overrides[stem] = pub_code
    return overrides


def _strip_filename_dates(text: str) -> str:
    return strip_dates(text)


def _scan_image_for_issue_number(img_bytes: bytes, lang_hint: str) -> Tuple[str, str]:
    """Scanne une image à haute résolution (latin d'abord si non-latin) et retourne (numéro, texte_ocr)."""
    scan_langs = ["latin", lang_hint] if is_non_latin_lang(lang_hint) else [lang_hint]
    for s_lang in scan_langs:
        texts = ocr_bytes_region(img_bytes, max_dim=1400, lang=s_lang)
        if not texts:
            continue
        joined = " ".join(texts)
        m_num = _COVER_ISSUE_NUM_RE.search(joined)
        if m_num:
            return m_num.group(1), joined
    return "", ""


def _parse_iso_date(text: str) -> Optional[_date]:
    m = re.match(r"^(\d{4})-(\d{2})(?:-(\d{2}))?$", (text or "").strip())
    if not m:
        return None
    try:
        return _date(int(m.group(1)), int(m.group(2)), int(m.group(3) or 15))
    except ValueError:
        return None


def estimate_issue_number_by_date(db: Optional[InducksDb], pub_code: str, issdate: str) -> Optional[int]:
    """Estime le numéro à partir de la date et de la périodicité médiane des derniers numéros Inducks."""
    target = _parse_iso_date(issdate)
    if not db or not pub_code or not target:
        return None
    try:
        conn = db._get_conn()
        if not conn:
            return None
        rows = conn.execute(
            "SELECT issuenumber, issuedate FROM issues "
            "WHERE publicationcode = ? AND issuedate IS NOT NULL AND issuedate != '' "
            "ORDER BY issuedate DESC LIMIT 25",
            (pub_code,),
        ).fetchall()
    except Exception:
        return None

    points: list[tuple[_date, int]] = []
    for num_str, d_str in rows:
        if not str(num_str).isdigit():
            continue
        dt = _parse_iso_date(str(d_str))
        if dt:
            points.append((dt, int(num_str)))
    points.sort(key=lambda x: x[0])
    if len(points) < 3:
        return None

    rates = []
    for (d1, n1), (d2, n2) in zip(points, points[1:]):
        dn = n2 - n1
        dd = (d2 - d1).days
        if dn > 0 and dd > 0:
            rates.append(dd / dn)
    if not rates:
        return None

    period_days = median(rates)
    if period_days <= 0:
        return None
    last_date, last_num = points[-1]
    est = round(last_num + (target - last_date).days / period_days)
    return est if est > 0 else None


def scan_indicia_issue_number(archive, pub_code: str, total_pages: int) -> str:
    """Cherche un numéro explicite (#150, N° 150, ΤΕΥΧΟΣ 150...) sur les pages 2 à 5 (sommaire / ours)."""
    issue_ocr_lang = pub_code.split("/")[0].lower() if pub_code else "latin"
    for p_idx in range(1, min(5, total_pages)):
        num, _ = _scan_image_for_issue_number(archive.get_page_bytes(p_idx), issue_ocr_lang)
        if num:
            return num
    return ""


def parse_cover_metadata(cover_bytes: bytes, fallback_path: str, db: Optional[InducksDb] = None,
                         use_ocr: bool = True) -> Tuple[str, str, str, str]:
    """
    Ultra-resilient 4-tier issue number & publication resolution:
    Tier 1: Filename prefix, normalized codes, or standalone digits.
    Tier 2: Cover OCR tokens (N°, #, Band, Tập, Heft, Tome, Vol).
    Tier 3: Album/issue title lookup in Inducks database (e.g. 'Das Buch der Wünsche' -> '221').
    Tier 4: Barcode / EAN issue extraction.
    """
    filename = os.path.basename(fallback_path)
    clean_fn = os.path.splitext(filename)[0]
    folder_upper = os.path.dirname(fallback_path).upper()
    fn_upper = clean_fn.upper()

    pub_code = ""
    issue_num = ""
    issdate = ""
    price = ""
    name_date = None

    # --- TIER 0: MOTEUR CENTRALISÉ INDUCKS RESOLVER (JavaScript / dump officiel / inducks_issue) ---
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "core"))
        from inducks_resolver import identify
        engine_res = identify(filename)
        if engine_res and engine_res.get("isCertified") and engine_res.get("publicationCode"):
            pub_code = engine_res["publicationCode"]
            issue_num = str(engine_res.get("issueNumber") or "")
            if engine_res.get("issueDate"):
                issdate = str(engine_res["issueDate"])
    except Exception:
        pass

    # --- TIER 1: EXTRACTION PAR PRÉFIXE NORMALISÉ OU CODE COURT INDUCKS ---
    if not pub_code or not issue_num:
        # Case A: Standard normalized syntax (e.g. "it_TL_3407", "de_LTB_221", "fr_JP_1")
        m_norm = re.match(r"^([a-z]{2})[_\s]+([a-z0-9]+)[_\s]+([0-9]+(?:-[0-9]+|[A-Za-z]+)?)\b", clean_fn, re.IGNORECASE)
        if m_norm:
            pub_code = f"{m_norm.group(1).lower()}/{m_norm.group(2).upper()}"
            issue_num = m_norm.group(3)

        # Case B: Inducks short pub code at start of filename (e.g. "TL 3407", "LTB 221", "MM 1234", "DVBH 52", "DBN 49")
        if not pub_code:
            m_code_start = re.match(r"^([a-z]{2,5})\s*[-_\s]*(\d{1,5}(?:-\d{1,5})?)\b", clean_fn, re.IGNORECASE)
            if m_code_start and db:
                cand_short = m_code_start.group(1).upper()
                cand_num = m_code_start.group(2)
                try:
                    conn = db._get_conn()
                    cur = conn.cursor()
                    cur.execute("SELECT publicationcode FROM publications WHERE UPPER(publicationcode) LIKE ?", (f"%/{cand_short}",))
                    matches = [r[0] for r in cur.fetchall()]
                    if len(matches) == 1:
                        pub_code = matches[0]
                        if not issue_num:
                            issue_num = cand_num
                    elif len(matches) > 1:
                        for m in matches:
                            if db.issue_exists(m, cand_num):
                                pub_code = m
                                if not issue_num:
                                    issue_num = cand_num
                                break
                except Exception:
                    pass

        # Case B2: Full publication title + issue number in filename
        if not pub_code and db:
            fn_spaces = _strip_filename_dates(clean_fn.replace("_", " "))
            m_title_num = re.match(r"^(.+?)\s*(?:N[°\.\s]*)?(\d{1,5}(?:-\d{1,5})?)\b(?:\s*[-_:]\s*(.*))?$", fn_spaces, re.IGNORECASE)
            if m_title_num:
                cand_pub_title = m_title_num.group(1).strip()
                cand_n = m_title_num.group(2).strip()
                res_pub = db.resolve_publication(cand_pub_title)
                if res_pub:
                    pub_code = res_pub[0]
                    if not issue_num:
                        issue_num = cand_n

        # Case C: Recherche par titre d'album dans le nom de fichier
        if not pub_code and db:
            cand_title = re.sub(r"^\w+\s*\d+[\s\-_]+", "", clean_fn)
            cand_title = re.sub(r"\([^)]*\)", "", cand_title).replace("_", " ").strip()
            if len(cand_title) >= 4:
                try:
                    conn = db._get_conn()
                    cur = conn.cursor()
                    cur.execute("SELECT publicationcode, issuenumber, title, issuedate, price FROM issues WHERE title LIKE ?", (f"%{cand_title}%",))
                    matches = cur.fetchall()
                    if len(matches) == 1:
                        pub_code = matches[0][0]
                        if not issue_num:
                            issue_num = str(matches[0][1])
                        if not issdate and matches[0][3]:
                            issdate = str(matches[0][3])
                        if not price and matches[0][4]:
                            price = str(matches[0][4])
                except Exception:
                    pass

        # Case D: Filename starts with number
        if not issue_num:
            m_start = re.match(r"^(\d{1,4})(-\d{1,4}(?=[_\s(]|$))?(?:[_\-\s(]|$)", clean_fn)
            if m_start:
                raw_n = m_start.group(1)
                issue_num = str(int(raw_n)) if raw_n.isdigit() and int(raw_n) > 0 else raw_n
                issue_num += m_start.group(2) or ""

        # Case E: Explicit number prefix in filename
        if not issue_num:
            fn_no_date = _strip_filename_dates(fn_upper)
            m_exp = re.search(r"(?:(?<!\w)#|\b(?:n\.?|n°|numero|no\.?|tome|t\.|band|nr\.?|ltb|tl|pm|jm))\s*([0-9]+)\b", fn_no_date, re.IGNORECASE)
            if m_exp:
                issue_num = str(int(m_exp.group(1)))

        _overrides = load_publication_overrides()
        if clean_fn in _overrides:
            pub_code = _overrides[clean_fn]
        else:
            _skeleton = _strip_accents(clean_fn).lower()
            for _stem, _code in _overrides.items():
                if _strip_accents(_stem).lower() == _skeleton:
                    pub_code = _code
                    break

        if not pub_code:
            fn_tokens = re.split(r"[\s\-_]+", fn_upper)
            for tok in fn_tokens:
                if tok in _AMBIGUOUS_SHORT_TOKENS:
                    pub_code = _AMBIGUOUS_SHORT_TOKENS[tok]
                    break
        if not pub_code and db:
            parent_name = os.path.basename(os.path.dirname(fallback_path))
            if parent_name:
                pub_code = db.find_publication_by_title(parent_name) or ""

    # --- TIER 2: ANALYSE DE LA COUVERTURE PAR OCR ---
    ocr_lang_hint = detect_ocr_lang(filename, pub_code)
    set_default_ocr_lang(ocr_lang_hint)
    texts = []
    if use_ocr and cover_bytes:
        texts = ocr_bytes_region(cover_bytes, crop_ratio=(0.0, 0.0, 1.0, 0.65), lang=ocr_lang_hint) + ocr_bottom_margin(cover_bytes, lang=ocr_lang_hint)
    full_text = " ".join(texts)

    if not pub_code and texts:
        try:
            from inducks_resolver import identify
            engine_res = identify(filename, cover_texts=texts)
            if engine_res:
                hint_pub = (engine_res.get("diagnostics") or {}).get("hint", {}).get("publicationCode")
                if engine_res.get("isCertified") and engine_res.get("publicationCode"):
                    pub_code = engine_res["publicationCode"]
                    if not issue_num:
                        issue_num = str(engine_res.get("issueNumber") or "")
                    if not issdate and engine_res.get("issueDate"):
                        issdate = str(engine_res["issueDate"])
                elif hint_pub:
                    pub_code = hint_pub
        except Exception:
            pass

    if not pub_code and db:
        pub_code = db.find_publication_by_title(clean_fn) or ""

    if not issue_num or issue_num == "1":
        m_cover_num = _COVER_ISSUE_NUM_RE.search(full_text)
        if m_cover_num:
            issue_num = m_cover_num.group(1)
        elif use_ocr and cover_bytes:
            found_num, extra_joined = _scan_image_for_issue_number(cover_bytes, ocr_lang_hint)
            if found_num:
                issue_num = found_num
                full_text = f"{full_text} {extra_joined}".strip()

    # Si toujours pas de publication : recherche parmi les séries qui continuent ce numéro
    if not pub_code:
        name_date = extract_date_from_text(clean_fn, filter_promo=False) or extract_date_from_text(folder_upper, filter_promo=False) or None

        first = re.match(r"\d+", issue_num or "")
        candidates = db.publications_continued_by(int(first.group(0)), name_date) if (db and first) else []
        if len(candidates) == 1:
            pub_code = candidates[0]
        else:
            found = f" (candidates : {', '.join(candidates)})" if candidates else ""
            raise ValueError(
                f"Publication introuvable pour « {filename} »{found}. "
                "Nommez le fichier avec son code (ex. fr_JM_3880-81) ou son titre (ex. Journal de Mickey 3880-81).")

    # --- TIER 3: INDUCKS DATABASE TITLE CROSS-REFERENCE ---
    price = ""
    issdate = ""
    if db and pub_code:
        cand_title = re.sub(r"^\d+[\s\-_]+", "", clean_fn)
        cand_title = re.sub(r"\([^)]*\)", "", cand_title).replace("_", " ").strip()
        if len(cand_title) >= 4:
            matched_issue = db.find_issue_by_title(pub_code, cand_title)
            if matched_issue:
                issue_num = matched_issue["issuenumber"]
                if not issdate and matched_issue["issuedate"]:
                    issdate = matched_issue["issuedate"]
                if not price and matched_issue["price"]:
                    price = matched_issue["price"]

    # Fallback to standalone digits in filename (excluding dates) if still not resolved
    if not issue_num:
        digits = re.findall(r"\b\d{1,4}\b", _strip_filename_dates(clean_fn))
        if digits:
            issue_num = str(int(digits[0]))

    # --- TIER 4: DATE & PRICE DETECTION ---
    if not price:
        price = extract_price_from_text(full_text, pub_code=pub_code) or ""

    path_date = extract_date_from_path(filename)
    if not issdate:
        issdate = path_date or extract_date_from_text(full_text) or name_date or ""

    if not issue_num and not use_ocr and db and pub_code and issdate:
        est = estimate_issue_number_by_date(db, pub_code, issdate)
        if est:
            issue_num = str(est)

    return pub_code, issue_num, issdate, price
