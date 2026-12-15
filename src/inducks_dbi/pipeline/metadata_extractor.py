import functools
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from PIL import Image


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text or "") if not unicodedata.combining(c))


def _load_shared_inducks_constants() -> Tuple[Dict[str, str], List[str]]:
    """Charge MONTHS et knownPublishers() depuis Node (source unique JS+Python)."""
    fallback_months = {
        "janvier": "01", "fevrier": "02", "mars": "03", "avril": "04", "mai": "05", "juin": "06",
        "juillet": "07", "aout": "08", "septembre": "09", "octobre": "10", "novembre": "11", "decembre": "12",
        "january": "01", "february": "02", "march": "03", "april": "04", "may": "05", "june": "06",
        "july": "07", "august": "08", "september": "09", "october": "10", "november": "11", "december": "12",
    }
    fallback_pubs = [
        "Panini Comics", "Panini", "Arnoldo Mondadori Editore", "Mondadori", "Disney Hachette Presse",
        "Unique Heritage Media", "Glénat", "Hachette", "Egmont Ehapa Media", "Egmont", "Ehapa Verlag", "Ehapa",
        "Sanoma Uitgevers", "Sanoma", "Kathimerini", "Nees Kathimerines Ekdoseis", "Editora Abril", "Culturama",
        "Gramedia", "IDW Publishing", "IDW", "Fantagraphics",
    ]
    try:
        core_dir = Path.cwd() / "src" / "core"
        if not core_dir.exists():
            core_dir = Path(__file__).resolve().parents[2] / "src" / "core"
        if str(core_dir) not in sys.path:
            sys.path.insert(0, str(core_dir))
        from config import node_executable
        node = node_executable()
        parser_uri = (core_dir / "inducks" / "name_parser.mjs").as_uri()
        index_uri = (core_dir / "inducks" / "issue_index.mjs").as_uri()
        if not node:
            return fallback_months, fallback_pubs
        js_code = (
            f"Promise.all([import({json.dumps(parser_uri)}), import({json.dumps(index_uri)})])"
            ".then(([p, i]) => console.log(JSON.stringify({months: p.MONTHS, publishers: i.knownPublishers()})))"
        )
        proc = subprocess.run([node, "-e", js_code], capture_output=True, text=True, encoding="utf-8", timeout=10)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            months = {k: f"{int(v):02d}" for k, v in (data.get("months") or {}).items()} or fallback_months
            pubs = list(data.get("publishers") or []) or fallback_pubs
            return months, pubs
    except Exception:
        pass
    return fallback_months, fallback_pubs


MONTHS_MAP, KNOWN_PUBLISHERS = _load_shared_inducks_constants()
_MONTH_RE_PART = "|".join(re.escape(k) for k in sorted(MONTHS_MAP, key=len, reverse=True))
_DATE_DMY_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th|er)?\s+({_MONTH_RE_PART})\.?[,\s]+(\d{{4}})\b", re.IGNORECASE)
_DATE_MDY_RE = re.compile(rf"\b({_MONTH_RE_PART})\.?\s+(\d{{1,2}})(?:st|nd|rd|th|er)?[,\s]+(\d{{4}})\b", re.IGNORECASE)
_DATE_MY_RE = re.compile(rf"\b({_MONTH_RE_PART})\.?[,\s]+(\d{{4}})\b", re.IGNORECASE)
_DATE_NUM_RE = re.compile(r"(?<!\d)(?:(?:19|20)\d{2}[-_./]\d{1,2}(?:[-_./]\d{1,2})?|\d{1,2}[-_./]\d{1,2}[-_./](?:19|20)\d{2}|\((?:19|20)\d{2}\))(?!\d)")


def strip_dates(text: str) -> str:
    """Retire les dates (JJ Mois AAAA, Mois JJ AAAA, Mois AAAA, AAAA-MM-JJ, JJ/MM/AAAA, (AAAA)) d'un texte."""
    clean = _strip_accents(text)
    for pat in (_DATE_DMY_RE, _DATE_MDY_RE, _DATE_MY_RE, _DATE_NUM_RE):
        clean = pat.sub(" ", clean)
    return re.sub(r"\s+", " ", clean).strip()


PROMO_DATE_PREFIXES = re.compile(
    r"\b(?:entro\s+(?:il)?|fino\s+al|scade\s+(?:il)?|dal|a\s+partire\s+dal|valido\s+fino\s+al|abbonati\s+entro|concorso|jusqu'au|avant\s+le|valable\s+jusqu'au|à\s+partir\s+du|date\s+limite|valid\s+until|expires|before|subscribe\s+by|offer\s+ends|gilt\s+bis|teilnahmeschluss|bis\s+zum)\b",
    re.IGNORECASE
)


def extract_date_from_path(path: str) -> Optional[str]:
    """
    Extracts publication date from filename or folder path (e.g. 'Topolino N.3704 - 18 Novembre 2026').
    """
    if not path:
        return None
    import os
    fn = os.path.basename(path)
    parent = os.path.basename(os.path.dirname(path))
    for s in [fn, parent]:
        d = extract_date_from_text(s, filter_promo=False)
        if d and len(d) >= 7:  # At least YYYY-MM
            return d
    return None


def extract_date_from_text(text: str, filter_promo: bool = True) -> Optional[str]:
    """
    Extracts publication date conforming to Bolderbast standard (YYYY-MM-DD, YYYY-MM, or YYYY).
    Handles English ordinals (1st, 2nd, 3rd, 4th), multi-language months, and numeric date patterns.
    Filters out dates preceded by advertising/promo deadlines (e.g. 'abbonati entro il 6 dicembre 2026').
    """
    if not text:
        return None

    def is_promo_date(match_start: int) -> bool:
        if not filter_promo:
            return False
        lookback = text[max(0, match_start - 45):match_start]
        return bool(PROMO_DATE_PREFIXES.search(lookback))

    clean_text = _strip_accents(text)

    # 1. Day with optional ordinal suffix + Month + Year (e.g. '1st NOVEMBER,1975', '28 octobre 2026', '18 Novembre 2026')
    for m in _DATE_DMY_RE.finditer(clean_text):
        if is_promo_date(m.start()):
            continue
        day = int(m.group(1))
        m_num = MONTHS_MAP.get(m.group(2).lower())
        year = m.group(3)
        if m_num and 1 <= day <= 31:
            return f"{year}-{m_num}-{day:02d}"

    # Month + Day + Year (e.g. 'November 1st, 1975')
    for m in _DATE_MDY_RE.finditer(clean_text):
        if is_promo_date(m.start()):
            continue
        m_num = MONTHS_MAP.get(m.group(1).lower())
        day = int(m.group(2))
        year = m.group(3)
        if m_num and 1 <= day <= 31:
            return f"{year}-{m_num}-{day:02d}"

    # Month + Year only (e.g. 'Oktober 1997', 'Mai 1980')
    for m in _DATE_MY_RE.finditer(clean_text):
        if is_promo_date(m.start()):
            continue
        m_num = MONTHS_MAP.get(m.group(1).lower())
        year = m.group(2)
        if m_num:
            return f"{year}-{m_num}"

    # 2. Strict Numeric format DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY
    for m_num in re.finditer(r"\b(\d{1,2})[-./](\d{1,2})[-./](\d{4})\b", text):
        if is_promo_date(m_num.start()):
            continue
        d, m, y = int(m_num.group(1)), int(m_num.group(2)), m_num.group(3)
        if 1 <= m <= 12 and 1 <= d <= 31:
            return f"{y}-{m:02d}-{d:02d}"

    # 3. YYYY-MM-DD
    for m_iso in re.finditer(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b", text):
        if is_promo_date(m_iso.start()):
            continue
        return m_iso.group(0)

    # 4. Copyright year in imprint (e.g. '© 1975 Walt Disney', '(c) 1998 Disney')
    m_copy = re.search(r"(?:©|\(c\)|copyright)\s*((?:19|20)\d{2})\b", text, re.IGNORECASE)
    if m_copy and not is_promo_date(m_copy.start()):
        return m_copy.group(1)

    return None


@functools.lru_cache(maxsize=256)
def _publication_currency(pub_code: str) -> str:
    """Déduit la devise habituelle d'une publication depuis les derniers numéros dans Inducks."""
    if not pub_code:
        return ""
    try:
        from ..db.inducks_db import InducksDb
        conn = InducksDb()._get_conn()
        if not conn:
            return ""
        rows = conn.execute(
            "SELECT price FROM issues WHERE publicationcode = ? AND price IS NOT NULL AND price != '' ORDER BY rowid DESC LIMIT 10",
            (pub_code,),
        ).fetchall()
        if not rows and "/" in pub_code:
            country = pub_code.split("/")[0].lower()
            rows = conn.execute(
                "SELECT price FROM issues WHERE LOWER(publicationcode) LIKE ? AND price IS NOT NULL AND price != '' ORDER BY rowid DESC LIMIT 10",
                (f"{country}/%",),
            ).fetchall()
        joined = " ".join(r[0] for r in rows if r and r[0])
        if "€" in joined or re.search(r"\bEUR\b", joined, re.I):
            return "EUR"
        if "£" in joined or re.search(r"\bGBP\b", joined, re.I):
            return "£"
        if "$" in joined or re.search(r"\bUSD\b", joined, re.I):
            return "$"
        for code in ("PLN", "CHF", "BRL", "R$", "kr", "Rp"):
            if re.search(rf"\b{re.escape(code)}\b", joined, re.I) or code in joined:
                return code
    except Exception:
        pass
    return ""


def extract_price_from_text(text: str, pub_code: str = "") -> Optional[str]:
    """
    Extracts issue cover/indicia price across international currencies.
    Conforms to Inducks convention (EUR x.xx, Rp xxxxx, 7p, £x.xx, $x.xx, x kr, etc.).
    """
    if not text:
        return None

    country = pub_code.split("/")[0].lower() if "/" in pub_code else ""

    # A) UK pence (e.g. '7p', '10p', '15p')
    m_p = re.search(r"\b([0-9]{1,2})\s*p\b", text, re.IGNORECASE)
    if m_p and (country in ("uk", "gb", "") or "pence" in text.lower()):
        return f"{m_p.group(1)}p"

    # B) Indonesian Rupiah (e.g. 'Rp 12.000', 'Rp. 6.500', 'HARGA RP 12000')
    m_rp = re.search(r"\b(?:rp\.?|idr)\s*([0-9]{1,3}(?:[.,][0-9]{3})*|[0-9]{4,6})\b", text, re.IGNORECASE)
    if m_rp:
        val = m_rp.group(1).replace(".", "").replace(",", "").strip()
        return f"Rp {val}"

    # C) Vietnamese Dong (e.g. '12.000 đ', '15.000 VND', '12000 d', 'Gia3.500d')
    m_vnd = re.search(r"(?:gi[aá]\s*:?\s*)?([0-9]{1,3}(?:\.[0-9]{3})+|[0-9]{4,6})\s*(?:đ|vnd|d)\b", text, re.IGNORECASE)
    if m_vnd and (country in ("vn", "") or "đ" in text or "vnd" in text.lower() or "gia" in text.lower()):
        val = m_vnd.group(1).replace(".", "").strip()
        return f"{val} đ"

    # D) Euro (e.g. '3,90 €', '€ 3.90', 'EUR 3,90') — realistic price bounds (0.10 to 250.00)
    m_eur = re.search(r"(?:€|eur)\s*([0-9]{1,3}[.,][0-9]{2})\b|\b([0-9]{1,3}[.,][0-9]{2})\s*(?:€|eur)", text, re.IGNORECASE)
    if m_eur:
        val = (m_eur.group(1) or m_eur.group(2)).replace(",", ".")
        try:
            if 0.10 <= float(val) <= 250.0:
                return f"EUR {val}"
        except ValueError:
            pass

    # E) British Pounds (£) or Euro misread as £ by OCR in Eurozone
    default_curr = _publication_currency(pub_code)
    m_gbp = re.search(r"£\s*([0-9]+[.,]?[0-9]*)", text)
    if m_gbp:
        val = m_gbp.group(1).replace(",", ".")
        if default_curr == "EUR":
            return f"EUR {val}"
        return f"£{val}"

    # F) US / Canadian Dollars ($)
    m_usd = re.search(r"\$\s*([0-9]+[.,][0-9]{2})", text)
    if m_usd:
        return f"${m_usd.group(1)}"

    # G) Scandinavian Crowns (kr, DKK, SEK, NOK)
    m_kr = re.search(r"([0-9]+[.,]?[0-9]*)\s*(?:kr|sek|dkk|nok)\b", text, re.IGNORECASE)
    if m_kr:
        return f"{m_kr.group(1)} kr"

    # H) Italian Lire (L., Lit)
    m_lire = re.search(r"([0-9]{2,6})\s*(?:l\.|lit|lire)\b", text, re.IGNORECASE)
    if m_lire:
        return f"{m_lire.group(1)} L."

    # I) French Francs (F, FF)
    m_ff = re.search(r"([0-9]+[.,]?[0-9]*)\s*(?:f|ff|frs|francs)\b", text, re.IGNORECASE)
    if m_ff and country in ("fr", "be", ""):
        return f"{m_ff.group(1)} F"

    # J) Repli sur la devise Inducks de la publication si un prix décimal nu apparaît (ex. '1,90' sans '€')
    if default_curr:
        m_bare = re.search(r"(?<![#\d])([0-9]{1,3}[.,][0-9]{2})\b", text)
        if m_bare:
            val = m_bare.group(1).replace(",", ".")
            try:
                if 0.10 <= float(val) <= 250.0:
                    return f"{default_curr}{val}" if default_curr in ("$", "£") else f"{default_curr} {val}"
            except ValueError:
                pass

    return None


def search_metadata_across_pages(
    archive,
    total_pages: int,
    pub_code: str,
    page_lines_dict: Optional[Dict[int, List[str]]] = None
) -> Tuple[Optional[str], Optional[str]]:
    """
    Ultra-resilient multi-page search for Issue Date & Price:
    1. Front cover (page 1)
    2. Inside cover / Editorial / Legal Imprint (pages 2, 3, 4)
    3. Back cover (page total_pages and total_pages - 1)
    4. Repeated bottom running headers/footers
    """
    found_date: Optional[str] = None
    found_price: Optional[str] = None

    # Priority check order for issue metadata:
    # 1. Front cover (page 1)
    # 2. Imprint / Colophon pages (typically last 6 pages in Italian/modern weeklies, or page 4-5)
    # 3. Inside front cover / Editorial pages (pages 2-4)
    # 4. Back cover (page total_pages)
    priority_pages: List[int] = [1]
    if total_pages >= 10:
        for p_cand in [total_pages - 5, total_pages - 4, total_pages - 3, total_pages - 2, total_pages - 1, 4, 5]:
            if 1 <= p_cand <= total_pages and p_cand not in priority_pages:
                priority_pages.append(p_cand)
    for p_cand in [2, 3, total_pages]:
        if 1 <= p_cand <= total_pages and p_cand not in priority_pages:
            priority_pages.append(p_cand)

    for p in priority_pages:
        if page_lines_dict and p in page_lines_dict:
            text = " ".join(page_lines_dict[p])
        else:
            try:
                from .ocr_engine import ocr_bytes_region
                p_bytes = archive.get_page_bytes(p - 1)
                text = " ".join(ocr_bytes_region(p_bytes, max_dim=1200))
            except Exception:
                continue

        if not found_price:
            is_sub_ad = p > 2 and any(k in text.lower() for k in ("abonnement", "abbonamento", "par an", "numéros", "numeros", "offert"))
            if not is_sub_ad:
                cand_p = extract_price_from_text(text, pub_code=pub_code)
                if cand_p:
                    # Reject unrealistic subscription-like EUR prices (> 25.00 EUR) on interior pages
                    m_eur_v = re.match(r"^EUR\s+([0-9.]+)$", cand_p)
                    if not (p > 2 and m_eur_v and float(m_eur_v.group(1)) > 25.0):
                        found_price = cand_p
        if not found_date:
            found_date = extract_date_from_text(text)

        if found_date and found_price:
            break

    # If still not found and page_lines_dict is available, scan footers of all pages
    if page_lines_dict and (not found_date or not found_price):
        for p in sorted(page_lines_dict.keys()):
            lines = page_lines_dict[p]
            if not lines:
                continue
            # Footer often holds running date in weekly publications (uk/MM)
            foot = " ".join(lines[-4:])
            if not found_date:
                found_date = extract_date_from_text(foot)
            if not found_price:
                found_price = extract_price_from_text(foot, pub_code=pub_code)
            if found_date and found_price:
                break

    return found_date, found_price


# Catalogue unifié des éditeurs (chargé depuis issue_index.mjs / inducks_publisher.isv ci-dessus)
_KNOWN_PUBLISHERS_CLEAN = [
    re.sub(r"[^\w\s]", "", _strip_accents(pub)).lower().strip()
    for pub in KNOWN_PUBLISHERS
]


def is_known_publisher(text: str) -> bool:
    """Checks whether a string matches a known comic publisher or editorial logo."""
    if not text:
        return False
    t_clean = re.sub(r"[^\w\s]", "", _strip_accents(text)).lower().strip()
    if not t_clean or len(t_clean) < 3:
        return False
    for p_clean in _KNOWN_PUBLISHERS_CLEAN:
        if t_clean == p_clean or (len(t_clean) >= 6 and t_clean in p_clean):
            return True
    return False


def extract_publisher_from_text(text: str, pub_code: str = "") -> Optional[str]:
    """Extracts publisher name if present in cover or imprint text."""
    if not text:
        return None
    clean = _strip_accents(text)
    for pub in KNOWN_PUBLISHERS:
        pub_ascii = _strip_accents(pub)
        if re.search(rf"\b{re.escape(pub_ascii)}\b", clean, re.IGNORECASE):
            return pub
    return None


def extract_printed_folio(lines: List[str], scan_page_index: int) -> Optional[int]:
    """
    Extrait le numéro de folio imprimé (en bas ou en marge) d'une planche de BD.
    Retourne l'entier du folio s'il est plausible (>= 1 et <= scan_page_index).
    """
    if not lines:
        return None

    # Les folios imprimés apparaissent généralement sur les dernières lignes (bas de page)
    # ou très isolés. On privilégie les 6 dernières lignes de texte OCR.
    candidates = lines[-6:] if len(lines) >= 6 else lines
    for line in reversed(candidates):
        raw = line.strip()
        # Numéro isolé (ex: '17', '19', '5', '10') ou précédé de p./pag.
        m = re.fullmatch(r"(?:(?:p\.|pag\.|page)\s*)?(\d{1,3})", raw, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if 1 <= val <= scan_page_index:
                return val

    return None



