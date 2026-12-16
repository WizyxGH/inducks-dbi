import functools
import os
import re
from typing import Optional, Tuple, List, Dict

from ..accents import plain as _strip_accents


def _load_months_map() -> Dict[str, str]:
    import calendar
    months: Dict[str, str] = {}
    for arr in (calendar.month_name, calendar.month_abbr):
        for num in range(1, 13):
            key = str(arr[num]).lower().strip(".")
            if len(key) >= 3:
                months.setdefault(key, f"{num:02d}")
    try:
        from babel.dates import get_month_names
        from ..accents import _country_language_map
        from ..db.inducks_db import DB_PATH
        import os

        locs = set()
        if os.path.exists(DB_PATH):
            locs = {lang.split("-")[0].lower() for lang in _country_language_map().values() if lang}
        if not locs:
            locs = {"fr", "en", "it", "de", "es", "pt", "nl", "da", "sv", "nb", "fi", "pl", "cs", "hu", "ro", "el", "ru", "id", "vi"}
        for loc in locs:
            try:
                for width in ("wide", "abbreviated"):
                    for num, name in get_month_names(width, locale=loc).items():
                        key = _strip_accents(str(name)).lower().strip(".")
                        if len(key) >= 3:
                            months.setdefault(key, f"{int(num):02d}")
            except Exception:
                continue
    except Exception:
        pass
    if len(months) <= 24:
        # Lightweight multilingual fallback when Babel is not installed (all Inducks languages)
        _EXTRA_MONTHS = {
            "01": ("gennaio", "gen", "janvier", "janv", "januar", "enero", "janeiro", "januari", "tammikuu", "styczen", "leden", "januar", "ianuarie", "ianuarios"),
            "02": ("febbraio", "feb", "fevrier", "fevr", "februar", "febrero", "fevereiro", "februari", "helmikuu", "luty", "unor", "februar", "februarie"),
            "03": ("marzo", "mar", "mars", "marz", "maerz", "maret", "marco", "maart", "maaliskuu", "marzec", "brezen", "marcius", "martie"),
            "04": ("aprile", "apr", "avril", "avr", "abril", "huhtikuu", "kwiecien", "duben", "aprilis", "aprilie"),
            "05": ("maggio", "mag", "mai", "mayo", "maio", "mei", "toukokuu", "maj", "kveten", "majus"),
            "06": ("giugno", "giu", "juin", "juni", "junio", "junho", "kesakuu", "czerwiec", "cerven", "junius", "iunie"),
            "07": ("luglio", "lug", "juillet", "juil", "juli", "julio", "julho", "heinakuu", "lipiec", "cervenec", "julius", "iulie"),
            "08": ("agosto", "ago", "aout", "augustus", "elokuu", "sierpien", "srpen", "augusztus", "agustus"),
            "09": ("settembre", "set", "septembre", "sept", "septiembre", "setembro", "syyskuu", "wrzesien", "zari", "szeptember", "septembrie"),
            "10": ("ottobre", "ott", "octobre", "oct", "oktober", "octubre", "outubro", "lokakuu", "pazdziernik", "rijen", "oktober", "octombrie"),
            "11": ("novembre", "nov", "noviembre", "novembro", "marraskuu", "listopad", "noiembrie"),
            "12": ("dicembre", "dic", "decembre", "dec", "dezember", "diciembre", "dezembro", "joulukuu", "grudzien", "prosinec", "december", "decembrie"),
        }
        for num, names in _EXTRA_MONTHS.items():
            for n in names:
                months.setdefault(n, num)
    return months


MONTHS_MAP: Dict[str, str] = _load_months_map()

_FALLBACK_PUBLISHERS: List[str] = [
    "Panini Comics", "Panini", "Arnoldo Mondadori Editore", "Mondadori", "Disney Hachette Presse",
    "Unique Heritage Media", "Glénat", "Hachette", "Egmont Ehapa Media", "Egmont", "Ehapa Verlag", "Ehapa",
    "Sanoma Uitgevers", "Sanoma", "Kathimerini", "Nees Kathimerines Ekdoseis", "Editora Abril", "Culturama",
    "Gramedia", "IDW Publishing", "IDW", "Fantagraphics",
]


def _load_known_publishers() -> List[str]:
    """Load known publishers from inducks_publisher (inducks.sqlite) with lightweight fallback."""
    try:
        from ..db.inducks_db import InducksDb
        db = InducksDb()
        off = db.get_official_conn()
        if off and off.execute("SELECT 1 FROM sqlite_master WHERE name='inducks_publisher'").fetchone():
            rows = off.execute(
                "SELECT DISTINCT publishername FROM inducks_publisher WHERE LENGTH(publishername) >= 3"
            ).fetchall()
            db.close()
            if rows:
                pubs = sorted({r[0].strip() for r in rows if r and r[0] and r[0].strip()}, key=len, reverse=True)
                return pubs
        db.close()
    except Exception:
        pass
    return list(_FALLBACK_PUBLISHERS)


KNOWN_PUBLISHERS = _load_known_publishers()
_MONTH_RE_PART = "|".join(re.escape(k) for k in sorted(MONTHS_MAP, key=len, reverse=True))
_DATE_DMY_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th|er)?\s+({_MONTH_RE_PART})\.?[,\s]+(\d{{4}})(?!\d)", re.IGNORECASE)
_DATE_MDY_RE = re.compile(rf"\b({_MONTH_RE_PART})\.?\s+(\d{{1,2}})(?:st|nd|rd|th|er)?[,\s]+(\d{{4}})(?!\d)", re.IGNORECASE)
_DATE_MY_RE = re.compile(rf"\b({_MONTH_RE_PART})\.?[,\s]+(\d{{4}})(?!\d)", re.IGNORECASE)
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

    # 1b. Spaceless OCR date fallback (e.g. '17MAGGIO2023')
    for m in re.finditer(r"(?<!\d)(\d{1,2})([A-Za-z]{3,12})((?:19|20)\d{2})(?!\d)", clean_text):
        if is_promo_date(m.start()):
            continue
        day = int(m.group(1))
        m_num = MONTHS_MAP.get(m.group(2).lower())
        year = m.group(3)
        if m_num and 1 <= day <= 31:
            return f"{year}-{m_num}-{day:02d}"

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

    # 5. Multilingual fallback via dateparser (200+ languages) if installed
    try:
        from dateparser.search import search_dates
        found = search_dates(
            text,
            settings={"REQUIRE_PARTS": ["year", "month"], "PREFER_DAY_OF_MONTH": "first"},
        )
        for matched_str, dt in found or []:
            idx = text.find(matched_str)
            if idx >= 0 and is_promo_date(idx):
                continue
            if 1930 <= dt.year <= 2035:
                return dt.strftime("%Y-%m-%d")
    except Exception:
        pass

    return None


_PRICE_TOKEN_RE = re.compile(r"(R\$|€|£|\$|đ|[A-Za-z]{2,4})")
_RE_BARE_PRICE = re.compile(r"(?<![#\d])([0-9]{1,3}[.,][0-9]{2})\b")

# (regex, optional condition(country, text_lower), formatter(match, default_curr) -> Optional[str])
_CURRENCY_RULES = (
    (re.compile(r"\b([0-9]{1,2})\s*p\b", re.I),
     lambda c, t: c in ("uk", "gb", "") or "pence" in t,
     lambda m, _dc: f"{m.group(1)}p"),
    (re.compile(r"\b(?:rp\.?|idr)\s*([0-9]{1,3}(?:[.,][0-9]{3})*|[0-9]{4,6})\b", re.I),
     None,
     lambda m, _dc: f"Rp {m.group(1).replace('.', '').replace(',', '').strip()}"),
    (re.compile(r"(?:gi[aá]\s*:?\s*)?([0-9]{1,3}(?:\.[0-9]{3})+|[0-9]{4,6})\s*(?:đ|vnd|d)\b", re.I),
     lambda c, t: c in ("vn", "") or "đ" in t or "vnd" in t or "gia" in t,
     lambda m, _dc: f"{m.group(1).replace('.', '').strip()} đ"),
    (re.compile(r"(?:€|eur)\s*([0-9]{1,3}[.,][0-9]{2})\b|\b([0-9]{1,3}[.,][0-9]{2})\s*(?:€|eur)", re.I),
     None,
     lambda m, _dc: (lambda v: f"EUR {v}" if 0.10 <= float(v) <= 250.0 else None)((m.group(1) or m.group(2)).replace(",", "."))),
    (re.compile(r"£\s*([0-9]+[.,]?[0-9]*)"),
     None,
     lambda m, dc: (lambda v: f"EUR {v}" if dc == "EUR" else f"£{v}")(m.group(1).replace(",", "."))),
    (re.compile(r"\$\s*([0-9]+[.,][0-9]{2})"),
     None,
     lambda m, _dc: f"${m.group(1)}"),
    (re.compile(r"([0-9]+[.,]?[0-9]*)\s*(?:kr|sek|dkk|nok)\b", re.I),
     None,
     lambda m, _dc: f"{m.group(1)} kr"),
    (re.compile(r"([0-9]{2,6})\s*(?:l\.|lit|lire)\b", re.I),
     None,
     lambda m, _dc: f"{m.group(1)} L."),
    (re.compile(r"([0-9]+[.,]?[0-9]*)\s*(?:f|ff|frs|francs)\b", re.I),
     lambda c, _t: c in ("fr", "be", ""),
     lambda m, _dc: f"{m.group(1)} F"),
)


def _extract_currency_token(price_str: str) -> str:
    """Extract normalized currency symbol/code from an Inducks price string."""
    m = _PRICE_TOKEN_RE.search(price_str or "")
    if not m:
        return ""
    tok = m.group(1)
    upper = tok.upper()
    if tok == "€" or upper == "EUR":
        return "EUR"
    if upper == "GBP":
        return "£"
    if upper == "USD":
        return "$"
    return tok


@functools.lru_cache(maxsize=256)
def _publication_currency(pub_code: str) -> str:
    """Infer a publication's usual currency from its recent Inducks issues."""
    if not pub_code:
        return ""
    try:
        from collections import Counter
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
        tokens = [_extract_currency_token(r[0]) for r in rows if r and r[0]]
        tokens = [t for t in tokens if t]
        if tokens:
            return Counter(tokens).most_common(1)[0][0]
    except Exception:
        pass
    return ""


def _match_explicit_currency(text: str, country: str, default_curr: str) -> Optional[str]:
    """Match a price accompanied by an explicit currency symbol or code."""
    text_low = text.lower()
    for pat, cond, fmt in _CURRENCY_RULES:
        if cond and not cond(country, text_low):
            continue
        m = pat.search(text)
        if m:
            try:
                res = fmt(m, default_curr)
                if res:
                    return res
            except ValueError:
                pass

    # Dynamic fallback for any Inducks publication currency token (e.g. CHF, PLN, R$, BRL, JPY)
    if default_curr:
        esc = re.escape(default_curr)
        m_dyn = re.search(rf"(?:{esc})\s*([0-9]+(?:[.,][0-9]{{1,2}})?)|([0-9]+(?:[.,][0-9]{{1,2}})?)\s*(?:{esc})\b", text, re.I)
        if m_dyn:
            val = (m_dyn.group(1) or m_dyn.group(2)).replace(",", ".")
            try:
                if 0.10 <= float(val) <= 250.0:
                    return f"{default_curr}{val}" if default_curr in ("$", "£") else f"{default_curr} {val}"
            except ValueError:
                pass

    return None


def _match_bare_decimal_price(text: str, default_curr: str) -> Optional[str]:
    """Fall back to the publication's Inducks currency when a bare decimal price appears."""
    if not default_curr:
        return None
    m_bare = _RE_BARE_PRICE.search(text)
    if not m_bare:
        return None
    val = m_bare.group(1).replace(",", ".")
    try:
        if 0.10 <= float(val) <= 250.0:
            return f"{default_curr}{val}" if default_curr in ("$", "£") else f"{default_curr} {val}"
    except ValueError:
        pass
    return None


def extract_price_from_text(text: str, pub_code: str = "") -> Optional[str]:
    """
    Extracts issue cover/indicia price across international currencies.
    Conforms to Inducks convention (EUR x.xx, Rp xxxxx, 7p, £x.xx, $x.xx, x kr, etc.).
    """
    if not text:
        return None
    country = pub_code.split("/")[0].lower() if "/" in pub_code else ""
    default_curr = _publication_currency(pub_code)
    return _match_explicit_currency(text, country, default_curr) or _match_bare_decimal_price(text, default_curr)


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

    # 5. Last resort for cover date: inspect top/left/right margins of page 1 (rotated ±90° for vertical spine/banner dates)
    if not found_date and archive is not None:
        try:
            import io
            from PIL import Image
            from .ocr_engine import iter_margin_crops, run_ocr_on_pil
            cov_img = Image.open(io.BytesIO(archive.get_page_bytes(0)))
            for crop in iter_margin_crops(cov_img, include_bottom=False, include_right_plus90=False, side_ratio=0.22):
                txt = " ".join(run_ocr_on_pil(crop, max_dim=1600, silent=True))
                found_date = extract_date_from_text(txt)
                if found_date:
                    break
        except Exception:
            pass

    return found_date, found_price


# Unified publisher catalog (loaded from inducks_publisher above)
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

    # Printed folios usually appear on the bottom/isolated lines; prefer the last 6 OCR lines.
    candidates = lines[-6:] if len(lines) >= 6 else lines
    for line in reversed(candidates):
        raw = line.strip()
        # Standalone number (e.g. '17', '19') or prefixed with p./pag.
        m = re.fullmatch(r"(?:(?:p\.|pag\.|page)\s*)?(\d{1,3})", raw, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if 1 <= val <= scan_page_index:
                return val

    return None



