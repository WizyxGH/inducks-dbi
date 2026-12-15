import re
from typing import Dict, Optional, Tuple, List
from PIL import Image

from .ocr_engine import run_ocr_on_pil
from ..db.inducks_db import InducksDb
from ..accents import fuzzy_ratio, packed

_AUTHOR_STOP_RE = re.compile(
    r"(?:\b|[-–—]\s*)(?:"
    r"disegn[io]|dessins?|art|pencils?|zeichnungen|tegning|"
    r"chine|inchiostr\w*|encrage|inks?|"
    r"supervisione(?:\s+colori)?|"
    r"color[ei]?|colours?|colors?|farben|farve|"
    r"lettering|lettere|"
    r"traduzione|traduction|translation|"
    r"soggetto|sceneggiatura|(?:testi|sc[ée]nario|story|text)\s*(?:di|de|by|:)"
    r")",
    re.IGNORECASE,
)
_AUTHOR_PROV_RE = re.compile(
    r"\s*[-–—:,]?\s*(?:"
    r"[Il1]talie|[EÉ]tats[- ]Unis|Danemark|Pays[- ]Bas|France|Allemagne|Br[eé]sil|Su[eè]de|Norv[eè]ge|Finlande|Espagne|USA|"
    r"Topolino|Uncle\s+Scrooge|Donald\s+Duck|Walt\s+Disney|©"
    r")\b",
    re.IGNORECASE,
)
_AUTHOR_STUDIO_RE = re.compile(r"\s*\(?(?:arancia\s*studio|gfb\s*comics|sotocolor|studio\s+\w+)\)?", re.I)
_AUTHOR_UNCLOSED_PAREN_RE = re.compile(r"\s*\([^)]*$")
_AUTHOR_CONTACTS_RE = re.compile(r"\b(?:contatti|contacts?)\b", re.I)
_AUTHOR_PREFIX_RE = re.compile(r"^(?:di|de|by|:)\s*", re.I)
_SCAN_NOISE_RE = re.compile(r"\b(?:via|scan|scans|rip|thatguy|http|\.com|forum)\b", re.I)
_TRAD_PREFIX_RE = re.compile(r"^(?:uct[il]on|duct[il]on|tion)\s*[:\-]?\s*", re.I)
_CREDIT_NOISE_TITLE_RE = re.compile(
    r"\b(?:soggetto|testi|disegni|dessins|scénario|scenario|story|art|tamat|selesai|akhir|tolong|solusi|solution)\b",
    re.I,
)
_PUB_PROV_CACHE: Dict[int, Optional[re.Pattern]] = {}


def _get_pub_prov_regex(db: Optional[InducksDb]) -> Optional[re.Pattern]:
    if not db:
        return None
    key = id(db)
    if key in _PUB_PROV_CACHE:
        return _PUB_PROV_CACHE[key]
    pat = None
    try:
        rows = db._get_conn().execute(
            "SELECT DISTINCT title FROM publications WHERE LENGTH(title) >= 6 LIMIT 400"
        ).fetchall()
        terms = [re.escape(r[0].strip()) for r in rows if r and r[0] and len(r[0].strip()) >= 6]
        off = db.get_official_conn()
        if off and off.execute("SELECT 1 FROM sqlite_master WHERE name='inducks_country'").fetchone():
            c_rows = off.execute("SELECT DISTINCT countryname FROM inducks_country WHERE LENGTH(countryname) >= 4").fetchall()
            terms.extend(re.escape(r[0].strip()) for r in c_rows if r and r[0] and len(r[0].strip()) >= 4)
        if terms:
            pat = re.compile(rf"\s*[-–—:,]\s*(?:{'|'.join(terms)})\b", re.I)
    except Exception:
        pass
    _PUB_PROV_CACHE[key] = pat
    return pat


def _extract_printed_code(full_text: str, db: Optional[InducksDb]) -> Tuple[str, str]:
    """Extract printed code (and optionally storycode) from a page's OCR text."""
    # A) Explicit "Code de l'histoire: D 91249", "Story code:", etc.
    m_exp = re.search(
        r"(?:code(?:\s+de\s+l'histoire|\s+histoire)?|story\s*code)\s*[:=\-]\s*([A-Za-z0-9\- /]+)",
        full_text,
        re.IGNORECASE,
    )
    if m_exp:
        c_cand = m_exp.group(1).strip().split()[0]
        if len(c_cand) >= 3:
            return c_cand, ""

    # B) Italian printed code: IP-3407-1, 1P-3407-01, or truncated P-3521-01
    m_code = re.search(r"\b([I1]?P[-_ ]\d{3,4}[-_ ][0-9A-Za-z]+)\b", full_text, re.IGNORECASE)
    if m_code:
        p_code = m_code.group(1).upper().replace("_", "-").replace(" ", "-")
        if p_code.startswith("1P"):
            p_code = "IP" + p_code[2:]
        elif p_code.startswith("P-"):
            p_code = "I" + p_code
        m_suf = re.match(r"^(IP-\d+-)(.+)$", p_code)
        if m_suf:
            suffix_map = {"Y": "4", "I": "1", "O": "0"}
            p_code = m_suf.group(1) + suffix_map.get(m_suf.group(2), m_suf.group(2))
        return p_code, ""

    # C) Egmont / Sanoma yearly codes: D2024-125, D 2024-125, H 2025-073
    m_y = re.search(r"\b([A-Z]{1,2})[-_ ]?((?:19|20)\d{2})[-_ ](\d{2,3})\b", full_text)
    if m_y:
        return f"{m_y.group(1)} {m_y.group(2)}-{m_y.group(3)}", ""

    # C1b) Egmont sub-agency codes: D/SAN 2016-003, D/G 2015-001
    m_ds = re.search(r"\b(D/[A-Z]{1,5})\s*(\d{4}-\d{2,4})\b", full_text, re.IGNORECASE)
    if m_ds:
        cand_ds = f"{m_ds.group(1).upper()} {m_ds.group(2)}"
        sc_ds = db.find_story_by_printed_code(cand_ds) if db else ""
        return cand_ds, sc_ds or ""

    # C1c) Short Italian reprint code: I-536-B -> I TL  536-B
    m_it_short = re.search(r"\bI[- ](\d{2,4})[- ]([A-Z0-9]{1,3})\b", full_text)
    if m_it_short and db:
        cand_it = f"I TL {m_it_short.group(1).rjust(4)}-{m_it_short.group(2)}"
        if db._get_conn().execute("SELECT 1 FROM stories WHERE storycode = ?", (cand_it,)).fetchone():
            return m_it_short.group(0), cand_it

    # C2) Egmont code: D 2010-115, D 91249, D-11221
    m_d = re.search(r"\b(D[-_ ]?\d{4,5}(?:[-_/ ]\d+)?)\b", full_text, re.IGNORECASE)
    if m_d:
        return re.sub(r"^D[-_ ]?", "D ", m_d.group(1).upper().replace("_", "-").replace("/", "-")), ""

    m_d0 = re.search(r"\b([0O][-_ ]\d{4,5}(?:[-_/ ]\d+)?)\b", full_text)
    if m_d0 and db:
        cand_val = "D " + m_d0.group(1)[1:].strip("-_ ")
        if db.find_story_by_printed_code(cand_val):
            return cand_val, ""

    # D) American / Western code: W US 292, W-BB24, W-WDC 409
    m_us = re.search(r"\b(W\s+[A-Z]{2,4}\s+\d+[\-A-Za-z0-9]*)\b", full_text)
    if m_us:
        return m_us.group(1), ""
    m_w = re.search(r"\b(W[-_ /][A-Za-z0-9]{1,5}(?:[-_/ ]\d+)?)\b", full_text)
    if m_w:
        cand = m_w.group(1).strip()
        if any(c.isdigit() for c in cand) or any(k in cand.upper() for k in ("MM", "BB", "ARIS", "ARH", "BH", "US", "WDC", "DD", "OS", "IIO")):
            return cand, ""

    # E) Dutch code: H 91234, H96138
    m_h = re.search(r"\b(H[-_ ]?\d{4,5})\b", full_text)
    if m_h:
        return re.sub(r"^H[-_ ]?", "H ", m_h.group(1)), ""

    # F) House production codes ('FJM16022D', 'F PM 1234', etc.)
    m_f_known = re.search(r"\b(F)[-_ ]?(JM|PM|MM|SP|DM)[-_ ]?(\d{4,5}[A-Z]?)\b", full_text)
    if m_f_known:
        cand_f = f"{m_f_known.group(1)} {m_f_known.group(2)} {m_f_known.group(3)}"
        sc_f = (db.find_story_by_printed_code(cand_f) or db.find_story_by_printed_code(m_f_known.group(0))) if db else ""
        return m_f_known.group(0), sc_f or ""

    if db:
        for m_f in re.finditer(r"\b([A-Z])[-_ ]?([A-Z]{2,4})[-_ ](\d{3,5})(?:[-_ ]?[A-Z])?\b", full_text):
            if db.find_story_by_printed_code(m_f.group(0)):
                return m_f.group(0), ""

    return "", ""


def _extract_margin_printed_code(img: Image.Image, full_text: str, page_num: int) -> str:
    """Extract a vertical printed code from left/right gutter margins."""
    if not (
        page_num <= 5
        or any(kw in full_text for kw in ("dich", "Ngui", "SCROOGE", "DONALD", "MICKEY", "MIM", "WALT", "DISNEY"))
    ):
        return ""
    w, h = img.size
    for box, rot in [
        ((0, int(h * 0.15), int(w * 0.09), int(h * 0.60)), -90),
        ((int(w * 0.91), int(h * 0.15), w, int(h * 0.60)), 90),
    ]:
        margin_crop = img.crop(box).rotate(rot, expand=True)
        for ml in run_ocr_on_pil(margin_crop, max_dim=max(margin_crop.size)):
            m_vert = re.search(r"\b([D0OHI1][-_ ]?\d{4,5}(?:[-_/ ]\d+)?)\b", ml, re.IGNORECASE)
            if m_vert:
                val = m_vert.group(1).upper().replace("_", "-").replace("/", "-")
                if val.startswith(("0", "O")):
                    return "D " + val[1:].strip()
                return re.sub(r"^([DHI])[-_ ]?", r"\1 ", val)
    return ""


def _resolve_storycode_from_printed(printed_code: str, lines: List[str], db: InducksDb) -> str:
    """Resolve Inducks storycode from a printed code using top-of-page hero hints."""
    if not printed_code or re.match(r"^[d0o]\s*\d{4}$", printed_code, re.I):
        return ""
    heroes = set()
    for line in lines[:4]:
        if len(line.split()) <= 2 and line.isupper():
            found = db.resolve_character(line)
            if found:
                heroes.add(found[0])
    return db.find_story_by_printed_code(printed_code, heroes) or ""


def _clean_author_field(raw_text: str, db: Optional[InducksDb]) -> str:
    """Clean an OCR author field (attached role labels, provenance, studios, noise)."""
    if not raw_text:
        return ""
    m = _AUTHOR_STOP_RE.search(raw_text)
    if m:
        raw_text = raw_text[:m.start()]
    m_prov = _AUTHOR_PROV_RE.search(raw_text)
    if m_prov:
        raw_text = raw_text[:m_prov.start()]
    pub_prov_re = _get_pub_prov_regex(db)
    if pub_prov_re:
        m_pub = pub_prov_re.search(raw_text)
        if m_pub:
            raw_text = raw_text[:m_pub.start()]
    raw_text = _AUTHOR_STUDIO_RE.sub("", raw_text)
    raw_text = _AUTHOR_UNCLOSED_PAREN_RE.sub("", raw_text)
    raw_text = _AUTHOR_CONTACTS_RE.sub("", raw_text)
    raw_text = _AUTHOR_PREFIX_RE.sub("", raw_text.strip())
    return raw_text.strip(" -–:,.")


def _assign_role_creators(result: Dict[str, any], role: str, names: List[str], db: InducksDb) -> None:
    """Resolve Inducks codes/names for an author list and populate fixed column or tag."""
    codes: List[str] = []
    fulls: List[str] = []
    for name in names:
        res = db.resolve_person(name)
        if res and len(res[0]) <= 4 and res[0] != res[1] and not res[0].isdigit():
            codes.append(res[0])
        else:
            fulls.append(res[1] if res else name)
    if codes and not fulls:
        result[role] = ",".join(codes)
        result["tags"].pop(role, None)
    elif codes or fulls:
        result[role] = "->"
        result["tags"][role] = ",".join(codes + fulls)


def _extract_authors_into_result(full_text: str, result: Dict[str, any], db: InducksDb) -> None:
    """Extract plot/writer, artist, and colorist from OCR text."""
    m_writ = re.search(
        r"\b(?:soggetto\s+e\s+sceneggiatura|testi(?:\s+e\s+disegni)?|sceneggiatura|sc[ée]nario(?:\s+(?:et|&)\s+dessins?)?|scenario|texte(?:\s+(?:et|&)\s+dessins?)?|text|story)\s*(?:di|de|by|:)\s*([^\n]{3,65})",
        full_text,
        re.IGNORECASE,
    )
    if m_writ:
        w_raw = _clean_author_field(m_writ.group(1), db)
        w_names = [x.strip() for x in re.split(r"\s+(?:et|e|and|und|en|og|&)\s+|,", w_raw) if x.strip()]
        _assign_role_creators(result, "writ", w_names, db)
        if re.search(r"\bsoggetto\b", m_writ.group(0), re.IGNORECASE):
            _assign_role_creators(result, "plot", w_names, db)
        if re.search(r"(?:dessins?|disegni)\b", m_writ.group(0), re.IGNORECASE):
            _assign_role_creators(result, "art", w_names, db)

    m_art = re.search(
        r"\b(?:disegni(?:\s+e\s+(?:supervisione\s+colori|chine?|inchiostr\w*|matite))?|chine|dessins?(?:\s+et\s+encrage)?|art|pencils|zeichnungen)\s*(?:di|de|by|:)\s*([^\n]{3,65})",
        full_text,
        re.IGNORECASE,
    )
    if m_art:
        a_raw = _clean_author_field(m_art.group(1), db)
        if a_raw and not _SCAN_NOISE_RE.search(a_raw):
            a_names = [x.strip() for x in re.split(r"\s+(?:et|e|and|und|en|og|&)\s+|,", a_raw) if x.strip()]
            _assign_role_creators(result, "art", a_names, db)

    m_col = re.search(
        r"(?<!supervisione\s)\b(?:color[ei]|colours?|colors?)\s*(?:di|de|by|:)\s*([^\n]{3,65})",
        full_text,
        re.IGNORECASE,
    )
    if m_col:
        c_name = _clean_author_field(m_col.group(1), db)
        if c_name and not _SCAN_NOISE_RE.search(c_name):
            c_res = db.resolve_person(c_name)
            result["tags"]["col"] = c_res[1] if c_res else c_name


def _extract_printed_title(lines: List[str]) -> str:
    """Extract printed title at top of page using layout conventions."""
    # A) Line preceding a translator credit
    for idx, line in enumerate(lines[:12]):
        if re.search(r"(?:ngu[oò]i\s*d[ií]ch|nguidich|traduction|trad|penerjemah|vertaling)", line, re.I):
            for prev_idx in range(idx - 1, -1, -1):
                prev_line = lines[prev_idx].strip()
                if prev_line and not re.search(r"^\d+\.", prev_line) and len(prev_line) >= 3:
                    cand = prev_line.strip(" '\"-:,.")
                    if 3 <= len(cand) <= 45 and not any(ch in cand for ch in ("!", "?", ";")):
                        return cand

    # B) 'HERO in TITLE' or 'Part Two of TITLE' pattern
    for idx, line in enumerate(lines[:8]):
        m_in = re.match(r"^.+?\s+(?:in|dans|dalam|nel|in\s+der)\s+(.+)$", line.strip(), re.I)
        if not m_in:
            continue
        t_cand = m_in.group(1).strip(" '\"-:,")
        m_part = re.match(r"^(?:part|partie|teil|parte)\s+(?:one|two|three|four|five|un|deux|trois|\d+)\s+of\s*(.*)$", t_cand, re.I)
        if m_part:
            rest = m_part.group(1).strip(" '\"-:,")
            if rest and len(rest) >= 3:
                return rest.title()
            if idx + 1 < len(lines):
                nxt_lines = [lines[j].strip() for j in range(idx + 1, min(idx + 4, len(lines)))]
                nxt_cand = " ".join(l for l in nxt_lines if not re.search(r"^\d+\.|FOR NEW READERS", l, re.I) and len(l) <= 30)
                if nxt_cand and len(nxt_cand) >= 3:
                    return nxt_cand.title()
            break
        if 3 <= len(t_cand) <= 40 and not any(ch in t_cand for ch in ("!", "?", ";")):
            return t_cand.title()

    # C) Multi-line title at top of page
    title_parts = []
    in_title = False
    for line in lines[:15]:
        line_clean = line.strip()
        is_candidate = (
            re.search(r"[a-zà-ÿ]{2,}", line_clean)
            and 1 <= len(line_clean.split()) <= 8
            and not re.search(r"\d", line_clean)
            and not _CREDIT_NOISE_TITLE_RE.search(line_clean)
        )
        if is_candidate:
            title_parts.append(line_clean)
            in_title = True
        elif in_title:
            if len(line_clean.split()) <= 3 and not re.search(r"[a-zà-ÿ]", line_clean):
                continue
            break
    printed_title = " ".join(title_parts).strip()
    if (
        len(printed_title) <= 42
        and len(printed_title.split()) <= 6
        and not any(len(w) > 20 for w in printed_title.split())
        and not any(ch in printed_title for ch in ("!", "?", ":", ";", "\"", "."))
        and printed_title
    ):
        return printed_title

    for line in lines[:8]:
        lc = line.strip()
        if (
            re.search(r"[a-zà-ÿ]{3}", lc)
            and 2 <= len(lc.split()) <= 6
            and len(lc) <= 40
            and not re.search(r"\d", lc)
            and not any(ch in lc for ch in ("!", "?", ":", ";", "\"", "."))
            and not any(len(w) > 20 for w in lc.split())
            and not _CREDIT_NOISE_TITLE_RE.search(lc)
        ):
            return lc

    # D) Titre en majuscules / splash panel
    code_idx = 10
    for idx, l in enumerate(lines[:12]):
        if re.search(r"\b[DH][-_ ]?\d{4,5}\b", l) or re.search(r"\b[A-Z]{1,4}[-_ ]?\d{3,5}\b", l):
            code_idx = idx
            break
    uc_cands = []
    for l in lines[:code_idx]:
        lc = l.strip()
        if any(ch in lc for ch in ("!", "?", ":", ";", "\"", ".")) or re.search(r"\d", lc):
            continue
        if re.search(r"\b(?:disney|walt|presents?|part\s+two|starts?|today)\b", lc, re.I):
            continue
        if re.match(r"^[A-Za-z\s\'\-]{3,35}$", lc):
            uc_cands.append(lc)
    if uc_cands:
        cand = " ".join(uc_cands).strip()
        if len(cand) <= 35 and len(cand.split()) <= 5 and not any(len(w) > 18 for w in cand.split()):
            return cand.title()

    return ""


def extract_splash_info(image_bytes: bytes, page_num: int, db: InducksDb,
                        lines: Optional[List[str]] = None) -> Dict[str, any]:
    """
    Directly extracts title, printed code, and author signatures from the first page of a story.
    Avoids multi-column contamination from the table of contents.
    """
    import io
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size

    # 1. OCR page at full resolution: printed codes in margins ('D2024-125', 'IP-3626-4')
    # are very small; downscaling to 900px often misses them.
    # ('lines': pre-scanned text passed from the initial pass to avoid re-reading).
    if lines is None:
        lines = run_ocr_on_pil(img, max_dim=max(w, h))
    full_text = " ".join(lines)

    result = {
        "page_num": page_num,
        "title": "",
        "printed_code": "",
        "story_code": "",
        "plot": "",
        "writ": "",
        "art": "",
        "ink": "",
        "hero": "",
        "tags": {}
    }

    # 2. Extract printed code across all international conventions
    pc, sc = _extract_printed_code(full_text, db)
    if pc:
        result["printed_code"] = pc
    if sc:
        result["story_code"] = sc

    if not result["printed_code"]:
        result["printed_code"] = _extract_margin_printed_code(img, full_text, page_num)
    if result["printed_code"] and not result["story_code"]:
        resolved = _resolve_storycode_from_printed(result["printed_code"], lines, db)
        if resolved:
            result["story_code"] = resolved

    # 3. Extract authors (Italian, French, English, German)
    _extract_authors_into_result(full_text, result, db)

    # 4. Printed title & Inducks reconciliation
    printed_title = _extract_printed_title(lines)

    # If story_code is resolved, fetch official title from Inducks
    if result["story_code"]:
        det = db.get_story_details(result["story_code"])
        # Query title from stories table
        conn = db._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT title FROM stories WHERE storycode = ?", (result["story_code"],))
        t_row = cur.fetchone()
        if t_row and t_row[0]:
            # Entry title: printed title in the issue's language (xe10).
            packed_title = packed(t_row[0])
            if not printed_title and len(packed_title) >= 10:
                page_text = packed(" ".join(lines))
                if packed_title in page_text:
                    printed_title = t_row[0]
                else:
                    for i in range(len(lines)):
                        for j in range(i + 1, min(i + 4, len(lines) + 1)):
                            chunk = packed(" ".join(lines[i:j]))
                            if len(chunk) >= 8 and fuzzy_ratio(packed_title, chunk) >= 0.80:
                                printed_title = t_row[0]
                                break
                        if printed_title:
                            break
            result["title"] = printed_title
            result["hero"] = det["hero"]
            trans_name = extract_translator(lines, db=db)
            if trans_name:
                result["tags"]["trans"] = trans_name
            return result

    # Never guess storycode from a few words via `SELECT ... WHERE title LIKE '%two words%'`:
    # without a recognized printed code, leave storycode empty for manual review.
    # Likewise, never synthesize a title from top-of-page speech bubbles; keep the TOC title.
    result["title"] = printed_title

    # 5. Extract translator if present on splash page
    trans_name = extract_translator(lines, db=db)
    if trans_name:
        result["tags"]["trans"] = trans_name

    return result


def extract_translator(lines: List[str], db: Optional[InducksDb] = None) -> Optional[str]:
    """
    Extracts translator credit across international conventions:
    Vietnamese: 'Ngui dichVAN THANG', 'Nguoi dich DONG QUYNH', 'Nguidich VIETDUNG'
    Indonesian: 'Penerjemah: Bambang', 'Alih Bahasa: ...'
    European: 'Traduction : ...', 'Traduzione: ...', 'Translation: ...', 'Übersetzung: ...'
    """
    for line in lines:
        l_clean = line.strip()

        # Vietnamese: 'Nguoi dich', 'Ngui dich', 'Nguidich', 'Nguoidich'
        m_vn = re.search(r"\b(?:ngu[oò]i\s*d[iì]ch|ngui\s*dich|nguidich|nguoidich|d[iì]ch)\s*[:\-]?\s*([A-Za-zÀ-ỹ\s]+)", l_clean, re.I)
        if m_vn:
            raw = m_vn.group(1).strip()
            # Stop before English speech bubble noise or punctuation
            raw = re.split(r"[.?!:;,\(\)]|\b(?:huh|can't|look|folks)\b", raw, flags=re.I)[0].strip()
            if 2 <= len(raw) <= 30 and not any(ch in raw for ch in ["©", "@"]):
                clean_name = raw.title()
                if db:
                    res = db.resolve_person(clean_name)
                    if res and res[1]:
                        return res[1]
                return clean_name

        # Indonesian: 'Penerjemah', 'Alih Bahasa'
        m_id = re.search(r"\b(?:penerjemah|alih\s+bahasa|terjemahan)\s*[:\-]?\s*([A-Za-z\s]+)", l_clean, re.I)
        if m_id:
            raw = m_id.group(1).strip()
            raw = re.split(r"[.?!:;,]", raw)[0].strip()
            if 2 <= len(raw) <= 30:
                return raw.title()

        # European: 'Traduction', 'Trad.', 'Traducteur', 'Traduzione', 'Translation', 'Uebersetzung'
        m_eu = re.search(
            r"\b(?:traduct[il]on|traduct(?:eur|rice)|trad\.?|traduzione|traducci[oó]n|tradu[cç][aã]o|translation|[uü]bersetzung|vertaling)\s*[:\-]\s*([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'.\-\s]{1,45})",
            l_clean,
            re.I,
        )
        if m_eu:
            raw = m_eu.group(1).strip()
            raw = _TRAD_PREFIX_RE.sub("", raw)
            raw = re.split(r"[?!;,\n]|(?:\s+[-–—]\s+)|\s+(?:©|disney|sc[ée]nario|dessins?)\b", raw, flags=re.I)[0].strip(" -–:,.")
            if 2 <= len(raw) <= 40 and "disney" not in raw.lower():
                return raw

    return None


# Small credits printed along a panel or margin (often vertically), e.g.:
# "© Disney - Scénario : J. Seppälä - Dessin : C. Campanario Pineda - Traduction : M. Pirus".
CREDIT_ROLES = {
    "writ": r"sc[ée]nar[il]o|sceneggiatura|scenariusz|sc[eé]n[aá][rř]|testi|script|story|text|tekst|manus|forfatter|k[aä]sikirjoitus|yazan|сценарий",
    "plot": r"soggetto|plot|id[ée]e|fabuła",
    "art": r"dessins?|disegni|art|tegning(?:er)?|tegnere?|zeichnungen|piirros|rysunki|kresba|rajz|desen|çizen|рисунок",
    "ink": r"encrage|chine|inchiostr\w*|inks?|tusj|tusch|tusz",
    "col": r"colore?|colori|colours?|colors?|farben|farve|farge|v[äa]ri|kolor",
    "trans": r"traduct[il]on|traduct(?:eur|rice)|trad\.?|traduzione|traducci[oó]n|tradu[cç][aã]o|traducere|translation|[üu]bersetzung|vertaling|overs[æa]ttelse|oversettelse|[öo]vers[äa]ttning|suomennos|tłumaczenie|p[řr]eklad|ford[ií]t[aá]s|çeviri|перевод|ngu[oò]i\s*d[iì]ch|penerjemah",
}
_ROLE = re.compile(
    r"\b(" + "|".join(f"(?P<{k}>{v})" for k, v in CREDIT_ROLES.items()) + r")(?:\b|(?=[A-ZÀ-Ÿ]))\s*(?::|\b(?:di|de|by)\b)?\s*",
    re.I,
)
_EXPLICIT_CREDIT_SEP = re.compile(
    r"\b(?:" + "|".join(CREDIT_ROLES.values()) + r")\b\s*(?::|\b(?:di|de|by)\b)",
    re.I,
)


def parse_credits(lines: List[str]) -> Dict[str, List[str]]:
    """Parse credits from a line ('© Disney - Scénario ... - Dessin ... - Traduction ...') into
    a dict keyed by role (writ, plot, art, ink, col, trans) as printed."""
    found: Dict[str, List[str]] = {}
    for idx, line in enumerate(lines):
        if not _ROLE.search(line):
            continue
        marks = list(_ROLE.finditer(line))
        # Avoid speech-bubble false positives: require an explicit separator (':', 'di/de/by'),
        # >= 2 roles on the line, or '© / disney'.
        has_context = (
            len(marks) >= 2
            or bool(_EXPLICIT_CREDIT_SEP.search(line))
            or bool(re.search(r"©|disney", line, re.I))
        )
        if not has_context:
            continue
        for n, m in enumerate(marks):
            role = next(k for k, v in m.groupdict().items() if v)
            end = marks[n + 1].start() if n + 1 < len(marks) else len(line)
            names = line[m.end():end].strip(" -–:,.")
            if role == "trans":
                names = _TRAD_PREFIX_RE.sub("", names).strip(" -–:,.")
            if not names and n == len(marks) - 1 and idx + 1 < len(lines):
                nxt = lines[idx + 1].strip(" -–:,.")
                if nxt and not _ROLE.search(nxt) and len(nxt.split()) <= 5 and not re.search(r"[?!]", nxt):
                    names = nxt
            cleaned_names = [
                x.strip() for x in re.split(r"\s+(?:et|e|and|und|en|og|&)\s+|,", names)
                if x.strip()
                and len(x.strip()) >= 3
                and len(x.strip().split()) <= 5
                and not _SCAN_NOISE_RE.search(x)
                and not re.search(r"[?!]|\b(?:sotocolor|gfb\s*comics)\b", x, re.I)
            ]
            if cleaned_names:
                found.setdefault(role, []).extend(cleaned_names)
    trans = extract_translator(lines)
    if trans and "trans" not in found:
        found["trans"] = [trans]
    return found


def hero_from_header(lines: List[str], db: InducksDb, lang: str) -> str:
    """Hero printed with the title (xe12): character name in the first short lines at top of page."""
    from .character_detector import match_character

    langs = tuple(dict.fromkeys([lang, "en"]))
    for line in lines[:12]:
        cand = line.strip(" '\"-:,")
        if not cand or re.search(r"[?!]", cand):
            continue
        if re.search(r"\b(?:walt\s*disney|disney|panini)\b", cand, re.I):
            continue
        if 1 <= len(cand.split()) <= 6:
            m_in = re.match(r"^(.+?)\s+(?:in|dans|dalam|nel|in\s+der)\s+(.+)$", cand, re.I)
            target = m_in.group(1).strip(" '\"-") if m_in else cand
            code = next((c for l in langs if (c := db.resolve_hero(target, l))), "")
            if not code:
                _, code = match_character(target, langs=langs, db=db)
            if code:
                # If magazine header line yields 'MM', ignore it if another Inducks hero follows
                if code == "MM" and any(
                    (c2 := match_character(l, langs=langs, db=db)[1]) and c2 != "MM"
                    for l in lines[:8]
                ):
                    continue
                return code
    return ""


def known_title(lines: List[str], titles: List[str], head: int = 12) -> str:
    """Logo title of a recurring section matched against known publication titles in Inducks."""
    by_text = {}
    for t in titles:
        by_text.setdefault(packed(t), t)
    top = lines[:head]
    for i in range(len(top)):
        for j in range(i + 1, min(len(top), i + 6) + 1):
            text = packed(" ".join(top[i:j]))
            if len(text) >= 8 and text in by_text:
                return by_text[text]
    return ""


BRAND_WORDS = ("disney", "walt", "waltdisney", "presente", "presents")


def logo_title(lines: List[str], reference_text: str, head: int = 15) -> str:
    """Logo title from a story start page matched against another text in the issue (e.g. TOC)."""
    import difflib
    ref = packed(reference_text)
    words = [l for l in lines[:head]
             if not any(difflib.SequenceMatcher(None, packed(l), b).ratio() >= 0.7 for b in BRAND_WORDS)
             and len(l.split()) <= 4 and not re.search(r"[?!.,…]$", l.strip())]
    best = ""
    for i in range(len(words)):
        for j in range(i + 2, min(len(words), i + 8) + 1):
            text = " ".join(words[i:j])
            if len(packed(text)) >= 10 and packed(text) in ref and len(packed(text)) > len(packed(best)):
                best = text
    return best

