"""Credit parsing and Bolderbast creator formatting (xh7111, Dizni rule #294)."""

import re
from typing import Dict, List, Optional, Tuple

from ..db.inducks_db import InducksDb

# Disney comic credit line (e.g. "Disney - Scénario Y. Bos - Dessin M. Tortajada").
CREDIT_LINE = re.compile(r"disney.{0,6}(sc[ée]nario|dessin|story|art|testi|disegni|text|tekst)", re.I)

_AUTHOR_STOP_RE = re.compile(
    r"(?:\b|[-–—]\s*)(?:"
    r"disegn[io]|dessins?|art|pencils?|zeichnungen|tegning|"
    r"chine|inchiostr\w*|encrage|inks?|"
    r"supervis[il1]on[ea]?(?:\s+color[ei])?|"
    r"color[ei]?|colours?|colors?|farben|farve|"
    r"lettering|lettere|"
    r"traduzione|traduction|translation|"
    r"soggetto|sceneggiatura|(?:testi|sc[ée]nario|story|text)\s*(?:di|de|by|:)"
    r")\b",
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
_ROLE_NOISE_PREFIX_RE = re.compile(
    r"^(?:(?:e|et|and|und)\s+)?(?:chine|inchiostr\w*|matite|supervis[il1]on[ea]?(?:\s+color[ei])?)\s*(?:di|de|by|:)?\s*",
    re.I,
)
_SCAN_NOISE_RE = re.compile(r"\b(?:via|scan|scans|rip|thatguy|http|\.com|forum)\b", re.I)
_TRAD_PREFIX_RE = re.compile(r"^(?:uct[il]on|duct[il]on|tion)\s*[:\-]?\s*", re.I)
_PUB_PROV_CACHE: Dict[int, Optional[re.Pattern]] = {}

CREDIT_ROLES = {
    "writ": r"sc[ée]nar[il]o|sceneggiatura|scenariusz|sc[eé]n[aá][rř]|testi|script|story|text|tekst|manus|forfatter|k[aä]sikirjoitus|yazan|сценарий",
    "plot": r"soggetto|plot|id[ée]e|fabuła",
    "art": r"dessins?|disegni|art|tegning(?:er)?|tegnere?|zeichnungen|piirros|rysunki|kresba|rajz|desen|çizen|рисунок",
    "ink": r"encrage|chine|inchiostr\w*|inks?|tusj|tusch|tusz",
    "col": r"(?<!supervisione\s)(?<!supervisone\s)(?:colore?|colori|colours?|colors?|farben|farve|farge|v[äa]ri|kolor)",
    "trans": r"traduct[il]on|traduct(?:eur|rice)|trad\.?|traduzione|traducci[oó]n|tradu[cç][aã]o|traducere|translation|[üu]bersetzung|vertaling|overs[æa]ttelse|oversettelse|[öo]vers[äa]ttning|suomennos|tłumaczenie|p[řr]eklad|ford[ií]t[aá]s|çeviri|перевод|ngu[oò]i\s*d[iì]ch|penerjemah",
}
_ROLE = re.compile(
    r"\b(" + "|".join(f"(?P<{k}>{v})" for k, v in CREDIT_ROLES.items()) + r")(?:\b|(?-i:(?=[A-ZÀ-Ÿ])))\s*(?::|\b(?:di|de|by)\b)?\s*",
    re.I,
)
_EXPLICIT_CREDIT_SEP = re.compile(
    r"\b(?:" + "|".join(CREDIT_ROLES.values()) + r")\b\s*(?::|\b(?:di|de|by)\b)",
    re.I,
)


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
            pat = re.compile(r"\s*[-–—:,]?\s*(?:" + "|".join(sorted(set(terms), key=len, reverse=True)) + r")\b", re.I)
    except Exception:
        pass
    _PUB_PROV_CACHE[key] = pat
    return pat


def _clean_author_field(raw_text: str, db: Optional[InducksDb]) -> str:
    """Clean an OCR author field (attached role labels, provenance, studios, noise)."""
    if not raw_text:
        return ""
    raw_text = _ROLE_NOISE_PREFIX_RE.sub("", raw_text.strip())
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
    raw_text = _ROLE_NOISE_PREFIX_RE.sub("", raw_text.strip())
    return raw_text.strip(" -–:,.")


def resolve_creator_names(names: List[str], db: Optional[InducksDb]) -> Tuple[str, str]:
    """Resolve a list of creator names to Bolderbast (col_code, tag_value)."""
    codes: List[str] = []
    fulls: List[str] = []
    for name in names:
        res = db.resolve_person(name) if db else None
        if res and len(res[0]) <= 4 and res[0] != res[1] and not res[0].isdigit():
            codes.append(res[0])
        else:
            fulls.append(res[1] if res else name)
    if codes and not fulls:
        return (codes[0], "") if len(codes) == 1 else ("->", ",".join(codes))
    if codes or fulls:
        return "->", ",".join(codes + fulls)
    return "", ""


def resolve_creators(text: str, db: InducksDb) -> Tuple[str, str]:
    """Split multi-creator strings and resolve via InducksDb per Bolderbast (xh7111)."""
    if not text:
        return "", ""
    from .toc_detector import clean_studio
    cleaned = _ROLE_NOISE_PREFIX_RE.sub("", text.strip())
    cleaned = _AUTHOR_PREFIX_RE.sub("", cleaned.strip())
    raw_names = [clean_studio(x.strip()) for x in re.split(r"\s+(?:e|ed|&|and|et)\s+|,", cleaned) if x.strip()]
    return resolve_creator_names(raw_names, db) if raw_names else ("", "")


def _assign_role_creators(result: Dict[str, any], role: str, names: List[str], db: InducksDb) -> None:
    """Resolve Inducks codes/names for an author list and populate fixed column or tag."""
    col, tag_val = resolve_creator_names(names, db)
    if col and not tag_val:
        result[role] = col
        result["tags"].pop(role, None)
    elif col or tag_val:
        result[role] = col or "->"
        result["tags"][role] = tag_val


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
        r"\b(?:disegni(?:\s+e\s+(?:supervis[il1]on[ea]\s+color[ei]|chine?|inchiostr\w*|matite))?|chine|dessins?(?:\s+et\s+encrage)?|art|pencils|zeichnungen)\s*(?:di|de|by|:)\s*([^\n]{3,65})",
        full_text,
        re.IGNORECASE,
    )
    if m_art:
        a_raw = _clean_author_field(m_art.group(1), db)
        a_raw = _ROLE_NOISE_PREFIX_RE.sub("", a_raw)
        a_raw = re.sub(r"\b(?:e\s+)?(?:chine|inchiostr\w*|matite|supervisione(?:\s+colori)?)\b", "", a_raw, flags=re.I).strip(" -–:,.")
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


def extract_translator(lines: List[str], db: Optional[InducksDb] = None) -> Optional[str]:
    """Extract translator name from OCR lines."""
    for line in lines:
        l_clean = line.strip()

        m_vn = re.search(r"\b(?:ngu[oò]i\s*d[iì]ch|ngui\s*dich|nguidich|nguoidich|d[iì]ch)\s*[:\-]?\s*([A-Za-zÀ-ỹ\s]+)", l_clean, re.I)
        if m_vn:
            raw = m_vn.group(1).strip()
            raw = re.split(r"[.?!:;,\(\)]|\b(?:huh|can't|look|folks)\b", raw, flags=re.I)[0].strip()
            if 2 <= len(raw) <= 30 and not any(ch in raw for ch in ["©", "@"]):
                clean_name = raw.title()
                if db:
                    res = db.resolve_person(clean_name)
                    if res and res[1]:
                        return res[1]
                return clean_name

        m_id = re.search(r"\b(?:penerjemah|alih\s+bahasa|terjemahan)\s*[:\-]?\s*([A-Za-z\s]+)", l_clean, re.I)
        if m_id:
            raw = m_id.group(1).strip()
            raw = re.split(r"[.?!:;,]", raw)[0].strip()
            if 2 <= len(raw) <= 30:
                return raw.title()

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


def parse_credits(lines: List[str]) -> Dict[str, List[str]]:
    """Parse credits from a line ('© Disney - Scénario ... - Dessin ... - Traduction ...') into
    a dict keyed by role (writ, plot, art, ink, col, trans) as printed."""
    found: Dict[str, List[str]] = {}
    for idx, line in enumerate(lines):
        if not _ROLE.search(line):
            continue
        marks = list(_ROLE.finditer(line))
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
            names = _ROLE_NOISE_PREFIX_RE.sub("", names).strip(" -–:,.")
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
