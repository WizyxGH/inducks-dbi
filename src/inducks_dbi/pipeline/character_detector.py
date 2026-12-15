"""
Character appearance (xapp) and hero detector from OCR transcripts.
Uses Inducks character database, language-specific name dictionaries,
and dialogue analysis to detect Disney character appearances.
"""
from collections import defaultdict
import re
from typing import Dict, List, Set, Tuple, Optional

_HONORIFIC_PREFIXES = (
    "uncle", "oncle", "onkel", "zio", "zia", "nonna", "oma", "grand-mere", "grand mere",
    "les", "die", "der", "das", "the", "i", "il", "o", "θείος", "θεια",
)
_GENERIC_SINGLE_WORDS = {
    "duck", "mouse", "maus", "goose", "wolf", "bear", "cat", "dog", "boy", "boys",
    "papero", "papera", "cane", "gatto", "lupo", "ντακ", "μαους", "λυκοι",
}

# Regex to strip running magazine headers that repeat the magazine title on every page
RUNNING_HEADER_REGEX = re.compile(
    r"^(?:topolino(?:\s*n\.?\s*\d+|\s*\d+)?|\d+\s*topolino|panini\s*comics|journal\s+de\s+mickey|mickey\s*magazine|micky\s*maus|donald\s*duck)$",
    re.I
)

_DB_PATTERNS_CACHE: Dict[str, List[Tuple[re.Pattern, str]]] = {}


def _expand_character_variants(clean_name: str) -> List[str]:
    """Generate variants of an Inducks character name (full name + first name/nickname without particle)."""
    variants = [clean_name]
    words = clean_name.split()
    if len(words) >= 2:
        if words[0] in _HONORIFIC_PREFIXES and len(" ".join(words[1:])) >= 5:
            variants.append(" ".join(words[1:]))
        if len(words[0]) >= 5 and words[0] not in _HONORIFIC_PREFIXES and words[0] not in _GENERIC_SINGLE_WORDS:
            if words[-1] in {"duck", "mouse", "maus", "gans", "ντακ", "μαους"}:
                variants.append(words[0])
    return variants


def get_patterns_for_lang(lang: str, db=None) -> List[Tuple[re.Pattern, str]]:
    """
    Construit dynamiquement les regex de détection de personnages pour la langue donnée
    à partir de la table Inducks `characters` (toutes variantes confondues).
    """
    lang_key = "*" if not lang or lang == "*" else lang.lower().split("-")[0]
    if lang_key in _DB_PATTERNS_CACHE:
        return _DB_PATTERNS_CACHE[lang_key]

    by_code: Dict[str, Set[str]] = defaultdict(set)
    try:
        if db is None:
            from ..db.inducks_db import InducksDb
            db = InducksDb()
        conn = db._get_conn()
        if conn:
            base_sql = """
                SELECT c.charactercode, c.charactername
                FROM characters c
                JOIN (
                    SELECT charactercode
                    FROM storyheroes
                    GROUP BY charactercode
                    HAVING COUNT(*) >= 15
                ) sh ON c.charactercode = sh.charactercode
            """
            if lang_key == "*":
                rows = conn.execute(base_sql).fetchall()
            else:
                rows = conn.execute(base_sql + " WHERE LOWER(c.lang) = ? OR LOWER(c.lang) LIKE ?", (lang_key, f"{lang_key}-%")).fetchall()

            from ..accents import plain
            for ccode, cname in rows:
                if ccode in ("Walt Disney", "Disney", "Panini", "--"):
                    continue
                cname_clean = re.sub(r"[,'’\-]+", " ", plain(cname)).strip()
                cname_clean = re.sub(r"\s+", " ", cname_clean)
                if len(cname_clean) < 4 or re.search(r"[^\w\s]", cname_clean):
                    continue
                for variant in _expand_character_variants(cname_clean):
                    if len(variant) >= 4 and variant not in _GENERIC_SINGLE_WORDS:
                        by_code[ccode].add(variant)
    except Exception:
        pass

    patterns: List[Tuple[re.Pattern, str]] = []
    for ccode, variants in by_code.items():
        ordered = sorted(variants, key=len, reverse=True)
        alt = "|".join(re.escape(v).replace(r"\ ", r"\s+") for v in ordered)
        patterns.append((re.compile(rf"\b(?:{alt})\b", re.I), ccode))

    _DB_PATTERNS_CACHE[lang_key] = patterns
    return patterns


def match_character(
    text: str,
    langs: Optional[Tuple[str, ...]] = None,
    fullmatch: bool = False,
    db=None,
) -> Tuple[Optional[re.Match], str]:
    """Cherche un personnage Inducks connu dans `text` (toutes langues si `langs` est omis)."""
    from ..accents import plain
    norm = re.sub(r"[,'’\-]+", " ", plain(text)).strip()
    if not norm:
        return None, ""
    target_langs = langs if langs else ("*",)
    for l_code in target_langs:
        for pat, code in get_patterns_for_lang(l_code, db=db):
            m = pat.fullmatch(norm) if fullmatch else pat.search(norm)
            if m:
                return m, code
    return None, ""


def extract_story_dialogue(page_lines_dict: Dict[int, List[str]], start_page: int, num_pages: int) -> str:
    """
    Assembles dialogue text across the pages of a story, stripping running headers and footers.
    """
    cleaned: List[str] = []
    end_page = start_page + num_pages
    for p in range(start_page, end_page):
        lines = page_lines_dict.get(p, [])
        for idx, line in enumerate(lines):
            l_str = line.strip()
            if not l_str:
                continue
            # Strip running magazine headers (e.g. "TOPOLINO 3704" or "3704 TOPOLINO")
            l_str = re.sub(r"\bTOPOLINO\s*\d{3,5}\b", "", l_str, flags=re.I).strip()
            l_str = re.sub(r"\b\d{3,5}\s*TOPOLINO\b", "", l_str, flags=re.I).strip()
            if not l_str:
                continue

            # Running header alone at the very top of a page (first 3 lines)
            if idx <= 2 and re.match(r"^(?:topolino|journal\s+de\s+mickey|micky\s*maus)$", l_str, re.I):
                continue
            if RUNNING_HEADER_REGEX.match(l_str):
                continue
            if re.match(r"^\d{1,3}$", l_str):  # Standalone page number
                continue
            cleaned.append(l_str)
    return " ".join(cleaned)


def detect_characters_for_story(
    page_lines_dict: Dict[int, List[str]],
    start_page: int,
    num_pages: int,
    lang: str = "it",
    current_hero: str = "",
    min_count: Optional[int] = None,
    db=None,
) -> Tuple[str, List[str]]:
    """
    Scans the OCR lines of a story to detect primary hero and character appearances (xapp).
    Returns (hero_code, [xapp_codes_sorted]).
    """
    dialogue = extract_story_dialogue(page_lines_dict, start_page, num_pages)
    if not dialogue:
        return current_hero, []

    from ..accents import plain
    dialogue_norm = re.sub(r"[,'’\-]+", " ", plain(dialogue))
    patterns = get_patterns_for_lang(lang, db=db)
    counts: Dict[str, int] = {}

    for pat, code in patterns:
        matches = len(pat.findall(dialogue_norm))
        if matches > 0:
            counts[code] = counts.get(code, 0) + matches

    if not counts:
        return current_hero, []

    # Sort characters by frequency
    sorted_chars = sorted(counts.items(), key=lambda x: x[1], reverse=True)

    if min_count is None:
        thresh = 1 if num_pages <= 2 else 2
    else:
        thresh = min_count

    hero = current_hero.strip() if current_hero else "--"

    xapp: List[str] = []
    if hero and hero != "--":
        xapp.append(hero)
    for code, cnt in sorted_chars:
        # Major characters can pass with 1 mention if story is modest length
        if cnt >= thresh or (num_pages <= 10 and cnt >= 1 and code in {"DD", "DA", "US", "FE", "GO", "MI", "PL", "PB", "PE", "GY", "GL", "PK", "BB", "MM"}):
            if code not in xapp:
                xapp.append(code)

    # Sort xapp alphabetically for standard Bolderbast consistency
    xapp.sort()
    return hero, xapp
