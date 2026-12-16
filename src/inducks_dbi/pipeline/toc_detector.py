"""Universal Table of Contents (TOC) Detector and Parser.

Replaces single-language (Italian Topolino) assumptions with structural, pattern-based
and multi-lingual TOC detection across French, Italian, German, Dutch, and English Disney comics:
- Autonomous TOC page identification based on forward page-number density (no mandatory keyword).
- Multi-lingual keyword recognition (Sommaire, Au menu, Inhoud, Inhalt, Contents, Sommario...).
- Multi-lingual story & editorial categorisation (BD, Comic, Strip, Storie, Article, Dossier, Jeux, Quiz...).
- Multi-lingual author credit extraction (Scénario / Dessin / Couleurs, Storia / Disegni, Text / Zeichnungen...).
- Adaptive multi-column & mosaic layout handling.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ParsedTocItem:
    """Represents a single entry parsed from a Table of Contents page."""
    item_type: str        # "story", "article", "gag", "game", "illustration", "other"
    start_page: int
    title: str
    writer: str = ""
    artist: str = ""
    color: str = ""
    part: Optional[int] = None
    subseries: str = ""


# Backward-compatible alias
ParsedSommarioItem = ParsedTocItem


@dataclass
class TocResult:
    toc_pages: List[int]
    items: List[ParsedTocItem] = field(default_factory=list)


# Backward-compatible alias
SommarioResult = TocResult


# Universal multilingual TOC keywords (used for bonus confidence scoring)
TOC_KEYWORDS = {
    # French
    "SOMMAIRE", "AU SOMMAIRE", "TABLE DES MATIERES", "TABLE DES MATIÈRES",
    "AU MENU", "DANS CE NUMERO", "DANS CE NUMÉRO", "LES HISTOIRES", "BD DU NUMERO",
    # Italian
    "SOMMARIO", "INDICE", "STORIE A FUMETTI", "SERVIZI E RUBRICHE", "I CONTENUTI",
    # German
    "INHALT", "INHALTSVERZEICHNIS", "COMICS IN DIESEM HEFT", "DAS HEFT", "IN DIESEM HEFT",
    # Dutch
    "INHOUD", "STRIPS IN DIT NUMMER", "IN DIT NUMMER",
    # English
    "CONTENTS", "TABLE OF CONTENTS", "INSIDE THIS ISSUE", "STORIES IN THIS ISSUE",
    # Spanish / Portuguese
    "SUMARIO", "SUMÁRIO", "CONTENIDO", "ÍNDICE", "INDICE",
    # Scandinavian / Finnish
    "INNEHALL", "INNEHÅLL", "INDHOLD", "INNHOLD", "SISÄLLYS",
    # Polish / Czech / Hungarian
    "SPIS TRESCI", "SPIS TREŚCI", "OBSAH", "TARTALOM",
    # Greek / Russian / Vietnamese / Indonesian
    "ΠΕΡΙΕΧΟΜΕΝΑ", "СОДЕРЖАНИЕ", "MỤC LỤC", "MUC LUC", "DAFTAR ISI",
}

# Editorial noise & filler exclusions
EXCLUDED_KEYWORDS = [
    "BARZE", "BARZELLETTE", "POSTA", "AGENDA", "SPORT", "ABONNEZ-VOUS", "ABBONAMENTI",
    "PRIMO PIANO IN ARRIVO", "TOPOLINO MAGAZINE", "STIAMO IN CONTATTO", "CLUB MICKEY",
    "SOMMARIO", "SOMMAIRE", "TABLE DES MATIERES", "INHALT", "INHOUD", "CONTENTS",
    "PROCHAIN NUMERO", "PROCHAIN NUMÉRO", "PROSSIMO NUMERO", "NACHSTE FOLGE",
    "ORDER FORM", "BULLETIN D'ABONNEMENT", "REGOLAMENTO", "TOYSCENTER"
]

# Patterns for page number extraction at line start, inline or line end
PAGE_PATTERN = re.compile(
    r"""
    (?:
        # Prefix notation: P. 12, Page 12, Pag. 12, S. 12, Blz. 12, Str. 12, Hal. 12, etc.
        \b(?:P(?:AG|ÁC|AC|AO|A0|A|O|RA|AGE)?\.?\s*|SEITE\s*|S\.\s*|BLZ\.?\s*|STR\.?\s*|SIVU\s*|TRANG\s*|HAL\.?\s*|ΣΕΛ\.?\s*|СТР\.?\s*)(\d{1,3})\b
        |
        # Bare number at start of line: '12 Titre...' or '12 - Titre...'
        ^(\d{1,3})\s*[-–—:.]?\s+
        |
        # Suffix notation at end of line: '... Titre - 12' or '... Titre p. 12'
        [-–—:.]\s*(?:P(?:AG|AGE)?\.?\s*|STR\.?\s*|S\.?\s*)?(\d{1,3})$
    )
    """,
    re.IGNORECASE | re.VERBOSE
)

# Author credit regexes for multiple languages
WRITER_RE = re.compile(
    r"\b(?:"
    r"SC[EÉ]NARIO|TEXTES?|HISTOIRE\s+DE|"                      # FR
    r"STORIA(?:\s+DI)?|TESTI(?:\s+DI)?|SCENEGGIATURA(?:\s+DI)?|" # IT
    r"TEXT(?:\s+VON)?|SKRIPT(?:\s+VON)?|AUTOR|"               # DE
    r"SCENARIO|TEKST|"                                         # NL
    r"WRITTEN\s+BY|STORY\s+BY|WRITER|SCRIPT\s+BY|"            # EN
    r"GUI[ÓO]N|ROTEIRO|"                                       # ES / PT
    r"MANUS|K[ÄA]SIKIRJOITUS|"                                 # DA/SV/NO/FI
    r"SCENARIUSZ|ΣΕΝΑΡΙΟ"                                      # PL / EL
    r")\s*[:\-–]?\s*",
    re.IGNORECASE
)

ARTIST_RE = re.compile(
    r"\b(?:"
    r"DESSINS?|ILLUSTRATIONS?|"                                # FR
    r"DISEGNI(?:\s+DI)?|CHINE(?:\s+DI)?|INCHIOSTRI(?:\s+DI)?|" # IT
    r"ZEICHNUNGEN(?:\s+VON)?|ZEICHNER|BILDER|"                 # DE
    r"TEKENINGEN(?:\s+VAN)?|TEKENAAR|"                         # NL
    r"ART(?:\s+BY)?|DRAWINGS?\s+BY|PENCILS?\s+BY|ARTIST|"     # EN
    r"DIBUJOS|DESENHOS|"                                       # ES / PT
    r"TEGNINGER|TECKNINGAR|PIIRROKSET|"                        # DA/NO/SV/FI
    r"RYSUNKI|ΣΧΕΔΙΟ"                                          # PL / EL
    r")\s*[:\-–]?\s*",
    re.IGNORECASE
)

COLOR_RE = re.compile(
    r"\b(?:"
    r"COULEURS?|"                                              # FR
    r"COLORI(?:\s+DI)?|COLORE(?:\s+DI)?|"                     # IT
    r"FARBEN(?:\s+VON)?|KOLORIERUNG|"                         # DE
    r"KLEUREN|"                                                # NL
    r"COLORS?(?:\s+BY)?|COLOURS?(?:\s+BY)?|"                  # EN
    r"COLORES|CORES|FARVER|F[ÄA]RG|V[ÄA]RIT|KOLORY"           # ES/PT/Scand/FI/PL
    r")\s*[:\-–]?\s*",
    re.IGNORECASE
)

PART_RE = re.compile(
    r"\b(?:"
    r"(?:[EÉ]PISODE|PARTE|PARTIE|PART|TEIL|DEEL|CAPITOLO)\s*(\d+)|"
    r"(?:1ER|1[EÈ]RE|1°|PRIMO|PREMIER)\s+[EÉ]PISODE|"
    r"(?:2E|2[EÈ]ME|2°|SECONDO|DEUXI[EÈ]ME)\s+[EÉ]PISODE|"
    r"(?:3E|3[EÈ]ME|3°|TERZO|TROISI[EÈ]ME)\s+[EÉ]PISODE"
    r")\b",
    re.IGNORECASE
)


def clean_studio(text: str) -> str:
    """Removes coloring/production studio watermarks and trailing parentheses."""
    if not text:
        return ""
    t = re.sub(r"\s*\(?(?:GFB\s*Comics|Sotocolor|Arancia\s*Studio|Studio\s+\w+)\)?", "", text, flags=re.IGNORECASE)
    t = re.sub(r"\s*\([^)]*$", "", t)
    t = re.sub(r"\b(?:contatti|contacts?)\b", "", t, flags=re.IGNORECASE)
    return t.strip(" -–:,.")


# Editorial / article title patterns across languages (used to distinguish articles from comic stories)
ARTICLE_TITLE_RE = re.compile(
    r"\b(?:"
    r"[lh]['’]?\s*actu|actu(?:alit[eé]s?)?|focus|dossier|interview|cin[eé]ma|films?|musique|"
    r"s[eé]ries?|livres?|mangas?|jeux?\s*vid[eé]o|shopping|news|rubriques?|reportages?|"
    r"portraits?|en\s+bref|courrier|abonnement|pixels|tendance|top\s*\d+|guide|critique|"
    r"coulisses|making[\s-]of|servizi|rubriche|redazionale|articolo|artikelen|bezoek|"
    r"nachrichten|bericht|leserbriefe|gewinnspiel|des\s+[eé]toiles\s+plein\s+les\s+yeux|"
    r"[eé]toiles\s+des\s+plein|monstrueusement\s+bon|le\s*courrier|"
    r"loisirs?(?:\s+cr[eéil1]atifs?)?|bricolage|atelier|recettes?|diy|crafts?|basteln|ricette"
    r")\b",
    re.IGNORECASE
)


def is_excluded_article(title: str) -> bool:
    """Determines whether a TOC item is an administrative/filler section not indexed in DBI."""
    t_up = title.upper()
    return any(kw in t_up for kw in EXCLUDED_KEYWORDS)


def score_toc_page(lines: List[str], page_num: int, total_pages: int) -> float:
    """
    Computes a structural likelihood score (0.0 to 1.0+) indicating if a page is a Table of Contents.
    Based on forward page-number density and layout structure without relying strictly on keywords.
    """
    if not lines or page_num > 15:
        return 0.0

    forward_pages = set()
    for line in lines:
        for m in PAGE_PATTERN.finditer(line):
            num_str = m.group(1) or m.group(2) or m.group(3)
            if num_str and num_str.isdigit():
                val = int(num_str)
                if page_num < val <= min(total_pages + 2, 450):
                    forward_pages.add(val)

    # 3 or more distinct forward-pointing page references is a strong indicator of a TOC
    score = len(forward_pages) * 0.25

    # Check for keyword bonus in the page text (accent-insensitive)
    from ..accents import plain
    text_upper = " ".join(lines[:15]).upper()
    text_plain = plain(text_upper).upper()
    if any(kw in text_upper or kw in text_plain for kw in TOC_KEYWORDS):
        score += 0.6

    return score


def _is_hero_prefix(text: str) -> bool:
    """Check if a prefix before '-' / ':' is a known character name in Inducks."""
    from .character_detector import match_character
    m, _ = match_character(text, fullmatch=True)
    return m is not None


def parse_toc_texts(page_texts: List[Tuple[int, List[str]]]) -> List[ParsedTocItem]:
    """
    Parses OCR text blocks from one or more TOC pages into structured items.
    Handles French, Italian, German, Dutch, and English comic and article formats.
    """
    raw_items: List[ParsedTocItem] = []

    for p_num, lines in page_texts:
        current_section = "story"
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            line_upper = line.upper()

            # Section headers (only if the line does not begin with a page reference)
            is_page_line = PAGE_PATTERN.search(line) or re.match(r"^(?:P\.\s*|PAGE\s*)?\d{1,3}\b", line, re.IGNORECASE)
            if not is_page_line:
                if any(k in line_upper for k in ("STORIE A FUMETTI", "BANDES DESSINÉES", "BANDES DESSINEES", "LES HISTOIRES", "COMICS", "STRIPS", "HISTORIETAS", "QUADRINHOS", "KOMIKSY", "ΙΣΤΟΡΙΕΣ")):
                    current_section = "story"
                    i += 1
                    continue
                if any(k in line_upper for k in ("SERVIZI", "RUBRIQUE", "DOSSIER", "MAGAZINE", "ARTICLES", "ARTÍCULOS", "ARTIGOS", "ARTYKULY", "ARTYKUŁY", "RUBRIKEN")):
                    current_section = "article"
                    i += 1
                    continue
                if any(k in line_upper for k in ("JEUX", "GIOCHI", "RÄTSEL", "PUZZLES", "GAMES", "JUEGOS", "JOGOS", "SPELLETJES", "OPGAVER", "PYSSEL", "ZAGADKI")):
                    current_section = "game"
                    i += 1
                    continue

            # 1. French / Modern Compact format: 'P.12 BD Mickey', 'P.14 GAG Donald', '12 - Donald'
            fr_match = re.match(r"^(?:P\.\s*|PAGE\s*)(\d{1,3})\s*(.*)$", line, re.IGNORECASE)
            if not fr_match:
                fr_match = re.match(r"^(\d{1,3})\s*[-–—:.]\s*(.*)$", line)

            if fr_match:
                start_p = int(fr_match.group(1))
                rest = fr_match.group(2).strip(" .,:-")
                if 2 <= start_p <= 450 and rest:
                    kind_m = re.match(r"^(BD|GAG|JEU|JEUX|QUIZ|DOSSIER|REPORTAGE|HISTOIRE)\b\s*(.*)$", rest, re.IGNORECASE)
                    if kind_m:
                        prefix_kind = kind_m.group(1).upper()
                        clean_title = kind_m.group(2).strip() or rest
                        itype = "story" if prefix_kind in ("BD", "GAG", "HISTOIRE") else ("game" if prefix_kind in ("JEU", "JEUX", "QUIZ") else "article")
                    else:
                        clean_title = rest
                        itype = "article" if ARTICLE_TITLE_RE.search(clean_title) else current_section

                    # Strip hero prefix if separated by dash (e.g. 'Mickey - Un tir parfait' -> 'Un tir parfait')
                    m_hero_dash = re.match(r"^(.+?)\s*[-–—:]\s*(.+)$", clean_title)
                    if m_hero_dash and _is_hero_prefix(m_hero_dash.group(1)):
                        clean_title = m_hero_dash.group(2).strip()

                    if not is_excluded_article(clean_title):
                        raw_items.append(ParsedTocItem(
                            item_type=itype,
                            start_page=start_p,
                            title=clean_title,
                        ))
                    i += 1
                    continue

            # 2. Italian / German / Multi-line format: page number on its own line followed by title and credits
            p_match = PAGE_PATTERN.search(line)
            if p_match:
                p_str = p_match.group(1) or p_match.group(2) or p_match.group(3)
                start_p = int(p_str)
                # Remainder of line after page match
                inline_rest = line.replace(p_match.group(0), "").strip(" -–—:.")
                if 2 <= start_p <= 450 and start_p > p_num:
                    title_parts = [inline_rest] if inline_rest else []
                    writer, artist, color = "", "", ""
                    part_num = None

                    j = i + 1
                    while j < min(len(lines), i + 14):
                        next_line = lines[j].strip()
                        next_upper = next_line.upper()

                        # Stop if another page number or section header appears
                        if PAGE_PATTERN.search(next_line) or any(k in next_upper for k in ["STORIE A FUMETTI", "SERVIZI", "AU SOMMAIRE"]):
                            break

                        # Check for writer credit
                        m_w = WRITER_RE.search(next_line)
                        if m_w:
                            w_part = next_line[m_w.end():].split("-")[0].strip()
                            writer = clean_studio(w_part)
                            # Check if artist is on the same line
                            m_a = ARTIST_RE.search(next_line)
                            if m_a:
                                artist = clean_studio(next_line[m_a.end():].strip())
                            j += 1
                            continue

                        # Check for artist credit
                        m_a = ARTIST_RE.search(next_line)
                        if m_a:
                            a_tail = re.sub(
                                r"^(?:(?:e|et|and|und)\s+)?(?:chine|inchiostr\w*|matite|supervis[il1]on[ea]?(?:\s+color[ei])?)\s*(?:di|de|by|:)?\s*",
                                "",
                                next_line[m_a.end():].strip(),
                                flags=re.IGNORECASE,
                            )
                            artist = clean_studio(a_tail)
                            j += 1
                            continue

                        # Check for colorist credit
                        m_c = COLOR_RE.search(next_line)
                        if m_c:
                            color = clean_studio(next_line[m_c.end():].strip())
                            j += 1
                            continue

                        # Check for part number
                        m_part = PART_RE.search(next_line)
                        if m_part:
                            if m_part.group(1):
                                part_num = int(m_part.group(1))
                            elif "1" in m_part.group(0) or "PRIMO" in next_upper or "PREMIER" in next_upper:
                                part_num = 1
                            elif "2" in m_part.group(0) or "SECONDO" in next_upper or "DEUXI" in next_upper:
                                part_num = 2
                            elif "3" in m_part.group(0) or "TERZO" in next_upper or "TROISI" in next_upper:
                                part_num = 3
                            j += 1
                            continue

                        # Ignore studio tags & marketing noise
                        if any(s in next_upper for s in ["GFBCOMICS", "SOTOCOLOR", "RELEASED BY", "A SETTIMANA"]):
                            j += 1
                            continue

                        # Append title line
                        if len(next_line) >= 2:
                            title_parts.append(next_line)
                        j += 1

                    title = " ".join(title_parts).strip()
                    title = clean_studio(title)
                    title = re.sub(r"\s+[-–—:,]\s*$", "", title)
                    title = re.sub(r"^[-–—:,/]\s*", "", title)
                    title = re.sub(r"\s+", " ", title).strip()

                    if any(g in title.upper() for g in ["JEUX", "GIOCHI", "RÄTSEL"]):
                        item_type = "game"
                    elif writer or artist or part_num is not None:
                        item_type = "story"
                    else:
                        item_type = current_section

                    if title and not is_excluded_article(title):
                        raw_items.append(ParsedTocItem(
                            item_type=item_type,
                            start_page=start_p,
                            title=title,
                            writer=writer,
                            artist=artist,
                            color=color,
                            part=part_num
                        ))
                    i = j
                    continue

            i += 1

    # Reattribute misplaced credits from adjacent editorial entries
    for idx_it, r_it in enumerate(raw_items):
        if r_it.item_type != "story" and (r_it.artist or r_it.color):
            for prev_it in reversed(raw_items[:idx_it]):
                if prev_it.item_type == "story" and (not prev_it.artist or not prev_it.color):
                    if not prev_it.artist and r_it.artist:
                        prev_it.artist = r_it.artist
                    if not prev_it.color and r_it.color:
                        prev_it.color = r_it.color
                    break
            r_it.artist = ""
            r_it.color = ""

    # Deduplicate by start page (prioritize stories)
    seen_pages: Dict[int, ParsedTocItem] = {}
    for it in sorted(raw_items, key=lambda x: x.start_page):
        if is_excluded_article(it.title):
            continue
        if it.start_page in seen_pages:
            prev = seen_pages[it.start_page]
            if prev.item_type != "story" and it.item_type == "story":
                seen_pages[it.start_page] = it
            elif it.item_type == "story" and len(it.title) > len(prev.title):
                seen_pages[it.start_page] = it
        else:
            seen_pages[it.start_page] = it

    final_items = list(seen_pages.values())
    final_items.sort(key=lambda x: x.start_page)
    return final_items


# Backward-compatible function alias
parse_sommario_texts = parse_toc_texts


def _count_forward_refs(lines: List[str], page_num: int, total_pages: int) -> int:
    """Count distinct forward-pointing page references in OCR lines."""
    refs = set()
    max_p = min(max(total_pages, 50) + 2, 450)
    for line in lines:
        for m in PAGE_PATTERN.finditer(line):
            num_str = m.group(1) or m.group(2) or m.group(3)
            if num_str and num_str.isdigit():
                val = int(num_str)
                if page_num < val <= max_p:
                    refs.add(val)
    return len(refs)


def _boxes_to_lines(boxes: List[Tuple[float, float, float, float, str]]) -> List[str]:
    """Merge OCR boxes sharing a horizontal row inside one column, top-to-bottom."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
    rows: List[List[Tuple[float, float, float, float, str]]] = []
    for box in ordered:
        yc = (box[1] + box[3]) / 2.0
        if rows:
            prev_yc = sum((b[1] + b[3]) / 2.0 for b in rows[-1]) / len(rows[-1])
            if abs(yc - prev_yc) <= 0.012:
                rows[-1].append(box)
                continue
        rows.append([box])
    return [" ".join(b[4] for b in sorted(row, key=lambda b: b[0])).strip() for row in rows]


def split_boxes_into_columns(
    boxes: List[Tuple[float, float, float, float, str]],
    page_num: int = 1,
    total_pages: int = 200,
) -> List[List[str]]:
    """Universally split multi-column TOC OCR boxes (2+ columns, any language) by vertical gutter."""
    if len(boxes) < 6:
        return []

    def _split_region(
        region: List[Tuple[float, float, float, float, str]],
        x_lo: float,
        x_hi: float,
        depth: int = 0,
    ) -> List[List[Tuple[float, float, float, float, str]]]:
        span = x_hi - x_lo
        if depth >= 2 or len(region) < 6 or span < 0.35:
            return [region]

        best = None  # (crossing_count, -min_refs, x_split, left_boxes, right_boxes)
        max_cross = max(2, int(0.12 * len(region)))
        for step in range(30, 71, 2):
            x_split = x_lo + (step / 100.0) * span
            crossing = [b for b in region if b[0] < x_split - 0.02 and b[2] > x_split + 0.02]
            if len(crossing) > max_cross:
                continue
            cross_ids = {id(b) for b in crossing}
            left = [b for b in region if id(b) not in cross_ids and (b[0] + b[2]) / 2.0 < x_split]
            right = [b for b in region if id(b) not in cross_ids and (b[0] + b[2]) / 2.0 >= x_split]
            if len(left) < 3 or len(right) < 3:
                continue
            l_refs = _count_forward_refs(_boxes_to_lines(left), page_num, total_pages)
            r_refs = _count_forward_refs(_boxes_to_lines(right), page_num, total_pages)
            if l_refs < 2 or r_refs < 2:
                continue
            cand = (len(crossing), -min(l_refs, r_refs), x_split, left, right)
            if best is None or cand[:2] < best[:2]:
                best = cand

        if best is None:
            return [region]
        _, _, x_best, left_b, right_b = best
        return _split_region(left_b, x_lo, x_best, depth + 1) + _split_region(right_b, x_best, x_hi, depth + 1)

    cols = _split_region(boxes, 0.0, 1.0)
    if len(cols) <= 1:
        return []
    return [_boxes_to_lines(c) for c in cols]


def extract_toc_columns(
    img,
    fallback_lines: List[str],
    page_num: int = 1,
    total_pages: int = 200,
    lang: Optional[str] = None,
) -> List[List[str]]:
    """Extract ordered column line lists from a TOC page (handles 1, 2, or 3+ columns)."""
    from .ocr_engine import run_ocr_boxes_on_pil
    boxes = run_ocr_boxes_on_pil(img, max_dim=1400, silent=True, lang=lang)
    cols = split_boxes_into_columns(boxes, page_num=page_num, total_pages=total_pages) if boxes else []
    return cols if cols else [fallback_lines]


def split_sommario_two_columns(img, lang: Optional[str] = None) -> Tuple[List[str], List[str]]:
    """
    Splits a 2-column TOC page into left and right columns.
    Maintained for backward compatibility.
    """
    from .ocr_engine import run_ocr_on_pil
    w, h = img.size
    left_crop = img.crop((0, 0, int(w * 0.44), h))
    right_crop = img.crop((int(w * 0.38), 0, w, h))
    left_lines = run_ocr_on_pil(left_crop, lang=lang)
    right_lines = run_ocr_on_pil(right_crop, lang=lang)
    return left_lines, right_lines
