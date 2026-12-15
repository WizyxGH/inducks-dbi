import re
from typing import List, Dict, Set, Optional, Tuple
from .toc_detector import ParsedSommarioItem
from ..db.inducks_db import InducksDb


def _match_hero_banner(text: str):
    """Détecte une bannière de héros via la table Inducks `characters` (toutes langues)."""
    from .character_detector import match_character
    m, _ = match_character(text)
    return m

STORY_INTRO_REGEX = re.compile(
    r"\b(part\s+(?:one|two|three|four|\d+)|starts?\s+today|presents?|adventure|picture-serial|super\s+picture|episo(?:de|dio)|tập\s+\d+|bagian\s+\d+|zona\s+djadoel)\b",
    re.IGNORECASE
)

END_MARKER_REGEX = re.compile(
    r"^\s*(?:the\s+end|tamat|tanat|tomat|fine|fne|f\.?\s*i\.?\s*n\.?\s*e\.?|ende|fin)\s*[.!]?$|\b(?:the\s+end|tamat|tanat|tomat|fine|fne)\s*[.!]?$|\b(xem\s+ti[eéê]p|to\s+be\s+continued|continued\s+next|next\s+week)\b",
    re.IGNORECASE
)

EXCLUDED_PAGE_PATTERNS = re.compile(
    r"\b(advertisement|sommaire|sommario|contents|inhalt|photo\s+album|quiz\s*time|t-shirts?|merchandise|special\s+offer|order\s+form|abonnez-vous|club\s+mickey|c[aâ]u\s+l[aạ]c\s+b[oôộ]|tranh\s+to\s*m[aà]u|tranh\s+vui|h[oộ]p\s+th[uư]|d[oố]\s+vui|toyscenter|abbonamenti|operazione\s+a\s+premio|regolamento|prossimo\s+numero|tra\s+\d+\s+giorni|da\s+non\s+perdere)\b",
    re.IGNORECASE
)


def find_album_title_story_page(
    page_lines: Dict[int, List[str]],
    album_title: str,
    total_pages: int
) -> Optional[int]:
    """
    Checks if the album/file title (e.g. 'Giấy Thông Hành Lên Thiên Đàn') matches a story title
    on early pages (pages 2..6).
    """
    if not album_title or len(album_title) < 4:
        return None

    clean_album = re.sub(r"[^\w\s]", "", album_title).lower().strip()
    album_words = set(clean_album.split())
    if len(album_words) < 2:
        return None

    for p in range(2, min(7, total_pages + 1)):
        top_txt = re.sub(r"[^\w\s]", "", " ".join(page_lines.get(p, [])[:6])).lower()
        # Check word overlap
        matched = sum(1 for w in album_words if len(w) >= 3 and w in top_txt)
        if matched >= max(2, int(len(album_words) * 0.5)):
            return p
    return None


def find_entry_end_page(
    start_page: int,
    max_end_page: int,
    page_lines: Dict[int, List[str]],
    get_page_bytes=None,
    expected_pages: int = 0,
    is_comic: bool = True,
) -> int:
    """
    Détermine la dernière page exacte (inclus) d'une entrée à partir de `start_page` :
    - S'arrête sur la page portant un marqueur explicite de fin ('Fin', 'The End', 'Fine', 'À suivre').
    - S'arrête avant une page exclue (pub/sommaire) ou non-BD (article/jeu/illustration) quand la
      longueur officielle n'impose pas de continuer.
    """
    if max_end_page <= start_page:
        return start_page

    start_txt = " ".join(page_lines.get(start_page, []))
    if END_MARKER_REGEX.search(start_txt) or re.search(r"IP-\d+-0[01]", start_txt):
        return start_page

    from ..vision.layout_classifier import classify_entry_type
    for p_chk in range(start_page + 1, max_end_page + 1):
        chk_lines = page_lines.get(p_chk, [])
        chk_txt = " ".join(chk_lines)
        if EXCLUDED_PAGE_PATTERNS.search(chk_txt):
            return max(start_page, p_chk - 1)

        # Si la page est visuellement un article/jeu/illustration hors longueur officielle attendue, l'entrée s'est finie avant
        if is_comic and get_page_bytes and (not expected_pages or (p_chk - start_page) >= expected_pages):
            try:
                p_bytes = get_page_bytes(p_chk - 1)
                cls = classify_entry_type(p_bytes, ocr_lines=chk_lines, page_num=p_chk, item_pages=1)
                if cls.kind in ("article", "game", "illustration", "text") and cls.confidence >= 0.80:
                    return max(start_page, p_chk - 1)
            except Exception:
                pass

        if END_MARKER_REGEX.search(" ".join(chk_lines[-6:])):
            return p_chk

    return max_end_page


def detect_story_boundaries(
    page_lines: Dict[int, List[str]],
    coded: Dict[int, dict],
    sommario_items: List[ParsedSommarioItem],
    total_pages: int,
    db: Optional[InducksDb] = None,
    album_title: str = "",
    get_page_bytes=None,
) -> List[ParsedSommarioItem]:
    """
    Orchestrates robust comic story boundary detection:
    1. Table of contents entries (Sommario)
    2. Printed story codes (coded)
    3. Album title match in early pages
    4. End-of-story markers on preceding page bottom
    5. Hero name / Character banners in top page lines
    6. Narrative intro markers (Part Two, Starts today, etc.)
    """
    detected_starts: Set[int] = set()

    # 1. Existing starts from TOC and printed codes
    for it in sommario_items:
        if it.item_type in ("story", "article"):
            detected_starts.add(it.start_page)

    for p_num in coded.keys():
        detected_starts.add(p_num)

    has_authoritative_sommario = len([it for it in sommario_items if it.item_type in ("story", "article", "game")]) >= 3
    if has_authoritative_sommario:
        # Quand un sommaire structuré est présent, il fait foi.
        # On n'applique pas les heuristiques textuelles floues (qui découpent les BD sur des bulles de dialogue).
        all_starts = sorted(list(detected_starts))
        filtered_items: List[ParsedSommarioItem] = []
        seen_starts: Set[int] = set()
        for it in sommario_items:
            if it.start_page not in seen_starts and it.start_page <= total_pages:
                filtered_items.append(it)
                seen_starts.add(it.start_page)
        for p in all_starts:
            if p not in seen_starts and p <= total_pages and p >= 2:
                c_info = coded.get(p, {})
                # Si p vient de coded sans être au sommaire, vérifier qu'il s'agit d'un code fiable reconnu
                if not c_info.get("story_code") and not (c_info.get("printed_code") or "").upper().startswith("IP-"):
                    continue
                filtered_items.append(ParsedSommarioItem(item_type="story", start_page=p, title=""))
                seen_starts.add(p)
        filtered_items.sort(key=lambda it: it.start_page)
        return filtered_items

    # 1b. First comic story begins right after cover (page 2 or 3)
    for p_first in (2, 3):
        if p_first <= total_pages:
            top_first = " ".join(page_lines.get(p_first, [])[:6])
            if not EXCLUDED_PAGE_PATTERNS.search(top_first):
                detected_starts.add(p_first)
                break

    # 2. Check album title in early pages (e.g. vn/DVBH 88 'Giấy Thông Hành Lên Thiên Đàn' -> page 3)
    if album_title:
        p_title = find_album_title_story_page(page_lines, album_title, total_pages)
        if p_title:
            detected_starts.add(p_title)

    # 3. Pages following an end-marker on the bottom of preceding page
    for p in range(1, total_pages):
        lines = page_lines.get(p, [])
        if not lines:
            continue
        has_end = False
        for l in lines[-6:]:
            lc = l.strip(" '\"-:,.")
            if END_MARKER_REGEX.search(lc):
                has_end = True
                break
        if has_end:
            # Preceding story ended here; page p+1 is likely a start
            candidate_p = p + 1
            if candidate_p <= total_pages:
                top_cand = " ".join(page_lines.get(candidate_p, [])[:6])
                # Ensure candidate is not an ad/club page
                if not EXCLUDED_PAGE_PATTERNS.search(top_cand):
                    detected_starts.add(candidate_p)

    # 4. Check headers, translators and character banners on all pages
    from .splash_extractor import extract_translator
    for p in range(2, total_pages + 1):
        lines = page_lines.get(p, [])
        if not lines:
            continue

        top_lines = lines[:8]
        top_txt = " ".join(top_lines)

        # Ignore obvious advertisement / editorial / game pages
        if EXCLUDED_PAGE_PATTERNS.search(top_txt[:100]):
            continue

        # A) Explicit translator line on page (e.g. 'Nguoi dich', 'Traduction', 'Penerjemah')
        if extract_translator(lines):
            detected_starts.add(p)
            continue

        # B) Explicit story intro banner (Part 2, Starts today, etc.)
        if STORY_INTRO_REGEX.search(top_txt[:150]):
            detected_starts.add(p)
            continue

        # C) Hero banner in first 8 lines: must be isolated short header (1 to 4 words),
        # not a numbered dialogue speech bubble (which avoids false cuts inside stories like '29.Donald dang...')
        for line in top_lines:
            lc = line.strip(" '\"-:,.")
            if re.match(r"^\d+[\.\)]", lc):
                continue
            # If line contains dialogue indicators (hyphen inside, verbs, pronouns)
            if re.search(r"[-—–]\s*[A-Za-z]|['’](?:s|re|ve|ll|d|t)\b|\b(?:it|you|we|he|she|they|is|are|was|get|look|said|come|can|cant|dont|will|have)\b", lc, re.I):
                continue
            if 1 <= len(lc.split()) <= 4 and not any(ch in lc for ch in ["!", "?", "\"", ";", "..."]):
                # Ne pas prendre l'en-tête courant du magazine (ex: 'TOPOLINO' dans Topolino) pour un début d'histoire
                if lc.upper() in ("TOPOLINO", "MICKEY", "DONALD", "WALT DISNEY", "PANINI COMICS"):
                    continue
                m = _match_hero_banner(lc)
                if m and len(lc) - len(m.group(0)) <= 3:
                    detected_starts.add(p)
                    break

    # 5. Fast splash title lookup in entry_titles
    EXCLUDED_TITLE_WORDS = {"don", "donal", "bebek", "paman", "gober", "desi", "miki", "gufi", "zona", "djadoel", "halaman", "tamat", "koleksi", "waktu", "bagaimana", "orang-orang", "pahlawan", "selamat datang"}
    if db:
        conn = db._get_conn()
        cur = conn.cursor()
        for p in range(2, total_pages + 1):
            lines = page_lines.get(p, [])
            cands = []
            for l in lines[:3]:
                cl = l.strip(" '\"-:,._")
                if 4 <= len(cl) <= 35 and not cl.isdigit() and cl.lower() not in EXCLUDED_TITLE_WORDS:
                    cands.append(cl)
            if len(lines) >= 2:
                cands.append(f"{lines[0].strip(' .')} {lines[1].strip(' .')}")

            for c in cands:
                # Utiliser la recherche préfixe indexée (ultra-rapide < 1ms)
                row = cur.execute("SELECT storycode, title FROM entry_titles WHERE title LIKE ? LIMIT 1", (f"{c}%",)).fetchone()
                if row:
                    detected_starts.add(p)
                    break

        # 6. Forward projection of identified story lengths
        info_cache: Dict[int, Tuple[Optional[str], int]] = {}

        def _lookup_story_info(p_num: int) -> Tuple[Optional[str], int]:
            if p_num in info_cache:
                return info_cache[p_num]
            if p_num in coded:
                c = coded[p_num]
                if c.get("story_code"):
                    sc = c["story_code"]
                    row = cur.execute("SELECT entirepages FROM storyversions WHERE storycode = ? LIMIT 1", (sc,)).fetchone()
                    res = (sc, (row[0] if row else 0))
                    info_cache[p_num] = res
                    return res
                elif c.get("printed_code"):
                    sc = db.find_story_by_printed_code(c["printed_code"])
                    if sc:
                        row = cur.execute("SELECT entirepages FROM storyversions WHERE storycode = ? LIMIT 1", (sc,)).fetchone()
                        res = (sc, (row[0] if row else 0))
                        info_cache[p_num] = res
                        return res
            lines = page_lines.get(p_num, [])
            cands = []
            for l in lines[:3]:
                cl = l.strip(" '\"-:,._")
                if 4 <= len(cl) <= 35 and not cl.isdigit() and cl.lower() not in EXCLUDED_TITLE_WORDS:
                    cands.append(cl)
            if len(lines) >= 2:
                cands.append(f"{lines[0].strip(' .')} {lines[1].strip(' .')}")
            for c in cands:
                row = cur.execute("SELECT storycode FROM entry_titles WHERE title LIKE ? LIMIT 1", (f"{c}%",)).fetchone()
                if row:
                    r_len = cur.execute("SELECT entirepages FROM storyversions WHERE storycode = ? LIMIT 1", (row[0],)).fetchone()
                    res = (row[0], (r_len[0] if r_len else 0))
                    info_cache[p_num] = res
                    return res
            info_cache[p_num] = (None, 0)
            return (None, 0)

        changed = True
        while changed:
            changed = False
            for p in sorted(list(detected_starts)):
                sc, length = _lookup_story_info(p)
                if sc and length:
                    if length == 16:
                        cand_next = p + 8
                        if cand_next not in detected_starts and cand_next <= total_pages:
                            detected_starts.add(cand_next)
                            changed = True
                    elif length in [2, 4, 5, 6, 8, 9, 10, 12]:
                        cand_next = p + length
                        if cand_next not in detected_starts and cand_next <= total_pages:
                            detected_starts.add(cand_next)
                            changed = True

        # 7. Interior page locking: remove spurious start points inside known story spans
        locked_interior_pages: Set[int] = set()
        for p in sorted(list(detected_starts)):
            if p in locked_interior_pages:
                continue
            sc, length = _lookup_story_info(p)
            if sc and length:
                eff_len = 8 if length == 16 else length
                if eff_len in [2, 4, 5, 6, 8, 9, 10, 12]:
                    for interior_p in range(p + 1, min(total_pages + 1, p + eff_len)):
                        locked_interior_pages.add(interior_p)

        detected_starts = {p for p in detected_starts if p not in locked_interior_pages}

    # Filter and merge into ParsedSommarioItem list
    all_starts = sorted(list(detected_starts))
    filtered_items: List[ParsedSommarioItem] = []
    seen_starts: Set[int] = set()

    # Merge existing TOC items
    for it in sommario_items:
        if it.start_page not in seen_starts and it.start_page <= total_pages:
            filtered_items.append(it)
            seen_starts.add(it.start_page)

    # Add detected starts that were not in TOC
    for p in all_starts:
        if p in seen_starts or p > total_pages or p < 2:
            continue
        lines = page_lines.get(p, [])
        has_trans = bool(extract_translator(lines))
        # Do not merge if page has its own translator or printed code
        if any(abs(p - s) <= 1 for s in seen_starts) and p not in coded and not has_trans:
            continue

        lines = page_lines.get(p, [])
        t_cand = ""
        # If there is an explicit translator line, the story title immediately precedes it
        for idx, l in enumerate(lines[:12]):
            if re.search(r"(?:ngu[oò]i\s*d[ií]ch|nguidich|traduction|trad|penerjemah|vertaling)", l, re.I):
                for prev_idx in range(idx - 1, -1, -1):
                    prev_line = lines[prev_idx].strip()
                    if prev_line and not re.search(r"^\d+\.", prev_line) and len(prev_line) >= 3:
                        t_cand = prev_line.strip(" '\"-:,.")
                        break
                break

        if not t_cand:
            # Try to infer title from splash lines
            for l in lines[:6]:
                l_clean = l.strip()
                # Title-like criteria: reasonable length, not all punctuation
                if (3 <= len(l_clean) <= 45 and 1 <= len(l_clean.split()) <= 7
                        and not any(ch in l_clean for ch in ["!", "?", ";", "\"", "©"])):
                    if not _match_hero_banner(l_clean) and not STORY_INTRO_REGEX.search(l_clean):
                        t_cand = l_clean
                        break

        filtered_items.append(ParsedSommarioItem(item_type="story", start_page=p, title=t_cand))
        seen_starts.add(p)

    # 4b. Transition visuelle : fin de rubrique/article/jeu -> retour d'une page BD multi-bandes
    if get_page_bytes:
        from ..vision.layout_classifier import classify_entry_type
        prev_was_non_comic = False
        for p in range(2, total_pages + 1):
            p_lines = page_lines.get(p, [])
            if EXCLUDED_PAGE_PATTERNS.search(" ".join(p_lines[:8])):
                prev_was_non_comic = True
                continue
            try:
                cls = classify_entry_type(get_page_bytes(p - 1), ocr_lines=p_lines, page_num=p, item_pages=1)
                is_non_comic = cls.kind in ("article", "game", "illustration", "text") and cls.confidence >= 0.82
                if prev_was_non_comic and cls.kind in ("story", "gag") and cls.tiers >= 2:
                    detected_starts.add(p)
                prev_was_non_comic = is_non_comic
            except Exception:
                prev_was_non_comic = False

    # Sort strictly by page order
    filtered_items.sort(key=lambda it: it.start_page)
    return filtered_items

