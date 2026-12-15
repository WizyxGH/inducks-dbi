import io
import re
from dataclasses import dataclass
from typing import Tuple, List, Optional
import cv2
import numpy as np
from PIL import Image


@dataclass
class PageStructure:
    """Structural visual features extracted from a comic/magazine page."""
    tiers: int
    panel_count: int
    avg_panels_per_tier: float
    panel_area_ratio: float
    panel_height_ratio: float
    text_line_density: int
    gutter_count: int


@dataclass
class PageClassification:
    """Bolderbast-compliant page/entry classification (xe18, xe24)."""
    kind: str       # "cover", "story", "gag", "illustration", "article", "game", "text"
    pagel: str      # "c", "2".."9", "1a", "i", "a", "g", "t", "s"
    tiers: int
    brokpg: str     # "", "h", "d", "q", "2/3", "3/4", "+"
    confidence: float


_GAME_KW_RE = re.compile(
    r"\b(?:jeux?|quiz|[eé]nigmes?|devinette|mots?\s+(?:crois[eé]s|fl[eé]ch[eé]s|m[eê]l[eé]s)|"
    r"labyrinthe|diff[eé]rences?|solutions?|giochi|soluzioni|r[äa]tsel|l[öo]sung|"
    r"games?|puzzles?|crossword|sudoku)\b",
    re.IGNORECASE,
)

_ARTICLE_KW_RE = re.compile(
    r"\b(?:[eé]dito(?:rial)?|interview|dossier|reportage|sommaire|sommario|contents|inhalt|"
    r"courrier|r[eé]daction|actu(?:alit[eé]s?)?|cin[eé]ma|musique|critique|rubrique|"
    r"par\s+[A-ZÀ-Ÿ][a-zà-ÿ]+|di\s+[A-ZÀ-Ÿ][a-zà-ÿ]+|photographie|cr[eé]dits\s+photo)\b",
    re.IGNORECASE,
)

_TEXT_STORY_KW_RE = re.compile(
    r"\b(?:chapitre|roman|nouvelle|conte|feuilleton|racconto|illustrazione\s+di)\b",
    re.IGNORECASE,
)

_GAG_SERIES_RE = re.compile(
    r"\b(?:che\s+aria\s+tira|un\s+deposito\s+per\s+quattro|minima\s+paperalia|"
    r"vita\s+da\s+paperi|gags?|humour)\b",
    re.IGNORECASE,
)


def _detect_panel_boxes(arr_gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detects rectangular comic panel bounding boxes (x, y, w, h) inside an 800px-tall image."""
    h, w = arr_gray.shape
    if h < 40 or w < 40:
        return []

    # Work on inner area to avoid outer page scan borders
    m_x, m_y = max(4, int(w * 0.03)), max(4, int(h * 0.03))
    inner = arr_gray[m_y:h - m_y, m_x:w - m_x]
    ih, iw = inner.shape
    if ih < 20 or iw < 20:
        return []

    # Canny edges + slight dilation closes thin panel border gaps cleanly
    edges = cv2.Canny(inner, 45, 140)
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_panel_area = (iw * ih) * 0.018
    max_panel_area = (iw * ih) * 0.96
    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_panel_area or area > max_panel_area:
            continue
        if bw < iw * 0.10 or bh < ih * 0.07:
            continue
        # Rectangularity check: comic panels fill most of their bounding rect
        rect_fill = cv2.contourArea(cnt) / max(1.0, float(area))
        if rect_fill < 0.35 and area < (iw * ih) * 0.25:
            continue
        boxes.append((x, y, bw, bh))

    return boxes


def _cluster_panel_tiers(boxes: List[Tuple[int, int, int, int]], inner_h: int) -> Tuple[int, float]:
    """Clusters detected panel boxes by vertical midpoint into horizontal tiers."""
    if not boxes or inner_h <= 0:
        return (0, 0.0)
    # Sort by vertical center
    sorted_b = sorted(boxes, key=lambda b: b[1] + b[3] / 2.0)
    tiers: List[List[Tuple[int, int, int, int]]] = []
    threshold = max(24.0, inner_h * 0.11)
    for b in sorted_b:
        cy = b[1] + b[3] / 2.0
        if not tiers:
            tiers.append([b])
            continue
        prev_cy = float(np.mean([p[1] + p[3] / 2.0 for p in tiers[-1]]))
        if abs(cy - prev_cy) <= threshold:
            tiers[-1].append(b)
        else:
            tiers.append([b])
    n_tiers = len(tiers)
    avg_p = len(boxes) / max(1, n_tiers)
    return (n_tiers, avg_p)


def analyze_page_structure(image_bytes: bytes) -> PageStructure:
    """Extracts visual layout metrics (tiers, panels, coverage, text-line density)."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return PageStructure(0, 0, 0.0, 0.0, 0.0, 0, 0)

    w0, h0 = img.size
    if h0 == 0 or w0 == 0:
        return PageStructure(0, 0, 0.0, 0.0, 0.0, 0, 0)

    scale = 800.0 / h0
    new_w = max(40, int(w0 * scale))
    img_resized = img.resize((new_w, 800))
    rgb = np.asarray(img_resized).astype(np.int16)
    gray = np.asarray(img_resized.convert("L"))

    # 1. Horizontal background-colored gutter segmentation (works on white or tinted margins)
    m = max(2, new_w // 50)
    border = np.concatenate([
        rgb[:, :m].reshape(-1, 3), rgb[:, -m:].reshape(-1, 3),
        rgb[:m].reshape(-1, 3), rgb[-m:].reshape(-1, 3),
    ])
    background = np.median(border, axis=0)
    close = np.abs(rgb - background).sum(axis=2) < 60
    gutter_rows = close[:, int(new_w * 0.04):int(new_w * 0.96)].mean(axis=1) > 0.96

    gutter_bands, run = 0, 0
    gutter_count = 0
    in_gutter = False
    g_start = 0
    for idx, is_g in enumerate(list(gutter_rows) + [True]):
        if not is_g:
            if in_gutter:
                in_gutter = False
                if 3 <= idx - g_start <= 45:
                    gutter_count += 1
            run += 1
        else:
            if not in_gutter:
                in_gutter = True
                g_start = idx
            if run >= 0.07 * 800:
                gutter_bands += 1
            run = 0

    # 2. Text-line density: thin alternating dark/light horizontal rows typical of prose articles
    t_m, b_m = int(800 * 0.08), int(800 * 0.92)
    l_m, r_m = int(new_w * 0.08), int(new_w * 0.92)
    inner_gray = gray[t_m:b_m, l_m:r_m]
    text_line_density = 0
    if inner_gray.size > 0:
        row_dark_frac = (inner_gray < 140).mean(axis=1)
        in_text_band = False
        band_len = 0
        for frac in row_dark_frac:
            if 0.03 <= frac <= 0.78:
                if not in_text_band:
                    in_text_band = True
                    band_len = 1
                else:
                    band_len += 1
            else:
                if in_text_band and 4 <= band_len <= 22:
                    text_line_density += 1
                in_text_band = False
                band_len = 0

    # 3. Contour-based comic panel detection
    boxes = _detect_panel_boxes(gray)
    inner_h = int(800 * 0.94)
    inner_w = max(1, int(new_w * 0.94))
    c_tiers, avg_p = _cluster_panel_tiers(boxes, inner_h)

    if boxes:
        min_y = min(b[1] for b in boxes)
        max_y = max(b[1] + b[3] for b in boxes)
        panel_height_ratio = min(1.0, (max_y - min_y) / max(1.0, float(inner_h)))
        total_box_area = sum(b[2] * b[3] for b in boxes)
        panel_area_ratio = min(1.0, total_box_area / max(1.0, float(inner_h * inner_w)))
    else:
        panel_height_ratio = 0.0
        panel_area_ratio = 0.0

    # Combine gutter_bands and contour tiers cleanly:
    # Contour tiers handle colored backgrounds & title banners; gutter_bands handles borderless panels.
    if c_tiers >= 2 and gutter_bands >= 2:
        tiers = c_tiers if abs(c_tiers - gutter_bands) <= 1 else max(c_tiers, min(gutter_bands, 6))
    elif c_tiers >= 2:
        tiers = c_tiers
    else:
        tiers = gutter_bands

    return PageStructure(
        tiers=tiers,
        panel_count=len(boxes),
        avg_panels_per_tier=avg_p,
        panel_area_ratio=panel_area_ratio,
        panel_height_ratio=panel_height_ratio,
        text_line_density=text_line_density,
        gutter_count=gutter_count,
    )


def count_tiers(image_bytes: bytes) -> int:
    """Tier count of a comic page: blocks separated by horizontal gutters matching the outer
    margin background color or by panel borders. Returns 0 if unreadable."""
    st = analyze_page_structure(image_bytes)
    return st.tiers


def story_tiers(pages: List[bytes]) -> str:
    """Tiers per page of a story (pagel, xe18): majority value across its pages (excluding page 1
    when >= 3 pages). Returns 's' if irregular, empty string if undetermined."""
    if not pages:
        return ""
    sample = pages[1:] if len(pages) >= 3 else pages
    counts = [count_tiers(p) for p in sample]
    counts = [c for c in counts if c > 0]
    if not counts:
        return ""
    if len(pages) >= 3 and len(counts) < 2:
        return ""
    value, n = max(((c, counts.count(c)) for c in set(counts)), key=lambda x: x[1])
    if n / len(counts) >= 0.6:
        return str(min(99, value))
    # Heterogeneous tier counts across multiple interior pages -> Bolderbast 's' (strange layout)
    if len(counts) >= 3 and len(set(counts)) >= 3:
        return "s"
    return ""


def estimate_brokpg_from_image(image_bytes: bytes) -> Tuple[int, str]:
    """Estimate page fraction (Bolderbast brokpg, xe18) of a partial or single-page panel.
    Returns (delta_pages, brokpg) where brokpg is in {'', 'q', 'd', 'h', '2/3', '3/4'}."""
    st = analyze_page_structure(image_bytes)
    if st.panel_count == 0 or st.panel_height_ratio <= 0.0:
        return (1, "")
    r = st.panel_height_ratio
    if r >= 0.80:
        return (1, "")
    if r <= 0.30:
        return (0, "q")
    if r <= 0.42:
        return (0, "d")
    if r <= 0.62:
        return (0, "h")
    if r <= 0.70:
        return (0, "2/3")
    return (0, "3/4")


def classify_entry_type(
    image_bytes: bytes,
    ocr_lines: Optional[List[str]] = None,
    is_cover: bool = False,
    page_num: int = 2,
    total_pages: int = 0,
    has_story_code: bool = False,
    has_comic_credits: bool = False,
    item_pages: int = 1,
) -> PageClassification:
    """Classify a page/entry per Bolderbast rules (xe18, xe24):
    - 'cover' ('c'): ONLY for the front cover (entry a, page 1).
    - 'game' ('g'): games, quizzes, crosswords, puzzles.
    - 'article' ('a') / 'text' ('t'): editorial articles or illustrated stories.
    - 'illustration' ('i'): full-page (or interior) illustration without comic grid.
    - 'gag' ('1a' or '2'..'5'): single-page or subpage comic gag.
    - 'story' ('2'..'9' / 's'): multi-panel comic story.
    """
    # Bolderbast xe24: 'c' is strictly reserved for the cover (entry a, page 1)
    if is_cover and page_num == 1:
        return PageClassification(kind="cover", pagel="c", tiers=1, brokpg="", confidence=1.0)

    st = analyze_page_structure(image_bytes)
    ocr_txt = " ".join(ocr_lines or [])
    ocr_top = " ".join((ocr_lines or [])[:12])

    # 1. Games / Puzzles ('g') — priority if game keywords and no comic story code
    if not has_story_code and not has_comic_credits and _GAME_KW_RE.search(ocr_top):
        return PageClassification(kind="game", pagel="g", tiers=0, brokpg="", confidence=0.88)

    # 2. Text story ('t') or Article ('a'): prose-dense pages or small inset boxes (low panel area ratio)
    is_multi_tier_comic = (st.tiers >= 2 and st.panel_count >= 3 and st.panel_area_ratio >= 0.45)
    is_prose_heavy = (st.text_line_density >= 14 and st.panel_area_ratio < 0.50)
    if not has_story_code and not has_comic_credits and (not is_multi_tier_comic or is_prose_heavy):
        # High density of horizontal text lines indicates an article or illustrated story
        if st.text_line_density >= 10 or (st.text_line_density >= 6 and _ARTICLE_KW_RE.search(ocr_txt)):
            if _TEXT_STORY_KW_RE.search(ocr_top):
                return PageClassification(kind="text", pagel="t", tiers=0, brokpg="", confidence=0.82)
            return PageClassification(kind="article", pagel="a", tiers=0, brokpg="", confidence=0.85)
        if _ARTICLE_KW_RE.search(ocr_top) and st.panel_count <= 2 and len(ocr_txt) > 180:
            return PageClassification(kind="article", pagel="a", tiers=0, brokpg="", confidence=0.78)

    # 3. Comic gag (<= 1 page) vs Illustration ('i')
    if item_pages <= 1 and not is_multi_tier_comic:
        if _GAG_SERIES_RE.search(ocr_top) or (has_story_code and st.panel_count >= 1):
            pagel = "1a" if st.tiers <= 1 else str(min(9, st.tiers))
            _, brk = estimate_brokpg_from_image(image_bytes)
            return PageClassification(kind="gag", pagel=pagel, tiers=max(1, st.tiers), brokpg=brk, confidence=0.82)

        # YOLOv8 speech-bubble detection: distinguishes a 1-panel gag from a pure illustration
        from .comic_vision import detect_comic_bubbles
        vis = detect_comic_bubbles(image_bytes)
        if vis.available and vis.speech_bubbles >= 1:
            pagel = "1a" if st.tiers <= 1 else str(min(9, st.tiers))
            _, brk = estimate_brokpg_from_image(image_bytes)
            return PageClassification(kind="gag", pagel=pagel, tiers=max(1, st.tiers), brokpg=brk, confidence=0.90)

        # Pure illustration: 0-1 large frame, low text density, no bubbles, no story code
        if st.panel_count <= 1 and st.text_line_density < 6:
            return PageClassification(kind="illustration", pagel="i", tiers=0, brokpg="", confidence=0.85 if vis.available else 0.78)

        # Fallback 1-panel gag if comic credits are present
        if has_comic_credits or has_story_code:
            return PageClassification(kind="gag", pagel="1a", tiers=1, brokpg="", confidence=0.72)

    # 4. Comic strip (story or multi-tier gag)
    tiers_val = st.tiers if st.tiers >= 2 else (4 if item_pages > 1 else 1)
    if item_pages <= 1 and (st.tiers >= 2 or has_story_code or has_comic_credits):
        pagel = "1a" if tiers_val == 1 else str(min(9, tiers_val))
        _, brk = estimate_brokpg_from_image(image_bytes)
        return PageClassification(kind="gag", pagel=pagel, tiers=tiers_val, brokpg=brk, confidence=0.85)

    pagel = str(min(9, tiers_val)) if tiers_val >= 2 else "4"
    return PageClassification(kind="story", pagel=pagel, tiers=tiers_val, brokpg="", confidence=0.88)


def analyze_page_layout(image_bytes: bytes) -> Tuple[str, int]:
    """
    Fast layout classification using structural gutter + contour analysis.
    Returns:
        (layout_code, detected_strips)
        where layout_code in ["2", "3", "4", "5", "1a", "a", "i", "s"]
    """
    st = analyze_page_structure(image_bytes)
    if st.tiers == 0 and st.panel_count == 0:
        if st.text_line_density >= 8 or st.gutter_count >= 6:
            return ("a", 0)
        return ("i", 1)
    if st.tiers == 1 and st.panel_count <= 2:
        if st.text_line_density >= 10:
            return ("a", 0)
        return ("1a" if st.panel_count == 1 else "i", 1)
    if st.text_line_density >= 14 and st.panel_area_ratio < 0.50:
        return ("a", 0)
    if 2 <= st.tiers <= 6:
        return (str(st.tiers), st.tiers)
    if st.tiers > 6:
        return ("s", st.tiers)
    if st.gutter_count >= 6 and st.panel_count <= 2:
        return ("a", 0)
    return ("3", 3)
