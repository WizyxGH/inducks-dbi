"""Cover -> story code: find which known Inducks cover an issue reprints, from the cover image.

Many covers are not new: a German LTB reuses the Egmont cover the Nordic pocket books printed
(LTB 610a = D 28817 = dk/JB 561a), with another logo and crop. Comparing the image against every
Inducks scan is impossible, so the candidates are only the covers of the issues that print the
same stories (``cover_candidates``); the closest one is kept when it is clearly closer than the
rest (``best_match``). The same works for a story from the image of its first page
(``find_story_code``, e.g. the publisher's preview pages), among the stories of those issues.

Images are compared with a difference hash (dHash, the one InducksScansManager uses) of the
artwork area, below the logo band. A story code keeps its best match over all of its printings:
foreign editions crop and letter the same drawing differently.

``query(sql, params) -> rows`` reads the Inducks ISV tables ``inducks_entry``,
``inducks_storyversion`` and ``inducks_entryurl``; ``fetch(url) -> bytes | None`` downloads an
image. Pillow is needed for the hashes (imported only here).
"""
import gzip
import io
import json
import os
from pathlib import Path



def scan_url(path: str) -> str:
    """A "webusers" scan as Inducks serves it without an account, at screen size (~40 KB)."""
    return f"https://inducks.org/hr.php?image=https://outducks.org/webusers/webusers/{path}&normalsize=1"

# Below the title/logo band, inside the side margins: the drawing, not the trade dress.
ARTWORK = (0.1, 0.3, 0.9, 0.9)
# Measured on 15 Egmont covers (D 28816 A, D 28817, IC TL 3630/3376/3557) in 7 countries:
# same drawing 0.02-0.37 for the closest printing, different drawings 0.40-0.52.
MAX_DISTANCE = 0.30
MIN_MARGIN = 0.10


def dhash(image_bytes: bytes, box=ARTWORK, size: int = 16) -> list[int] | None:
    from PIL import Image, ImageOps
    try:
        im = Image.open(io.BytesIO(image_bytes)).convert("L")
    except Exception:
        return None
    w, h = im.size
    im = im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    im = ImageOps.equalize(im).resize((size + 1, size), Image.BILINEAR)
    px = im.load()
    return [1 if px[x, y] > px[x + 1, y] else 0 for y in range(size) for x in range(size)]


def distance(a: list[int], b: list[int]) -> float:
    return sum(x != y for x, y in zip(a, b)) / len(a)


def _same_issue(entrycode: str, issue: str) -> bool:
    """'de/LTB 610a' is in 'de/LTB 610' (its own scan, when the issue is already on Inducks),
    'de/LTB 6101a' is not."""
    return bool(issue) and entrycode.startswith(issue) and not entrycode[len(issue):len(issue) + 1].isdigit()


def cover_candidates(query, story_codes, own_issue: str = "", issues: int = 12,
                     min_shared: int | None = None) -> dict[str, list[str]]:
    """Cover story codes of the issues printing the most of ``story_codes`` (at least two, or the
    only one given, unless ``min_shared`` overrides it), each with the scan URLs of all its
    printings but ``own_issue``'s: {storycode: [url, ...]}."""
    return _candidates(query, story_codes, own_issue, issues, covers=True, min_shared=min_shared)


def page_candidates(query, story_codes, own_issue: str = "", issues: int = 12) -> dict[str, list[str]]:
    """Same for the stories (not the covers) of those issues: the scan of their first page."""
    return _candidates(query, story_codes, own_issue, issues, covers=False)


def page_candidates_by_length(query, pages: int, own_issue: str = "", limit: int = 20) -> dict[str, list[str]]:
    """Fallback candidates when no story codes in the issue are known yet: recent stories with
    the exact same ``entirepages`` and a webusers page-1 scan."""
    if not pages or pages <= 0:
        return {}
    try:
        rows = query(
            "SELECT v.storycode, u.entrycode, u.url "
            "FROM inducks_storyversion v "
            "JOIN inducks_entryurl u ON u.storycode = v.storycode "
            "WHERE v.entirepages = ? AND u.sitecode = 'webusers' AND u.pagenumber = '1' "
            "AND v.storycode NOT LIKE '%-00' "
            "ORDER BY u.url DESC LIMIT ?",
            (str(int(pages)), limit * 3),
        ) or []
    except Exception:
        return {}
    found: dict[str, list[str]] = {}
    for code, entrycode, url in rows:
        if not code or _same_issue(entrycode or "", own_issue):
            continue
        if code not in found and len(found) >= limit:
            continue
        found.setdefault(code, []).append(scan_url(url))
    return found


def _candidates(query, story_codes, own_issue: str, issues: int, covers: bool,
                min_shared: int | None = None) -> dict[str, list[str]]:
    codes = sorted({c for c in story_codes if c})
    if not codes:
        return {}
    threshold = min(2, len(codes)) if min_shared is None else min_shared
    marks = ", ".join("?" * len(codes))
    rows = query(
        "SELECT e.issuecode, COUNT(DISTINCT v.storycode) AS n FROM inducks_entry e "
        "JOIN inducks_storyversion v ON v.storyversioncode = e.storyversioncode "
        f"WHERE v.storycode IN ({marks}) AND e.issuecode <> ? GROUP BY e.issuecode "
        "HAVING n >= ? ORDER BY n DESC LIMIT ?", (*codes, own_issue, threshold, issues)) or []
    found: dict[str, list[str]] = {}
    pos_filter = "e.position = 'a'" if covers else "e.position NOT IN ('a', 'fc', 'bc') AND v.storycode NOT LIKE '%-00'"
    for issuecode, _ in rows:
        for (code,) in query(
                "SELECT v.storycode FROM inducks_entry e JOIN inducks_storyversion v "
                f"ON v.storyversioncode = e.storyversioncode WHERE e.issuecode = ? AND {pos_filter}",
                (issuecode,)) or []:
            if code and code not in found:
                found[code] = [scan_url(url) for entrycode, url in query(
                    "SELECT entrycode, url FROM inducks_entryurl WHERE storycode = ? AND sitecode = 'webusers' "
                    "AND pagenumber = '1'", (code,)) or [] if not _same_issue(entrycode, own_issue)]
    return {code: urls for code, urls in found.items() if urls}


# Hash of each scan already downloaded in this process: the candidates of the stories of one
# issue are mostly the same issues' scans, fetched once instead of once per page.
_HASHES: dict[str, list[int] | None] = {}


def _scan_hash(url: str, fetch) -> list[int] | None:
    if url not in _HASHES:
        try:
            data = fetch(url)
        except Exception:  # a scan that times out counts as missing
            data = None
        _HASHES[url] = dhash(data) if data else None
    return _HASHES[url]


def best_match(image_bytes: bytes, candidates: dict[str, list[str]], fetch,
               max_images: int = 6) -> tuple[str | None, list[tuple[float, str]]]:
    """(story code or None, [(distance, code), ...] closest first). A code is returned only when
    its best printing is close (MAX_DISTANCE) and clearly closer than any other code (MIN_MARGIN)."""
    mine = dhash(image_bytes)
    if mine is None:
        return None, []
    scores = []
    for code, urls in candidates.items():
        best = None
        for url in urls[:max_images]:
            other = _scan_hash(url, fetch)
            if other is not None:
                d = distance(mine, other)
                best = d if best is None else min(best, d)
        if best is not None:
            scores.append((round(best, 3), code))
    scores.sort()
    if scores and scores[0][0] <= MAX_DISTANCE and (len(scores) == 1 or scores[1][0] - scores[0][0] >= MIN_MARGIN):
        return scores[0][1], scores
    return None, scores


def _filter_candidates_by_characters(
    query,
    candidates: dict[str, list[str]],
    cover_chars: list[str] | None,
) -> dict[str, list[str]]:
    """Prioritizes/filters cover candidates using ``inducks_appearance`` when ``cover_chars`` are known."""
    wanted = {c.strip() for c in (cover_chars or []) if c and c.strip()}
    if not candidates or not wanted:
        return candidates
    try:
        has_app = query("SELECT 1 FROM sqlite_master WHERE type='table' AND name='inducks_appearance'")
        if not has_app:
            return candidates
        codes = list(candidates.keys())
        marks = ", ".join("?" * len(codes))
        rows = query(
            "SELECT DISTINCT sv.storycode, a.charactercode "
            "FROM inducks_storyversion sv "
            "JOIN inducks_appearance a ON a.storyversioncode = sv.storyversioncode "
            f"WHERE sv.storycode IN ({marks})",
            tuple(codes),
        ) or []
    except Exception:
        return candidates
    if not rows:
        return candidates
    by_code: dict[str, set[str]] = {}
    for sc, ch in rows:
        if sc and ch:
            by_code.setdefault(sc, set()).add(ch)
    matching = {c: urls for c, urls in candidates.items() if by_code.get(c, set()) & wanted}
    if not matching:
        return candidates
    # Keep matching covers plus any candidate with no appearance rows recorded at all.
    return {c: urls for c, urls in candidates.items() if c in matching or c not in by_code}


def find_cover_code(query, cover_bytes: bytes, story_codes, fetch, own_issue: str = "",
                    cover_chars: list[str] | None = None, log=print):
    """Story code of the reprinted cover, or None (new cover, or no clear match)."""
    candidates = _filter_candidates_by_characters(
        query, cover_candidates(query, story_codes, own_issue), cover_chars
    )
    if candidates:
        code, scores = best_match(cover_bytes, candidates, fetch)
        if code:
            log(f"  [cover] reprint of {code} ({_shown(scores)})")
            return code
        log(f"  [cover] no clear match in shared-story candidates ({_shown(scores)})")

    if len({c for c in story_codes if c}) >= 2:
        single_candidates = cover_candidates(
            query, story_codes, own_issue, issues=24 if cover_chars else 12, min_shared=1
        )
        extra = _filter_candidates_by_characters(
            query, {k: v for k, v in single_candidates.items() if k not in candidates}, cover_chars
        )
        if extra:
            code, scores = best_match(cover_bytes, extra, fetch)
            if code:
                log(f"  [cover] reprint of {code} ({_shown(scores)})")
                return code

    # Global fallback 1: lightweight precomputed dHash index (zero ML dependencies)
    dh_code, dh_scores = find_cover_by_dhash_index(cover_bytes)
    if dh_code:
        log(f"  [cover-dhash] reprint of {dh_code} ({_shown(dh_scores)})")
        return dh_code

    # Global fallback 2: DINOv2 cover embedding search (What-The-Duck style, works even without shared stories)
    try:
        from .vision import find_cover_by_embedding
        emb_code, emb_scores = find_cover_by_embedding(cover_bytes)
        if emb_code:
            log(f"  [cover-vision] reprint of {emb_code} ({_shown(emb_scores)})")
            return emb_code
    except Exception:
        pass
    return None


_DHASH_INDEX_CACHE: dict[str, list[tuple[str, int]]] = {}


def _dhash_to_int(bits: list[int]) -> int:
    val = 0
    for b in bits:
        val = (val << 1) | b
    return val


def _default_dhash_index_path() -> Path | None:
    env_p = os.environ.get("INDUCKS_COVER_DHASH_INDEX_PATH")
    if env_p:
        p = Path(env_p)
        return p if p.exists() else None
    models_dir = Path(__file__).resolve().parents[3] / "disney-comics-vision" / "pipeline" / "models"
    if not models_dir.exists():
        models_dir = Path(__file__).resolve().parents[3] / "transcript" / "pipeline" / "models"
    p = models_dir / "cover_dhash_index.json.gz"
    return p if p.exists() else None


def build_cover_dhash_index(query, fetch, output_path: str | Path, limit: int = 12000, log=print) -> int:
    """Builds a lightweight gzipped JSON index of 256-bit dHashes for recent Inducks covers."""
    rows = query(
        "SELECT u.storycode, u.url FROM inducks_entryurl u "
        "JOIN inducks_entry e ON e.entrycode = u.entrycode "
        "WHERE u.sitecode = 'webusers' AND u.pagenumber = '1' AND e.position = 'a' "
        "AND u.storycode IS NOT NULL AND u.storycode <> '' "
        "ORDER BY u.url DESC LIMIT ?",
        (limit,),
    ) or []
    entries: list[list[str]] = []
    seen_urls: set[str] = set()
    for sc, url_path in rows:
        if not sc or not url_path or url_path in seen_urls:
            continue
        seen_urls.add(url_path)
        data = fetch(scan_url(url_path))
        if not data:
            continue
        bits = dhash(data)
        if bits is not None:
            entries.append([sc, f"{_dhash_to_int(bits):064x}"])
    if not entries:
        return 0
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(entries, f)
    _DHASH_INDEX_CACHE.pop(str(out), None)
    log(f"[cover-dhash-index] Saved {len(entries)} cover dHashes to {out}")
    return len(entries)


def find_cover_by_dhash_index(
    cover_bytes: bytes,
    index_path: str | Path | None = None,
    max_distance: float = MAX_DISTANCE,
    min_margin: float = MIN_MARGIN,
) -> tuple[str | None, list[tuple[float, str]]]:
    """Searches a precomputed ``cover_dhash_index.json.gz`` for a matching cover."""
    path = Path(index_path) if index_path else _default_dhash_index_path()
    if not path or not path.exists():
        return None, []
    mine_bits = dhash(cover_bytes)
    if mine_bits is None:
        return None, []
    mine = _dhash_to_int(mine_bits)
    nbits = len(mine_bits)

    key = str(path)
    if key not in _DHASH_INDEX_CACHE:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            raw = json.load(f)
        _DHASH_INDEX_CACHE[key] = [(sc, int(hx, 16)) for sc, hx in raw]

    best_by_code: dict[str, float] = {}
    for sc, h in _DHASH_INDEX_CACHE[key]:
        d = (mine ^ h).bit_count() / nbits
        if d < best_by_code.get(sc, 1.0):
            best_by_code[sc] = d

    scores = sorted((round(d, 3), sc) for sc, d in best_by_code.items())
    if scores and scores[0][0] <= max_distance and (len(scores) == 1 or scores[1][0] - scores[0][0] >= min_margin):
        return scores[0][1], scores[:5]
    return None, scores[:5]


def find_cover_reprint_entry(query, cover_bytes: bytes, story_codes, fetch,
                             own_issue: str = "", issues: int = 12, log=print) -> str | None:
    """When a cover has no storycode yet on Inducks, checks covers (position='a') of issues
    sharing stories whose entry has no storycode yet, returning the matching ``entrycode``
    for a Bolderbast ``[re:<entrycode>]`` tag."""
    codes = sorted({c for c in story_codes if c})
    if not codes:
        return None
    marks = ", ".join("?" * len(codes))
    thresholds = [min(2, len(codes))]
    if len(codes) >= 2:
        thresholds.append(1)
    seen: set[str] = set()
    for min_shared in thresholds:
        rows = query(
            "SELECT e.issuecode, COUNT(DISTINCT v.storycode) AS n FROM inducks_entry e "
            "JOIN inducks_storyversion v ON v.storyversioncode = e.storyversioncode "
            f"WHERE v.storycode IN ({marks}) AND e.issuecode <> ? GROUP BY e.issuecode "
            "HAVING n >= ? ORDER BY n DESC LIMIT ?",
            (*codes, own_issue, min_shared, issues),
        ) or []
        entry_candidates: dict[str, list[str]] = {}
        for issuecode, _ in rows:
            for (ec,) in query(
                "SELECT e.entrycode FROM inducks_entry e "
                "LEFT JOIN inducks_storyversion v ON v.storyversioncode = e.storyversioncode "
                "WHERE e.issuecode = ? AND e.position = 'a' AND (v.storycode IS NULL OR v.storycode = '')",
                (issuecode,),
            ) or []:
                if not ec or ec in seen or _same_issue(ec, own_issue):
                    continue
                seen.add(ec)
                urls = [
                    scan_url(url)
                    for (url,) in query(
                        "SELECT url FROM inducks_entryurl WHERE entrycode = ? AND sitecode = 'webusers' AND pagenumber = '1'",
                        (ec,),
                    ) or []
                ]
                if urls:
                    entry_candidates[ec] = urls
        if entry_candidates:
            ec, scores = best_match(cover_bytes, entry_candidates, fetch)
            if ec:
                log(f"  [cover-re] reprint of entry {ec} ({_shown(scores)})")
                return ec
    return None


def find_story_code(query, page_bytes: bytes, story_codes, fetch, own_issue: str = "",
                    pages: int | None = None, log=print):
    """Story code of a story from the image of its first page (a publisher's preview), among the
    stories of the issues printing ``story_codes`` (or, when none are known yet, stories with the
    same ``pages`` length); None when no clear match."""
    candidates = page_candidates(query, story_codes, own_issue)
    if not candidates and pages:
        candidates = page_candidates_by_length(query, pages, own_issue=own_issue)
    if not candidates:
        return None
    code, scores = best_match(page_bytes, candidates, fetch)
    log(f"  [page] {'story ' + code if code else 'no clear match'} ({_shown(scores)})")
    return code


def _shown(scores) -> str:
    return ", ".join(f"{c} {d:.2f}" for d, c in scores[:4])


best_cover_code = best_match  # 0.1.0 name
