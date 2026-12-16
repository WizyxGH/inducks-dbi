#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert an Inducks index (.dbi) from entry-based numbering (a, b, c...)
to page-based numbering (p001, p002..., or p01, p02... if <= 99 pages).

Compliant with Bolderbast (xh7111_DBIReader) and Dizni specifications.

Usage:
    python reindex_pages.py <my_index.dbi> [options]
    python reindex_pages.py it/TL 3701 [options]

Options:
    --start-page, -s INT     Start page of first story after cover (default: auto / 3)
    --total-pages, -t INT    Total physical pages (if absent from [pages:N] header)
    --offset INT             Global offset added to computed pages (+/- N)
    --archive, -a PATH       Archive path (.cbz, .cbr, .pdf) to align real pages
    --in-place, -i           Edit source file directly (with .bak backup)
    --out, -o PATH           Output file (default: <source>_paged.dbi)
    --check, -c              Run Dizni check on the converted index
    --dry-run                Print change table without writing any file
"""
import argparse
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from inducks_dbi import lines as L
from inducks_dbi.lines import page_suffix

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    sys.path.insert(0, str(Path.cwd()))
    from src.core.config import config  # noqa: E402
    from src.core.console import paint_line, STYLES, RESET, color_enabled  # noqa: E402
except ImportError:
    from ..paths import _config
    def config(key, default=""):
        return _config(key) or default
    paint_line = lambda s, *a, **kw: s
    STYLES = {}
    RESET = ""
    color_enabled = lambda: False


def say(text: str, kind: Optional[str] = None) -> None:
    if "[" in text and "]" in text:
        print(paint_line(text, kind=kind), flush=True)
    elif kind and color_enabled():
        style = STYLES[kind]
        print(f"{style}{text}{RESET}", flush=True)
    else:
        print(text, flush=True)


def find_inducks_sqlite() -> Optional[Path]:
    """Locate inducks.sqlite (via InducksDb) or the local cache."""
    from ..db.inducks_db import DB_PATH, InducksDb
    db = InducksDb()
    conn = db.get_official_conn()
    if conn is not None:
        row = conn.execute("PRAGMA database_list").fetchone()
        db.close()
        if row and row[2]:
            return Path(row[2])
    db.close()
    cache_p = Path(DB_PATH)
    return cache_p if cache_p.exists() else None


def first_page_of(entrycode: str) -> Optional[int]:
    """Extract first page number from a paged entry code (e.g. 'TL 3701p003' -> 3)."""
    m = re.search(r"p(\d+)[a-z]?$", entrycode or "", re.IGNORECASE)
    return int(m.group(1)) if m else None


def is_paged(entrycode: str) -> bool:
    """Return True if an entry code or suffix uses page numbering (pNNN)."""
    return bool(re.search(r"p\d+", entrycode or "", re.IGNORECASE))


def split_entry_code(entrycode: str, issue_code: str) -> Tuple[str, str]:
    """Split an entry code into issue prefix and suffix while preserving exact prefix spacing."""
    clean_code = (entrycode or "").strip()
    norm_issue = (issue_code or "").strip()
    issue_parts = norm_issue.split()

    if len(issue_parts) >= 2:
        pub = issue_parts[0]
        num = issue_parts[1]
        m = re.match(rf"^({re.escape(pub)}\s+{re.escape(num)})\s*(.*)$", clean_code, re.IGNORECASE)
        if m:
            return m.group(1), m.group(2)

    # Fallback: split trailing letters or pNNN suffix
    m2 = re.match(r"^(.*?)(p\d+[a-z]?|[a-z]+)$", clean_code, re.IGNORECASE)
    if m2:
        return m2.group(1).rstrip(), m2.group(2)

    return clean_code, ""


def normalize_title(title: str) -> str:
    """Normalize a title for loose comparison."""
    return re.sub(r"[^\w\d]+", "", title or "").lower()


def load_positions_from_db(issue_code: str) -> Dict[str, str]:
    """Load known Inducks positions for this issue from inducks.sqlite as {svcode/norm_title: pos}."""
    db_path = find_inducks_sqlite()
    if not db_path or not db_path.exists():
        return {}

    mapping: Dict[str, str] = {}
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()

        patterns = [issue_code]
        if "/" not in issue_code:
            cur.execute("SELECT issuecode FROM inducks_issue WHERE issuecode LIKE ?", (f"%/{issue_code}",))
            for row in cur.fetchall():
                patterns.append(row[0])

        for code in patterns:
            cur.execute(
                "SELECT storyversioncode, position, title FROM inducks_entry WHERE issuecode = ?",
                (code,)
            )
            rows = cur.fetchall()
            for svcode, pos, title in rows:
                if pos and re.search(r"p\d+", pos):
                    if svcode and svcode not in ("?", "->"):
                        mapping[svcode.strip()] = pos.strip()
                    if title and title.strip():
                        mapping[normalize_title(title)] = pos.strip()

        conn.close()
    except Exception:
        pass
    return mapping


def find_companion_archive(dbi_path: Path) -> Optional[Path]:
    """Find a matching companion archive (.cbz, .cbr, .pdf) in the same folder."""
    parent = dbi_path.parent
    stem = dbi_path.stem
    clean_stem = re.sub(r"^(?:[a-z]{2}[_.-])?", "", stem, flags=re.I)

    candidates = []
    for ext in (".cbz", ".cbr", ".pdf", ".zip"):
        candidates.append(parent / f"{stem}{ext}")
        candidates.append(parent / f"{clean_stem}{ext}")

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand

    # Broader prefix search
    for f in parent.glob(f"*{clean_stem}*"):
        if f.suffix.lower() in (".cbz", ".cbr", ".pdf", ".zip") and f.is_file():
            return f

    return None


def detect_scan_page_offset(archive_path: Path, max_samples: int = 4) -> Tuple[int, Optional[int]]:
    """
    Detect any offset between scan file page number and printed folio number,
    and the printed start page of the first content if detectable.
    Returns (offset, first_content_folio_start).
    """
    try:
        from ..pipeline.archive_loader import LazyArchive
        from ..pipeline.ocr_engine import extract_margin_text
        from ..pipeline.metadata_extractor import extract_printed_folio

        archive = LazyArchive(str(archive_path))
        total = archive.total_pages
        if total < 10:
            return 0, None

        # Targeted samples in the first story pages
        sample_indices = [idx for idx in [6, 11, 18, 20, 24] if idx < total]
        detected_diffs: List[int] = []
        first_folio_info: Optional[Tuple[int, int]] = None  # (scan_page_num, folio)

        say("  🔍 Détection rapide du foliotage imprimé...", "cyan")

        for s_idx in sample_indices:
            scan_page_num = s_idx + 1
            sys.stdout.write(f"\rAnalyse marge page scan {scan_page_num}/{total}... ")
            sys.stdout.flush()
            # OCR margins only (top/bottom) for speed
            margin_lines = extract_margin_text(archive, s_idx)
            folio = extract_printed_folio(margin_lines, scan_page_num)
            if folio is not None and 1 <= folio <= scan_page_num:
                diff = folio - scan_page_num
                detected_diffs.append(diff)
                sys.stdout.write(f"\r     ✓ Folio {folio} repéré sur la page scan {scan_page_num} (décalage : {diff:+d})\n")
                sys.stdout.flush()
                if first_folio_info is None:
                    first_folio_info = (scan_page_num, folio)

                # Stop early once 2 consecutive measurements agree
                if len(detected_diffs) >= 2 and len(set(detected_diffs)) == 1:
                    break
                if len(detected_diffs) >= max_samples:
                    break

        sys.stdout.write("\r                                                                                \r")
        sys.stdout.flush()

        if len(detected_diffs) >= 1:
            from collections import Counter
            counts = Counter(detected_diffs)
            most_common_diff, count = counts.most_common(1)[0]
            first_content_start = None
            if first_folio_info:
                scan_num, _ = first_folio_info
                # If the first folio is on scan_num (e.g. folio 5 on scan 7), the preceding content
                # page (scan 6) starts at (scan_num - 1) + most_common_diff.
                first_content_start = max(1, (scan_num - 1) + most_common_diff)
            return most_common_diff, first_content_start
    except Exception:
        pass
    return 0, None


def load_archive_sommario(archive_path: Path) -> Dict[str, int]:
    """Extract (normalized_title -> real_page) mapping from an archive's table of contents."""
    mapping: Dict[str, int] = {}
    try:
        from ..pipeline.archive_loader import LazyArchive
        from ..pipeline.toc_detector import score_toc_page, parse_toc_texts, split_sommario_two_columns
        from ..pipeline.ocr_engine import extract_page_text

        archive = LazyArchive(str(archive_path))
        total_p = archive.total_pages

        sommario_texts = []
        # Search usual TOC pages first (3..6, 2, 7, 8), then trailing pages for collected editions
        candidate_pages: List[int] = []
        for p in [3, 4, 5, 6, 2, 7, 8]:
            if p <= total_p and p not in candidate_pages:
                candidate_pages.append(p)
        if total_p > 20:
            for p in [total_p - 3, total_p - 2, total_p - 1, total_p]:
                if p > 8 and p not in candidate_pages:
                    candidate_pages.append(p)

        say("Recherche rapide du sommaire dans le scan...", "cyan")

        for idx, p_num in enumerate(candidate_pages):
            sys.stdout.write(f"\r[OCR] Contrôle page {p_num}/{total_p}... ")
            sys.stdout.flush()

            full_lines = extract_page_text(archive, p_num - 1)
            score = score_toc_page(full_lines, p_num, total_p)

            if score >= 0.7:
                sys.stdout.write(f"\rSommaire repéré à la page {p_num} (score: {score:.2f}) ! Extraction des entrées...\n")
                sys.stdout.flush()
                head_str = " ".join(full_lines[:12]).upper()
                if "STORIE" in head_str and ("SERVIZI" in head_str or "RUBRICHE" in head_str):
                    page_img = archive.get_page_image(p_num - 1)
                    if page_img:
                        left_l, right_l = split_sommario_two_columns(page_img)
                        sommario_texts.append((p_num, ["SERVIZI E RUBRICHE"] + left_l))
                        sommario_texts.append((p_num, ["STORIE A FUMETTI"] + right_l))
                    else:
                        sommario_texts.append((p_num, full_lines))
                else:
                    sommario_texts.append((p_num, full_lines))
                # Stop once a TOC is found and extracted
                break

        sys.stdout.write("\r                                                                                \r")
        sys.stdout.flush()

        if sommario_texts:
            items = parse_toc_texts(sommario_texts)
            for it in items:
                if it.title and it.start_page:
                    mapping[normalize_title(it.title)] = it.start_page
    except Exception as e:
        say(f"[i] Notice archive / sommaire : {e}", "gray")
    return mapping


def calculate_entry_pages(
    entries: List[Dict[str, str]],
    total_pages: int,
    start_page: Optional[int] = None,
    positions_map: Optional[Dict[str, str]] = None,
    archive_mapping: Optional[Dict[str, int]] = None,
    offset: int = 0,
    first_detected_start: Optional[int] = None
) -> List[Tuple[int, str]]:
    """Compute physical page (1..N) and entry suffix for each entry in the block."""
    if not positions_map:
        positions_map = {}
    if not archive_mapping:
        archive_mapping = {}

    assigned_pages: List[Optional[int]] = [None] * len(entries)
    assigned_pages[0] = 1  # Entry 0 = front cover

    # Precompute page spans between TOC entries
    sorted_toc_pages = sorted(archive_mapping.values()) if archive_mapping else []
    toc_lengths: Dict[int, int] = {}
    for i, p in enumerate(sorted_toc_pages):
        if i + 1 < len(sorted_toc_pages):
            toc_lengths[p] = sorted_toc_pages[i + 1] - p

    def match_toc(e: Dict[str, str]) -> Optional[int]:
        title = e.get("title", "").strip()
        norm_t = normalize_title(title)
        tags = e.get("tags", {}) if isinstance(e.get("tags"), dict) else {}
        part = str(tags.get("part", "")).strip()
        raw_pages = e.get("pages", "").strip()
        length = int(raw_pages) if raw_pages.isdigit() else None

        if norm_t and norm_t in archive_mapping:
            return archive_mapping[norm_t]

        _PART_STOPWORDS = {
            "delle", "della", "degli", "altre", "storie",
            "prima", "seconda", "terza", "quarta",
            "premiere", "deuxieme", "troisieme", "quatrieme",
            "first", "second", "third", "fourth",
            "erste", "zweite", "dritte", "vierte",
            "partie", "parte", "teil", "deel", "capitulo",
        }
        words = [
            w.lower()
            for w in re.findall(r"\b[a-zA-Z]{5,}\b", title)
            if w.lower() not in _PART_STOPWORDS
        ]

        _PART_LABEL_STEMS = ("part", "partie", "parte", "teil", "deel", "del", "osa", "tap", "capitulo", "episodio", "ep")
        _PART_ORDINALS = {
            "1": ("prima", "premiere", "first", "erste", "eerste"),
            "2": ("seconda", "deuxieme", "second", "zweite", "tweede"),
            "3": ("terza", "troisieme", "third", "dritte", "derde"),
            "4": ("quarta", "quatrieme", "fourth", "vierte", "vierde"),
        }

        def _matches_part(key_norm: str, part_num: str) -> bool:
            if any(f"{stem}{part_num}" in key_norm for stem in _PART_LABEL_STEMS):
                return True
            return any(ord_w in key_norm for ord_w in _PART_ORDINALS.get(part_num, ()))

        for k, p in archive_mapping.items():
            if part in _PART_ORDINALS and any(
                other != part and _matches_part(k, other) and not _matches_part(k, part)
                for other in _PART_ORDINALS
            ):
                continue

            if length is not None and p in toc_lengths:
                toc_len = toc_lengths[p]
                if abs(length - toc_len) > 3 and length < 5:
                    continue

            if len(norm_t) >= 8 and (norm_t[:10] in k or norm_t[:12] in k or norm_t in k or k in norm_t):
                return p

            for w in words:
                if len(w) >= 6 and w in k:
                    if length is not None and p in toc_lengths and abs(length - toc_lengths[p]) <= 2:
                        return p
                    elif length is None or length > 5:
                        return p

        if part in _PART_ORDINALS:
            for k, p in archive_mapping.items():
                if _matches_part(k, part):
                    if length is not None and p in toc_lengths and abs(length - toc_lengths[p]) > 2:
                        continue
                    return p

        return None

    # Step 1: Assign all entries matched by the TOC
    for idx in range(1, len(entries)):
        p = match_toc(entries[idx])
        if p is not None:
            assigned_pages[idx] = p

    # Step 2: Assign official Inducks positions already recorded
    for idx in range(1, len(entries)):
        if assigned_pages[idx] is None:
            svcode = entries[idx].get("storycode", "").strip()
            norm_t = normalize_title(entries[idx].get("title", ""))
            known_pos = positions_map.get(svcode) or positions_map.get(norm_t)
            if known_pos:
                p_val = first_page_of(known_pos)
                if p_val is not None:
                    assigned_pages[idx] = p_val

    # Step 3: Back-propagate to preliminary entries once the first anchor is known
    first_anchored_idx = None
    for idx in range(1, len(entries)):
        if assigned_pages[idx] is not None:
            first_anchored_idx = idx
            break

    if first_anchored_idx is not None and first_anchored_idx > 1:
        curr_p = assigned_pages[first_anchored_idx]
        for idx in range(first_anchored_idx - 1, 0, -1):
            e = entries[idx]
            raw_p = e.get("pages", "1").strip()
            length = int(raw_p) if raw_p.isdigit() else 1
            tags = e.get("tags", {}) if isinstance(e.get("tags"), dict) else {}
            is_sub = "includedin" in tags or length == 0

            if is_sub:
                continue

            if idx == 1 and first_detected_start is not None:
                assigned_pages[1] = first_detected_start
            else:
                curr_p -= max(length, 1)
                assigned_pages[idx] = curr_p

        # Link included sub-entries (e.g. includedin:bb)
        for idx in range(1, first_anchored_idx):
            if assigned_pages[idx] is None:
                tags = entries[idx].get("tags", {}) if isinstance(entries[idx].get("tags"), dict) else {}
                if "includedin" in tags:
                    parent_code = tags["includedin"].lower()
                    for p_idx in range(1, len(entries)):
                        if entries[p_idx].get("entrycode", "").lower().endswith(parent_code):
                            assigned_pages[idx] = assigned_pages[p_idx]
                            break
                if assigned_pages[idx] is None:
                    assigned_pages[idx] = assigned_pages[idx - 1]

    # Step 4: Forward-propagate sequentially to fill remaining entries
    start_val = start_page or first_detected_start
    if start_val is None:
        if len(entries) > 1 and entries[1].get("pagel") == "i":
            start_val = 2
        else:
            start_val = 3

    current_page = assigned_pages[1] if assigned_pages[1] is not None else start_val
    for idx in range(1, len(entries)):
        if assigned_pages[idx] is not None:
            current_page = assigned_pages[idx]
        else:
            assigned_pages[idx] = current_page

        # Last entry as back cover
        if idx == len(entries) - 1 and entries[idx].get("pagel") == "c" and total_pages > 1:
            assigned_pages[idx] = total_pages
            continue

        raw_p = entries[idx].get("pages", "1").strip()
        length = int(raw_p) if raw_p.isdigit() else 1
        tags = entries[idx].get("tags", {}) if isinstance(entries[idx].get("tags"), dict) else {}
        is_sub = "includedin" in tags or length == 0

        if not is_sub:
            current_page += max(length, 1)

    # Step 5: Resolve page collisions and Bolderbast sub-entry conventions
    final_assigned = [p if p is not None else 1 for p in assigned_pages]
    page_counts: Dict[int, int] = {}
    for p in final_assigned:
        page_counts[p] = page_counts.get(p, 0) + 1

    page_seen: Dict[int, int] = {}
    results: List[Tuple[int, str]] = []
    for idx, (e, p) in enumerate(zip(entries, final_assigned)):
        if idx == 0:
            results.append((1, "a"))
            continue

        tags = e.get("tags", {}) if isinstance(e.get("tags"), dict) else {}
        is_sub = (
            "includedin" in tags
            or e.get("pages", "").strip() in ("0", "0+i", "0+c")
            or int(e.get("pages", "1") if e.get("pages", "").isdigit() else "1") == 0
        )

        if page_counts.get(p, 0) > 1:
            if is_sub:
                seq = page_seen.get(p, 0)
                sub_let = chr(ord("a") + seq)
                page_seen[p] = seq + 1
                suffix = page_suffix(p, total_pages, sub_letter=sub_let)
            else:
                has_sub_entries_on_page = any(
                    (
                        "includedin" in (entries[j].get("tags") or {})
                        or entries[j].get("pages", "").strip() in ("0", "0+i", "0+c")
                        or int(entries[j].get("pages", "1") if entries[j].get("pages", "").isdigit() else "1") == 0
                    )
                    for j, pj in enumerate(final_assigned)
                    if pj == p and j != idx
                )
                if has_sub_entries_on_page:
                    suffix = page_suffix(p, total_pages, sub_letter="")
                else:
                    seq = page_seen.get(p, 0)
                    sub_let = chr(ord("a") + seq)
                    page_seen[p] = seq + 1
                    suffix = page_suffix(p, total_pages, sub_letter=sub_let)
        else:
            suffix = page_suffix(p, total_pages, sub_letter="")

        results.append((p, suffix))

    return results


def update_entry_line(line: str, new_entry_code: str) -> str:
    """Replace entrycode column (0..12) in the original Bolderbast line, using '->' + [entrycode:...] if > 12 chars."""
    if len(new_entry_code) <= 12:
        code_col = new_entry_code.ljust(12)
        rest = line[12:]
        rest_cleaned = re.sub(r"\s*\[entrycode:[^\]]*\]", "", rest)
        return f"{code_col}{rest_cleaned}".rstrip()
    else:
        code_col = "->".ljust(12)
        rest = line[12:]
        if not re.search(r"\[entrycode:[^\]]*\]", rest, re.IGNORECASE):
            rest = f"{rest.rstrip()} [entrycode:{new_entry_code}]"
        return f"{code_col}{rest}".rstrip()


def reindex_block(
    block: L.Block,
    start_page: Optional[int] = None,
    total_pages_override: Optional[int] = None,
    archive_mapping: Optional[Dict[str, int]] = None,
    offset: int = 0,
    first_detected_start: Optional[int] = None
) -> Tuple[L.Block, List[Dict[str, Any]]]:
    """Renumber all entries of a DBI block by page."""
    header = block.header
    header_tags = L.tags_of(header)

    total_pages = total_pages_override
    if not total_pages:
        if "pages" in header_tags and header_tags["pages"].isdigit():
            total_pages = int(header_tags["pages"])
        else:
            total_pages = sum(int(e["pages"]) for e in block.entries() if e.get("pages", "").isdigit())
            total_pages = max(total_pages, 100)

    entries = block.entries()
    if not entries:
        return block, []

    positions_map = load_positions_from_db(block.code)

    computed = calculate_entry_pages(
        entries=entries,
        total_pages=total_pages,
        start_page=start_page,
        positions_map=positions_map,
        archive_mapping=archive_mapping,
        offset=offset,
        first_detected_start=first_detected_start
    )

    # Match h3 header spacing with the entry lines
    header_line = block.lines[0]
    if entries and len(block.lines) > 1:
        first_entry = entries[0].get("entrycode", "").strip()
        base_prefix, _ = split_entry_code(first_entry, block.code)
        if base_prefix:
            m_h = re.search(r"\bh[123]\b", header_line)
            if m_h:
                hcode = base_prefix[:12].ljust(12)
                rest = header_line[m_h.start():]
                header_line = f"{hcode} {rest}"

    new_lines = [header_line]
    changes = []

    entry_idx = 0
    for line in block.lines[1:]:
        if L.is_comment(line) or L.is_header(line) or len(line) < 26:
            new_lines.append(line)
            continue

        e = entries[entry_idx]
        orig_code = e.get("entrycode", "").strip()
        page_num, suffix = computed[entry_idx]

        # Preserve original prefix spacing
        base_prefix, _ = split_entry_code(orig_code, block.code)
        if not base_prefix:
            base_prefix = block.code

        new_code = f"{base_prefix}{suffix}"

        updated_line = update_entry_line(line, new_code)
        new_lines.append(updated_line)

        changes.append({
            "original_code": orig_code,
            "new_code": new_code,
            "page": page_num,
            "pages": e.get("pages", "1"),
            "storycode": e.get("storycode", ""),
            "title": e.get("title", ""),
        })
        entry_idx += 1

    return L.Block(block.code, new_lines), changes


def print_summary_table(changes: List[Dict[str, Any]]) -> None:
    """Print a formatted summary table of renumbering changes."""
    say("\n  📋 Tableau de conversion de la numérotation :", "cyan+bold")
    say("  " + "─" * 78, "gray")
    say(f"  {'Ancien code':<14} {'Nouveau code':<15} {'Page':<6} {'Nb p.':<6} {'Histoire / Titre'}", "bold")
    say("  " + "─" * 78, "gray")

    for c in changes:
        orig = c["original_code"]
        new = c["new_code"]
        pg = str(c["page"])
        nb = str(c["pages"])
        desc = c["title"] or c["storycode"] or "(sans titre)"
        if len(desc) > 34:
            desc = desc[:31] + "..."

        color = "green" if orig != new else "gray"
        say(f"  {orig:<14} → {new:<14} {pg:<6} {nb:<6} {desc}", color)

    say("  " + "─" * 78, "gray")


def run_reindexing(
    target: str,
    start_page: Optional[int] = None,
    total_pages: Optional[int] = None,
    offset: int = 0,
    archive_path: Optional[str] = None,
    in_place: bool = False,
    output_path: Optional[str] = None,
    check_dizni: bool = False,
    dry_run: bool = False
) -> Optional[Path]:
    """Run page-number reindexing for a DBI file, archive, or issue code."""
    target_path = Path(target)
    source_content = ""
    is_file = target_path.exists() and target_path.is_file()
    is_archive = is_file and target_path.suffix.lower() in (".cbz", ".cbr", ".pdf", ".zip")

    if is_archive:
        say(f"[*] Scan fourni : {target_path.name}", "cyan")
        archive_path = str(target_path)
        try:
            from ..pipeline.archive_loader import LazyArchive
            from ..pipeline.generator import parse_cover_metadata
            from ..db.inducks_db import InducksDb
            from ..db.reference_loader import parse_reference_issue

            archive = LazyArchive(archive_path)
            db = InducksDb()
            pub_code, issue_num, issdate, price = parse_cover_metadata(archive.get_page_bytes(0), archive_path, db=db)
            say(f"[*] Publication & numéro identifiés : {pub_code} #{issue_num}", "green+bold")

            ref_issue = parse_reference_issue(pub_code, issue_num)
            if ref_issue and ref_issue.entries:
                say(f"[✓] Index présent sur Inducks trouvé ({len(ref_issue.entries)} entrées officielles).", "green+bold")
                source_content = ref_issue.format_dbi()
                is_file = False
                if not total_pages:
                    total_pages = archive.total_pages
            else:
                say(f"[!] Aucun index officiel Inducks pour {pub_code} #{issue_num}. Bascule vers le générateur complet...", "yellow")
                from ..pipeline.generator import generate_issue_dbi
                _, gen_dbi, _ = generate_issue_dbi(archive_path, index_style="pagination")
                return Path(gen_dbi)
        except Exception as e:
            say(f"[ERREUR] Échec de l'analyse du scan : {e}", "red+bold")
            return None
    elif is_file:
        say(f"[*] Lecture de l'index source : {target_path}", "cyan")
        source_content = target_path.read_text(encoding="utf-8", errors="replace")
    else:
        from ..db.reference_loader import find_reference_dbi_file
        parts = target.split("/")
        if len(parts) == 2:
            found = find_reference_dbi_file(target, "")
            if found and os.path.exists(found):
                say(f"[*] Numéro officiel trouvé dans le SVN : {found}", "cyan")
                target_path = Path(found)
                source_content = target_path.read_text(encoding="utf-8", errors="replace")
                is_file = True

    if not source_content:
        say(f"[ERREUR] Impossible de charger l'index source : {target}", "red+bold")
        return None

    # Auto-detect companion archive if not specified
    archive_file = Path(archive_path) if archive_path else None
    if not archive_file and is_file:
        archive_file = find_companion_archive(target_path)
        if archive_file:
            say(f"[*] Archive correspondante détectée : {archive_file.name}", "cyan")

    archive_mapping = load_archive_sommario(archive_file) if archive_file else {}
    if archive_mapping:
        say(f"[✓] {len(archive_mapping)} correspondance(s) extraite(s) du sommaire de l'archive.", "green+bold")
    else:
        say("[*] Aucun sommaire détecté dans le scan (pagination par propagation des longueurs).", "gray")

    first_detected_start: Optional[int] = None
    # Auto-detect page offset from printed folio numbers if not forced
    if archive_file:
        auto_offset, detected_start = detect_scan_page_offset(archive_file)
        if offset == 0 and auto_offset != 0:
            offset = auto_offset
            say(f"[✓] Foliotage imprimé détecté par OCR : décalage de {offset:+d} appliqué (scan → folio).", "cyan+bold")
        if detected_start is not None:
            first_detected_start = detected_start
            say(f"[✓] Première page de contenu imprimée identifiée à la page {first_detected_start}.", "green+bold")

    blocks = L.split_blocks(source_content.splitlines())
    if not blocks or not any(b.code for b in blocks):
        say("[ERREUR] Aucun bloc de numéro valide (ligne h3) trouvé dans l'index.", "red+bold")
        return None

    say("  Calcul et alignement de la numérotation Bolderbast...", "cyan")

    all_changes = []
    reindexed_blocks = []

    for block in blocks:
        if not block.code:
            reindexed_blocks.append(block)
            continue

        entries = block.entries()
        paged_count = sum(1 for e in entries if is_paged(e.get("entrycode", "")))
        if paged_count > len(entries) // 2:
            say(f"[!] Attention : le bloc {block.code} semble déjà utiliser une numérotation par page ({paged_count}/{len(entries)} entrées).", "yellow")

        new_block, changes = reindex_block(
            block,
            start_page=start_page,
            total_pages_override=total_pages,
            archive_mapping=archive_mapping,
            offset=offset,
            first_detected_start=first_detected_start
        )
        reindexed_blocks.append(new_block)
        all_changes.extend(changes)

    print_summary_table(all_changes)

    changed_entries = sum(1 for c in all_changes if c["original_code"] != c["new_code"])
    say(f"\n[✓] {changed_entries} entrée(s) convertie(s) en pagination par page.", "green+bold")

    if dry_run:
        say("[*] Mode simulation (--dry-run) : aucun fichier n'a été écrit.", "cyan")
        return None

    if in_place and is_file:
        out_file = target_path
        bak_file = target_path.with_suffix(".dbi.bak")
        shutil.copy2(target_path, bak_file)
        say(f"[*] Sauvegarde créée : {bak_file.name}", "gray")
    elif output_path:
        out_file = Path(output_path)
    elif is_archive:
        out_file = target_path.with_suffix(".dbi")
    elif is_file:
        out_file = target_path.with_name(f"{target_path.stem}_paged.dbi")
    else:
        clean_name = re.sub(r"[^\w\d_-]+", "_", target)
        out_file = Path(f"{clean_name}_paged.dbi")

    out_lines = []
    for b in reindexed_blocks:
        out_lines.extend(b.lines)

    result_text = "\n".join(out_lines).rstrip() + "\n"
    out_file.write_text(result_text, encoding="utf-8")
    say(f"[✓] Index paginé enregistré dans : {out_file.resolve()}", "green+bold")

    if check_dizni:
        dizni_script = Path(__file__).resolve().parent / "dizni_check.py"
        if dizni_script.exists():
            say("\n[*] Lancement du contrôle Dizni sur l'index converti...", "cyan")
            subprocess.run([sys.executable, str(dizni_script), str(out_file)])

    return out_file


def main():
    parser = argparse.ArgumentParser(
        description="Convertit la numérotation d'un index Inducks (.dbi) de lettres vers pages (p001, p002...)"
    )
    parser.add_argument("source", help="Fichier .dbi source ou code de numéro (ex: it/TL 3701)")
    parser.add_argument("-s", "--start-page", type=int, default=None,
                        help="Page de début de la première histoire (défaut : auto / 3)")
    parser.add_argument("-t", "--total-pages", type=int, default=None,
                        help="Nombre total de pages du magazine (défaut : lu dans [pages:N])")
    parser.add_argument("--offset", type=int, default=0,
                        help="Décalage global à ajouter aux pages calculées (+/- N)")
    parser.add_argument("-a", "--archive", type=str, default=None,
                        help="Chemin vers une archive associée (.cbz, .cbr, .pdf) pour caler les pages réelles")
    parser.add_argument("-i", "--in-place", action="store_true",
                        help="Modifie directement le fichier source (crée un .bak)")
    parser.add_argument("-o", "--out", type=str, default=None,
                        help="Chemin du fichier de sortie")
    parser.add_argument("-c", "--check", action="store_true",
                        help="Lance le contrôle Dizni après conversion")
    parser.add_argument("--dry-run", action="store_true",
                        help="Affiche le tableau sans écrire de fichier")

    args = parser.parse_args()

    run_reindexing(
        target=args.source,
        start_page=args.start_page,
        total_pages=args.total_pages,
        offset=args.offset,
        archive_path=args.archive,
        in_place=args.in_place,
        output_path=args.out,
        check_dizni=args.check,
        dry_run=args.dry_run
    )


if __name__ == "__main__":
    main()
