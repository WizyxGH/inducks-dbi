"""Merge and audit generated DBI entries against an existing official Inducks reference issue."""

import re
from typing import Dict, List, Optional, Tuple

from ..accents import plain, restore_title
from ..db.inducks_db import InducksDb
from ..models import DbiEntry, DbiIssue
from .dbi_formatter import log_progress

try:
    from src.core.console import paint_line
except ImportError:
    paint_line = lambda s, *a, **kw: s


def match_entry_with_reference(
    ref_issue: Optional[DbiIssue],
    resolved_storycode: str,
    final_title: str,
    is_reprint: bool,
) -> Tuple[str, str, bool]:
    """Match a detected story against the Inducks reference index."""
    if not ref_issue:
        return resolved_storycode, final_title, False
    for ref_e in ref_issue.entries:
        if not ref_e.story_code:
            continue
        if resolved_storycode and ref_e.story_code == resolved_storycode:
            return resolved_storycode, (ref_e.title or final_title), True
        if (
            resolved_storycode
            and resolved_storycode.endswith("P")
            and ref_e.story_code.endswith("P")
            and ref_e.story_code.split("-")[0].strip() == resolved_storycode.split("-")[0].strip()
        ):
            return ref_e.story_code, (ref_e.title or final_title), True
        if ref_e.title and final_title:
            ref_t_plain = plain(ref_e.title).strip().lower()
            fin_t_plain = plain(final_title).strip().lower()
            if ref_t_plain and (ref_t_plain == fin_t_plain or ref_t_plain in fin_t_plain or fin_t_plain in ref_t_plain):
                sc = ref_e.story_code if (not resolved_storycode or is_reprint) else resolved_storycode
                return sc, ref_e.title, True
    return resolved_storycode, final_title, False


def enrich_entries_from_reference(
    issue: DbiIssue,
    ref_issue: Optional[DbiIssue],
    db: InducksDb,
    entry_pages: List[int],
    pub_code: str,
) -> None:
    """Enrich generated entries with information from an existing Inducks reference index."""
    if not ref_issue or not ref_issue.entries:
        return

    country = pub_code.split("/")[0]

    ref_by_story: Dict[str, List[DbiEntry]] = {}
    ref_by_title: Dict[str, List[DbiEntry]] = {}
    for ref_e in ref_issue.entries:
        sc = ref_e.story_code.strip()
        if sc:
            ref_by_story.setdefault(sc, []).append(ref_e)
            base_sc = sc.split("-")[0].strip()
            if base_sc != sc:
                ref_by_story.setdefault(base_sc, []).append(ref_e)
        t_clean = plain(ref_e.title).strip()
        if t_clean and len(t_clean) >= 3:
            ref_by_title.setdefault(t_clean, []).append(ref_e)

    used_refs = set()
    _pick_unused = lambda cands: next((c for c in (cands or []) if id(c) not in used_refs), None)

    for entry in issue.entries:
        matched_ref = None

        if entry.story_code:
            sc = entry.story_code.strip()
            matched_ref = _pick_unused(ref_by_story.get(sc)) or _pick_unused(ref_by_story.get(sc.split("-")[0].strip()))

        if not matched_ref and entry.title:
            t_clean = plain(entry.title).strip()
            matched_ref = _pick_unused(ref_by_title.get(t_clean))
            if not matched_ref:
                for ref_t, ref_cands in ref_by_title.items():
                    if len(ref_t) >= 5 and (ref_t in t_clean or t_clean in ref_t):
                        matched_ref = _pick_unused(ref_cands)
                        if matched_ref:
                            break

        if not matched_ref and entry.layout == "c":
            for ref_e in ref_issue.entries:
                if (ref_e.layout == "c" or ref_e.entry_code.endswith("a")) and id(ref_e) not in used_refs:
                    matched_ref = ref_e
                    break

        if matched_ref:
            used_refs.add(id(matched_ref))

            if matched_ref.story_code:
                entry.story_code = matched_ref.story_code
            if matched_ref.title:
                entry.title = restore_title(matched_ref.title, country)
            if matched_ref.hero:
                entry.hero = matched_ref.hero
            if matched_ref.plot:
                entry.plot = matched_ref.plot
            if matched_ref.writ:
                entry.writ = matched_ref.writ
            if matched_ref.art:
                entry.art = matched_ref.art
            if matched_ref.ink:
                entry.ink = matched_ref.ink

            for k, v in matched_ref.tags.items():
                if k in ("writ", "art", "plot", "ink", "hero", "xapp", "part", "xref"):
                    entry.tags[k] = v
                elif k not in entry.tags:
                    entry.tags[k] = v

            if entry.tags.get("hero") == "Walt Disney":
                del entry.tags["hero"]
            if "Walt Disney" in (entry.tags.get("xapp") or ""):
                entry.tags["xapp"] = re.sub(r"(?:,\s*)?Walt Disney", "", entry.tags["xapp"]).strip(", ")
                if not entry.tags["xapp"]:
                    del entry.tags["xapp"]

            if matched_ref.layout:
                entry.layout = matched_ref.layout
            if matched_ref.broken_pages and matched_ref.broken_pages != " ":
                entry.broken_pages = matched_ref.broken_pages

    ref_order = {id(r): idx for idx, r in enumerate(ref_issue.entries)}
    for ref_e in ref_issue.entries:
        if id(ref_e) not in used_refs:
            if ref_e.layout in ("a", "t", "i", "e") or (ref_e.story_code and not ref_e.story_code.startswith("X")):
                missing_entry = DbiEntry(
                    entry_code=ref_e.entry_code,
                    story_code=ref_e.story_code,
                    pages=ref_e.pages,
                    layout=ref_e.layout,
                    broken_pages=ref_e.broken_pages,
                    plot=ref_e.plot,
                    writ=ref_e.writ,
                    art=ref_e.art,
                    ink=ref_e.ink,
                    hero=ref_e.hero,
                    title=restore_title(ref_e.title, country),
                    tags=dict(ref_e.tags),
                )
                inserted = False
                inc_tag = missing_entry.tags.get("includedin", "")
                inc_match = re.search(r"p(\d+)", inc_tag)
                if inc_match:
                    target_page = int(inc_match.group(1))
                    host_idx = -1
                    for idx, (_e, p) in enumerate(zip(issue.entries, entry_pages)):
                        if p == target_page:
                            host_idx = idx
                    if host_idx != -1:
                        issue.entries.insert(host_idx + 1, missing_entry)
                        entry_pages.insert(host_idx + 1, target_page)
                        inserted = True

                if not inserted:
                    m_ref_p = re.search(r"p(\d+)", ref_e.entry_code or "")
                    explicit_page = int(m_ref_p.group(1)) if m_ref_p else None
                    is_cover_slot = (ref_e.layout == "c") or bool(re.search(r"(?:^|\d)a$", ref_e.entry_code or ""))
                    min_page = 1 if is_cover_slot else 2

                    ref_pos = ref_order.get(id(ref_e), len(ref_issue.entries))
                    for cur_idx, cur_e in enumerate(issue.entries):
                        cur_match = next((r for r in ref_issue.entries if id(r) in used_refs and (
                            (r.story_code and r.story_code == cur_e.story_code) or
                            (r.title and plain(r.title) == plain(cur_e.title))
                        )), None)
                        if cur_match and ref_order.get(id(cur_match), 0) > ref_pos:
                            issue.entries.insert(cur_idx, missing_entry)
                            if explicit_page is not None:
                                target_page = explicit_page
                            else:
                                prev_page = entry_pages[cur_idx - 1] if cur_idx > 0 else min_page
                                target_page = max(min_page, prev_page)
                            entry_pages.insert(cur_idx, target_page)
                            inserted = True
                            break

                if not inserted:
                    issue.entries.append(missing_entry)
                    m_ref_p = re.search(r"p(\d+)", ref_e.entry_code or "")
                    last_p = int(m_ref_p.group(1)) if m_ref_p else (entry_pages[-1] + 1 if entry_pages else 1)
                    entry_pages.append(last_p)

                used_refs.add(id(ref_e))
                log_progress(f"  [i] Entrée pré-indexée intégrée d'Inducks : {ref_e.entry_code} ({ref_e.story_code or ref_e.title[:25]})")


def print_audit_comparison(
    issue: DbiIssue,
    ref_issue: DbiIssue,
    pub_code: str,
    issue_num: str,
    total_pages: int,
    dim_bar: str,
    sub_bar: str,
) -> None:
    """Print detailed comparison between generated index and Inducks reference."""
    print(f"\n{dim_bar}", flush=True)
    print(paint_line("  [*] 🔍 AUDIT COMPARATIF vs INDUCKS OFFICIEL"), flush=True)
    print(f"{dim_bar}", flush=True)
    print(paint_line(f"  [i] Publication : {pub_code} #{issue_num}"), flush=True)
    print(paint_line(f"  [i] Pages Scan : {total_pages} | Pages Inducks : {ref_issue.pages}"), flush=True)
    print(paint_line(f"  [i] Entrées Détectées : {len(issue.entries)} | Entrées Officielles : {len(ref_issue.entries)}"), flush=True)
    print(sub_bar, flush=True)

    ref_by_code = {e.entry_code: e for e in ref_issue.entries}
    matched = 0
    for e in issue.entries:
        ref_e = ref_by_code.get(e.entry_code)
        if ref_e:
            sc_match = "✓" if ref_e.story_code == e.story_code else "≠"
            log_progress(
                f"  [{sc_match}] {e.entry_code}: scan={e.story_code} ({e.pages}p) | ref={ref_e.story_code} ({ref_e.pages}p)",
                kind="ok" if sc_match == "✓" else "warn",
            )
            if sc_match == "✓":
                matched += 1
        else:
            log_progress(f"  [+] {e.entry_code}: scan={e.story_code} ({e.pages}p) (absent de la référence)", kind="warn")
    score = (matched / max(1, len(issue.entries))) * 100
    print(sub_bar, flush=True)
    match_tag = "[CERTIFIÉ]" if score >= 90 else "[!]"
    log_progress(f"  {match_tag} Taux de concordance des codes d'histoires : {score:.1f}%")
    print(f"{dim_bar}\n", flush=True)
