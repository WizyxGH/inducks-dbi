"""Formatting, entry-code assignment, file export, and Dizni validation for generated .dbi issues."""

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from inducks_dbi.lines import page_suffix
from ..db.inducks_db import InducksDb
from ..models import DbiEntry, DbiIssue

try:
    from src.core.console import paint_line, color_enabled
except ImportError:
    paint_line = lambda s, *a, **kw: s
    color_enabled = lambda: False

INDEX_STYLES = ("auto", "pagination", "letters")


def log_progress(step: str, detail: str = "", kind: Optional[str] = None):
    """Print a log line using shared console colors; `kind` overrides the trailing tag style."""
    text = f"{step} {detail}" if detail else step
    lead = text[:len(text) - len(text.lstrip("\n"))]
    print(lead + paint_line(text.lstrip("\n"), kind=kind), flush=True)


def colorize_dbi(dbi_text: str) -> str:
    """Colorize Bolderbast .dbi preview for console output."""
    if not color_enabled():
        return dbi_text

    lines = []
    for line in dbi_text.splitlines():
        if not line.strip():
            lines.append(line)
            continue

        if re.match(r"^[A-Z0-9/_ -]{1,12}\s+h[1-4]\b", line):
            def _color_head_tags(m):
                return f"\033[90m[{m.group(1)}:\033[36m{m.group(2)}\033[90m]\033[0m"
            colored = re.sub(r"\[([a-zA-Z0-9_]+):([^\]]+)\]", _color_head_tags, line)
            m_head = re.match(r"^([A-Z0-9/_ -]{1,12}\s+h[1-4])(.*)$", colored)
            if m_head:
                lines.append(f"\033[1;36m{m_head.group(1)}\033[0m{m_head.group(2)}")
            else:
                lines.append(colored)
            continue

        if len(line) >= 52:
            ec = f"\033[36m{line[0:12]}\033[0m"
            sc_raw = line[12:26]
            sc = f"\033[1;32m{sc_raw}\033[0m" if sc_raw.strip() else sc_raw
            pg = f"\033[1;33m{line[26:28]}\033[0m"
            bp = f"\033[90m{line[28]}\033[0m"
            pl_raw = line[29:31]
            pl = f"\033[1;35m{pl_raw}\033[0m" if pl_raw.strip() else pl_raw
            sp = line[31]
            creators = f"\033[90m{line[32:48]}\033[0m"
            hero_raw = line[48:52]
            hero = f"\033[1;33m{hero_raw}\033[0m" if hero_raw.strip() else hero_raw

            tail = line[52:]
            def _color_entry_tags(m):
                return f"\033[90m[{m.group(1)}:\033[36m{m.group(2)}\033[90m]\033[0m"
            tail_colored = re.sub(r"\[([a-zA-Z0-9_]+):([^\]]+)\]", _color_entry_tags, tail)

            lines.append(f"{ec}{sc}{pg}{bp}{pl}{sp}{creators}{hero}{tail_colored}")
        else:
            lines.append(line)

    return "\n".join(lines)


def inducks_page_count(db: Optional[InducksDb], pub_code: str, issue_num: str, ref_issue=None) -> int:
    """Issue page count according to Inducks (0 if unknown)."""
    pages = getattr(ref_issue, "pages", 0) or 0
    if not pages and db:
        meta = db.get_issue_metadata(pub_code, issue_num) or {}
        pages = meta.get("pages") or 0
    try:
        return int(str(pages).strip() or 0)
    except ValueError:
        return 0


def resolve_index_style(style: str, inducks_pages: int, total_pages: int) -> str:
    """'auto' style: pagination if Inducks page count matches archive page count."""
    if style != "auto":
        return style
    return "pagination" if inducks_pages and inducks_pages == total_pages else "letters"


def letter_suffix(position: int) -> str:
    """Entry suffix in 'letters' style: 0->a .. 25->z, 26->za .. 51->zz."""
    return chr(ord("a") + position) if position < 26 else f"z{chr(ord('a') + position - 26)}"


def assign_entry_codes(entries: List[DbiEntry], pages: List[int], prefix: str, total_pages: int,
                       style: str) -> None:
    """Assign entry codes by index style; entries[i] starts at pages[i].
    Bolderbast (xe24, xe18): only the cover (entry a, page 1) may have pagel='c'.
    If the cover is not indexed in 'letters' style, numbering starts at 'b'.
    """
    order = sorted(range(len(entries)), key=lambda i: (pages[i], i))
    seen_pages: Dict[int, int] = {}
    has_cover = bool(order and pages[order[0]] == 1 and entries[order[0]].layout == "c")
    for position, i in enumerate(order):
        p = pages[i]
        if not (p == 1 and entries[i].layout == "c" and seen_pages.get(1, 0) == 0):
            if entries[i].layout == "c":
                entries[i].layout = "i"
        if style == "letters":
            letter_pos = position if has_cover else position + 1
            suffix = letter_suffix(letter_pos)
        else:
            count_for_p = seen_pages.get(p, 0)
            seen_pages[p] = count_for_p + 1
            if p == 1:
                suffix = "a" if (count_for_p == 0 and entries[i].layout == "c") else chr(ord("b") + max(0, count_for_p - (1 if has_cover else 0)))
            else:
                base_suf = page_suffix(p, total_pages)
                suffix = base_suf if count_for_p == 0 else f"{base_suf}{chr(ord('a') + count_for_p - 1)}"
        entries[i].entry_code = f"{prefix}{suffix}"
    entries[:] = [entries[i] for i in order]


def finalize_dbi_outputs(
    *,
    issue: DbiIssue,
    pub_code: str,
    issue_num: str,
    archive_path: str,
    output_dir: Optional[str],
    db: InducksDb,
    no_save: bool,
    export_inedits: bool,
    certified: bool = False,
) -> Tuple[str, str]:
    """Format .dbi/.json/(optional .fsb/.dbs), optionally save to disk, and emit copyable preview JSON."""
    dbi_text = issue.format_dbi()
    dumili_json = issue.to_dumili_json()
    clean_pub = pub_code.replace("/", "_")
    base_name = f"{clean_pub}_{issue_num}"

    generated_files = [
        {"name": f"{base_name}.dbi", "kind": "dbi", "content": dbi_text},
        {"name": f"{base_name}.json", "kind": "json", "content": dumili_json},
    ]

    dbi_path = ""
    json_path = ""

    if no_save:
        if export_inedits:
            from .story_exporter import export_inedits_for_issue
            with tempfile.TemporaryDirectory(prefix="dbi_preview_") as tmp_dir:
                exported_inedits = export_inedits_for_issue(
                    issue=issue,
                    pub_code=pub_code,
                    issue_num=issue_num,
                    db=db,
                    output_dir=tmp_dir,
                    issue_date=issue.issue_date or "",
                )
                for exp_path, target_loc in exported_inedits.items():
                    try:
                        with open(exp_path, "r", encoding="utf-8") as ef:
                            content = ef.read()
                        generated_files.append({
                            "name": os.path.basename(exp_path),
                            "kind": Path(exp_path).suffix.lstrip(".") or "txt",
                            "targetLoc": target_loc,
                            "content": content,
                        })
                    except Exception:
                        pass
        log_progress("\n[APERÇU] Mode texte seul activé : aucun fichier enregistré sur le disque.")
    else:
        target_dir = output_dir or os.path.dirname(archive_path)
        os.makedirs(target_dir, exist_ok=True)
        dbi_path = os.path.join(target_dir, f"{base_name}.dbi")
        json_path = os.path.join(target_dir, f"{base_name}.json")
        with open(dbi_path, "w", encoding="utf-8") as f:
            f.write(dbi_text)
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(dumili_json)

        prefix = "Index officiel certifié" if certified else "Fichier Inducks .dbi"
        json_prefix = "Payload DuMILi certifié" if certified else "Payload DuMILi JSON"
        log_progress(f"\n[SUCCÈS] {prefix} généré -> {dbi_path}")
        log_progress(f"[SUCCÈS] {json_prefix} généré -> {json_path}")

        if export_inedits:
            from .story_exporter import export_inedits_for_issue
            exported_inedits = export_inedits_for_issue(
                issue=issue,
                pub_code=pub_code,
                issue_num=issue_num,
                db=db,
                output_dir=target_dir,
                issue_date=issue.issue_date or "",
            )
            for exp_path, target_loc in exported_inedits.items():
                log_progress(f"[SUCCÈS] Inédits exportés -> {exp_path} (destination Inducks : {target_loc})")
                try:
                    with open(exp_path, "r", encoding="utf-8") as ef:
                        content = ef.read()
                    generated_files.append({
                        "name": os.path.basename(exp_path),
                        "kind": Path(exp_path).suffix.lstrip(".") or "txt",
                        "targetLoc": target_loc,
                        "content": content,
                    })
                except Exception:
                    pass

    payload = {
        "baseName": base_name,
        "saved": not no_save,
        "outputDir": "" if no_save else (output_dir or os.path.dirname(archive_path)),
        "files": generated_files,
    }
    print("<<<DBI_PREVIEW_JSON>>>", flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print("<<<END_DBI_PREVIEW_JSON>>>", flush=True)
    return dbi_path, json_path


def run_dizni_check(dbi_path: str, country: str, full_audit: bool = False) -> None:
    """Validate generated index with Dizni (local Inducks SVN).
    Default: instant check (< 1s via `dizni -xuc`). With full_audit=True: full SVN diff (~4 min)."""
    from ..tools import dizni_check
    if full_audit:
        log_progress("\n[*] Audit comparatif complet Dizni (SVN complet, ~4 min)…")
        try:
            dizni_check.report(dizni_check.check_dbi(dbi_path, country), country)
        except (RuntimeError, ValueError, OSError) as err:
            log_progress(f"[!] Contrôle Dizni impossible : {err}")
    else:
        log_progress("\n[*] Contrôle de conformité Dizni (instantané)…")
        try:
            dizni_check.check_single_dbi_fast(dbi_path, country)
        except (RuntimeError, ValueError, OSError) as err:
            log_progress(f"[!] Contrôle Dizni impossible : {err}")
