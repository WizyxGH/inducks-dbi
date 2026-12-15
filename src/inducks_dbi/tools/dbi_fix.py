"""Propose index fixes for an issue already on Inducks, from the index alone (no scans):
python dbi_fix.py fr/JM 3880-81 [--outdir <dir>]

1. Reads the official block from local Inducks SVN (INDUCKS_SVN_DIR), never modifying it.
2. Runs Dizni ('-xuc -h', DBFileImprover) to list its auto-fixes while keeping official formatting.
3. Applies database-backed fixes (storycode spacing, missing pagel when the indexer uses it).
4. Lists remaining Dizni messages for manual review.
"""
import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from . import dizni_check as D
from ..db.inducks_db import DB_PATH
from .. import lines as L

SEVERITIES = D.SEVERITIES
say = D.say


def find_official(country: str, issue: str) -> Tuple[Path, L.Block]:
    svn = D.svn_root()
    for path in D.index_paths(svn, D.country_files(country)):
        for block in L.split_blocks(D.read_index(path)[0]):
            if block.code == L.norm(issue):
                return path, block
    raise ValueError(f"{country}/{issue} absent des index officiels du SVN ({svn})")


def dizni_copy(path: Path, country: str, block: L.Block) -> L.Block:
    """The block as Dizni copies it ('improved copy'), read from the .cpy file it writes."""
    work = Path(tempfile.mkdtemp(dir=D.cache_dir(), prefix="fix_"))
    try:
        shutil.copy2(path, work / path.name)
        subprocess.run([str(D.ensure_dizni()), "-xuc", "-q", "-f", path.name, "-y", country, "-h",
                        "-C", D.svn_root().as_posix() + "/", "-D", work.as_posix() + "/"],
                       capture_output=True, text=True, errors="replace")
        copy = work / (path.stem + ".cpy")
        if not copy.exists() or not copy.stat().st_size:
            return block
        for candidate in L.split_blocks(D.read_index(copy)[0]):
            if candidate.code == block.code:
                return candidate
        return block
    finally:
        shutil.rmtree(work, ignore_errors=True)


def with_field(line: str, name: str, value: str) -> str:
    a, b = L.COLUMNS[name]
    line = line.ljust(b)
    return line[:a] + value.ljust(b - a)[: b - a] + line[b:]


def rule_corrections(block: L.Block) -> Tuple[L.Block, List[str]]:
    """Line-by-line fixes justified by the Inducks database."""
    changes: List[str] = []
    if not os.path.exists(DB_PATH):
        return block, [f"base Inducks locale absente ({DB_PATH}) : règles non appliquées"]
    conn = sqlite3.connect(DB_PATH)
    # Only propose pagel if this issue's indexer normally fills it (some pubs omit 4, others always write it).
    stories = [e for e in block.entries() if e["pages"].isdigit() and int(e["pages"]) > 0
               and e["pagel"] not in ("c", "i", "t", "a", "g")]
    pagel_used = bool(stories) and sum(1 for e in stories if e["pagel"]) * 2 >= len(stories)
    try:
        out = [block.lines[0]]
        for line in block.lines[1:]:
            if L.is_comment(line) or L.is_header(line) or len(line) < 26:
                out.append(line)
                continue
            entry = L.parse_entry(line)
            code = entry["storycode"]
            fixed = line
            if code and code not in ("?", "->") and line[12:26].strip() == code and \
                    not conn.execute("SELECT 1 FROM stories WHERE storycode = ?", (code,)).fetchone():
                rows = conn.execute("SELECT storycode FROM stories WHERE REPLACE(storycode, ' ', '') = ?",
                                    (code.replace(" ", ""),)).fetchall()
                if len(rows) == 1 and len(rows[0][0]) <= 14:
                    fixed = with_field(fixed, "storycode", rows[0][0])
                    changes.append(f"{entry['entrycode']} : code « {code} » → « {rows[0][0]} » (espacement d'Inducks)")
                    code = rows[0][0]
            if pagel_used and not entry["pagel"] and not entry["part"] and entry["pages"].isdigit()                     and int(entry["pages"]) > 0 and code:
                row = conn.execute("SELECT entirepages, rowsperpage FROM storyversions "
                                   "WHERE storycode = ? AND storyversioncode = ?", (code, code)).fetchone()
                if row and str(row[0]) == entry["pages"] and str(row[1] or "").isdigit() and int(row[1]) > 0 \
                        and len(str(row[1])) <= 2:
                    fixed = with_field(fixed, "pagel", str(row[1]))
                    changes.append(f"{entry['entrycode']} : bandes par page « {row[1]} » (histoire {code} "
                                   f"de {row[0]} p., même longueur ici)")
            out.append(fixed)
        return L.Block(block.code, out), changes
    finally:
        conn.close()


def propose(country: str, issue: str, outdir: Optional[str] = None) -> Path:
    path, official = find_official(country, issue)
    say(f"[*] {country}/{official.code} : index officiel lu dans {path.relative_to(D.svn_root())}")
    copied = dizni_copy(path, country, official)
    dizni_fixes = [line for line in copied.lines if "[/`" in line]
    proposed, changes = rule_corrections(official)
    target = f"{country}/{official.code}"
    messages = [m for m in D.baseline(D.ensure_dizni(), D.svn_root()) if D.concerns(m, [target])]

    for line in dizni_fixes:
        say(f"[!] Correction proposée par Dizni (à reporter si elle est juste) : {line.strip()}")
    for change in changes:
        say(f"[OK] {change}")
    if messages:
        say(f"[!] {len(messages)} message(s) de Dizni sur ce numéro, à vérifier à la main :")
        for m in messages:
            say(f"      [{SEVERITIES[m.severity]}] {m.line()}", kind="error" if m.severity <= 2 else "warn")
    else:
        say("[OK] Dizni ne signale rien sur ce numéro")

    out = Path(outdir or ".")
    out.mkdir(parents=True, exist_ok=True)
    name = f"{country}_{official.code.replace(' ', '_')}.fix.dbi"
    target_file = out / name
    target_file.write_bytes(("\r\n".join(proposed.lines) + "\r\n").encode("utf-8", errors="surrogateescape"))
    say(f"[SUCCÈS] Index proposé ({len(changes)} correction(s) de règle) -> {target_file}")
    return target_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Correction proposée de l'index d'un numéro déjà sur Inducks.")
    parser.add_argument("issue", nargs="+", help="numéro Inducks : fr/JM 3880-81 (ou fr/JM 3880-81 en un seul argument)")
    parser.add_argument("--outdir", default=None, help="dossier du fichier proposé (défaut : dossier courant)")
    args = parser.parse_args()
    code = " ".join(args.issue).strip()
    if "/" not in code:
        say("[ERREUR] numéro attendu sous la forme pays/PUB numéro (fr/JM 3880-81)")
        return 2
    country, issue = code.split("/", 1)
    try:
        propose(country.lower(), issue, args.outdir)
    except (RuntimeError, ValueError, OSError) as err:
        say(f"[ERREUR] {err}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
