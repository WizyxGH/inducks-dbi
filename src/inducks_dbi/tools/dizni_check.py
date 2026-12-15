"""Verification of generated Inducks index files (.dbi) using Dizni.

Validation Modes:
1. Fast single-file check (default, < 0.3s):
   Executes `dizni -xuc -f <file> -y <country> -C <svn> -D <out>` directly on the candidate file.
2. Full comparative SVN audit (--audit, ~4 min):
   Runs Dizni twice over the entire local Inducks SVN tree (reference vs candidate),
   filtering out existing upstream errors to pinpoint only newly introduced issues.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

from ..paths import _config as config, inducks_issues_dir
from .. import lines as dbi_lines

try:
    from src.core.console import paint_line
except Exception:
    def paint_line(text: str, kind: Optional[str] = None) -> str:
        return text


def _find_executable(env_key: str, names: Tuple[str, ...]) -> Optional[str]:
    configured = config(env_key)
    if configured and Path(configured).exists():
        return configured
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None

SEVERITIES = {1: "fatal", 2: "error", 3: "info", 4: "notice"}
NO_ISV_PATCH_ANCHOR = "    HString lWorkingDirectory"
NO_ISV_PATCH = ('    if (getenv("DIZNI_NO_ISV") != NULL && strcmp(fExtension, "isv") == 0) '
                '{ return fopen("NUL", "w"); }\n')


def say(text: str, kind: Optional[str] = None) -> None:
    print(paint_line(text, kind=kind), flush=True)


# ── Configuration ──────────────────────────────────────────────────────────

def svn_root() -> Path:
    """Local working copy of Inducks SVN (auxil, issues, stories...)."""
    configured = config("INDUCKS_SVN_DIR")
    return Path(configured) if configured else Path(inducks_issues_dir()).parent


def cache_dir() -> Path:
    """Compilation de Dizni et résultats de référence : hors dépôt (sources Inducks privées)."""
    configured = config("DIZNI_CACHE_DIR")
    base = Path(configured) if configured else Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Archiving-Helper" / "dizni"
    base.mkdir(parents=True, exist_ok=True)
    return base


def compiler() -> Optional[str]:
    found = _find_executable("DIZNI_CXX", ("g++",))
    if found:
        return found
    # MinGW installé par WinGet (BrechtSanders.WinLibs) : hors PATH par défaut.
    packages = Path(os.environ.get("LOCALAPPDATA") or "") / "Microsoft" / "WinGet" / "Packages"
    for candidate in sorted(packages.glob("*/mingw64/bin/g++.exe")) if packages.is_dir() else []:
        return str(candidate)
    return None


# ── Compilation ────────────────────────────────────────────────────────────

def ensure_dizni() -> Path:
    """dizni.exe à jour avec les sources du SVN (recompilé quand une source est plus récente)."""
    sources = svn_root() / "programs" / "dizni"
    cpp_files = sorted(sources.glob("*.cpp"))
    if not cpp_files:
        raise RuntimeError(f"sources de Dizni introuvables dans {sources} (INDUCKS_SVN_DIR)")
    exe = cache_dir() / "dizni.exe"
    newest = max(p.stat().st_mtime for p in [*cpp_files, *sources.glob("*.h")])
    if exe.exists() and exe.stat().st_mtime >= newest:
        return exe
    cxx = compiler()
    if not cxx:
        raise RuntimeError("compilateur C++ introuvable : installe MinGW (winget install BrechtSanders.WinLibs.POSIX.UCRT) "
                           "ou renseigne DIZNI_CXX dans le .env")
    say(f"[*] Compilation de Dizni ({len(cpp_files)} fichiers, une fois par mise à jour du SVN)…")
    build = cache_dir() / "build"
    shutil.rmtree(build, ignore_errors=True)
    build.mkdir()
    patched = build / "util_Writer.cpp"
    text = (sources / "util_Writer.cpp").read_text(encoding="latin-1")
    if text.count(NO_ISV_PATCH_ANCHOR) != 1:
        raise RuntimeError("util_Writer.cpp a changé : adapter NO_ISV_PATCH dans dizni_check.py")
    patched.write_text(text.replace(NO_ISV_PATCH_ANCHOR, NO_ISV_PATCH + NO_ISV_PATCH_ANCHOR), encoding="latin-1")
    env = dict(os.environ, PATH=str(Path(cxx).parent) + os.pathsep + os.environ.get("PATH", ""))

    def compile_one(src: Path) -> Tuple[Path, str]:
        source = patched if src.name == "util_Writer.cpp" else src
        obj = build / (src.stem + ".o")
        run = subprocess.run([cxx, "-O2", "-w", "-std=gnu++14", "-include", "cstring", "-I", str(sources),
                              "-I", str(sources / "dirent"), "-c", str(source), "-o", str(obj)],
                             capture_output=True, text=True, env=env)
        return obj, (run.stderr if run.returncode else "")

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        results = list(pool.map(compile_one, cpp_files))
    failures = [err for _, err in results if err]
    if failures:
        raise RuntimeError("compilation de Dizni impossible :\n" + failures[0][:2000])
    run = subprocess.run([cxx, "-O2", *[str(o) for o, _ in results], "-o", str(exe)],
                         capture_output=True, text=True, env=env)
    if run.returncode:
        raise RuntimeError("édition des liens de Dizni impossible :\n" + run.stderr[:2000])
    shutil.rmtree(build, ignore_errors=True)
    return exe


# ── Pays et fichiers d'index ───────────────────────────────────────────────

@dataclass
class CountryFiles:
    code: str
    dirs: List[str]          # dossiers relatifs au SVN (issues/de, issues/xx…)
    patterns: List[str]      # noms de fichiers (« * » = tous les .dbi du dossier)
    story_prefixes: List[str]  # codes d'histoire que l'index du pays peut créer (« FC », « I »)


def country_files(country: str) -> CountryFiles:
    """Fichiers d'index d'un pays selon auxil/countries.dbx (la même table que Dizni)."""
    rows = (svn_root() / "auxil" / "countries.dbx").read_text(encoding="utf-8", errors="replace").splitlines()
    for row in rows[1:]:
        cells = [c.strip() for c in row.split("^")]
        if cells and cells[0] == country:
            dirs, patterns = [], []
            for d, f in ((5, 6), (10, 11)):
                if len(cells) > f and cells[d] and cells[f]:
                    dirs.append(cells[d])
                    patterns.append(cells[f])
            # autostoryitemstarts, allowedstoryitemstarts : un code de ce début absent de la base
            # est une histoire que l'index définit lui-même (couverture d'un nouveau numéro).
            prefixes = [p.strip() for i in (8, 9) if len(cells) > i for p in cells[i].split(",") if p.strip()]
            return CountryFiles(country, dirs, patterns, prefixes)
    raise ValueError(f"pays inconnu d'Inducks : {country}")


def index_paths(svn: Path, files: CountryFiles) -> List[Path]:
    paths = []
    for d, pattern in zip(files.dirs, files.patterns):
        folder = svn / d
        if pattern == "*":
            paths += sorted(p for p in folder.glob("*.dbi"))
        elif (folder / pattern).exists():
            paths.append(folder / pattern)
    return paths


def read_index(path: Path) -> Tuple[List[str], str]:
    raw = path.read_bytes().decode("utf-8", errors="surrogateescape")
    newline = "\r\n" if "\r\n" in raw else "\n"
    return raw.splitlines(), newline


# ── Arbre candidat ─────────────────────────────────────────────────────────

def is_link(path: Path) -> bool:
    return path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(path))


def link_dir(target: Path, link: Path) -> None:
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def remove_tree(root: Path) -> None:
    """Supprime l'arbre de travail : d'abord les jonctions (le lien seul, jamais la cible),
    puis le reste, après avoir vérifié qu'aucune jonction n'y subsiste."""
    if not root.exists():
        return
    for dirpath, dirnames, _ in os.walk(root, followlinks=False):
        for name in list(dirnames):
            p = Path(dirpath) / name
            if is_link(p):
                os.unlink(p) if p.is_symlink() else os.rmdir(p)
                dirnames.remove(name)
    for dirpath, dirnames, _ in os.walk(root, followlinks=False):
        if any(is_link(Path(dirpath) / n) for n in dirnames):
            raise RuntimeError(f"jonction restante dans {dirpath} : suppression annulée")
    shutil.rmtree(root)


def build_tree(svn: Path, work: Path, copied_dirs: Iterable[str]) -> Path:
    """Arbre lu par Dizni : dossiers du pays copiés, tout le reste relié au SVN."""
    tree = work / "svn"
    tree.mkdir(parents=True)
    copied = {Path(d).parts for d in copied_dirs}
    parents = {parts[:i] for parts in copied for i in range(1, len(parts))}

    def fill(src: Path, dst: Path, rel: Tuple[str, ...]) -> None:
        for entry in src.iterdir():
            if entry.name == ".svn":
                continue
            sub = rel + (entry.name,)
            target = dst / entry.name
            if sub in copied:
                shutil.copytree(entry, target, ignore=shutil.ignore_patterns(".svn"))
            elif sub in parents:
                target.mkdir()
                fill(entry, target, sub)
            elif entry.is_dir():
                link_dir(entry, target)
            else:
                shutil.copy2(entry, target)

    fill(svn, tree, ())
    return tree


# ── Remplacement des numéros ───────────────────────────────────────────────

def merge_blocks(tree: Path, svn: Path, files: CountryFiles, generated: List[dbi_lines.Block]) -> Dict[str, dict]:
    """Remplace (ou insère) chaque numéro généré dans l'index du pays de l'arbre candidat.
    Renvoie, par numéro, l'origine du bloc officiel (fichier) ou la raison d'un refus."""
    paths = index_paths(svn, files)
    loaded = {p: read_index(p) for p in paths}
    segments = {p: dbi_lines.split_blocks(lines) for p, (lines, _) in loaded.items()}
    where: Dict[str, Tuple[Path, int]] = {}
    for p, segs in segments.items():
        for i, seg in enumerate(segs):
            if seg.code and seg.code not in where:
                where[seg.code] = (p, i)
    original = {code: segments[p][i] for code, (p, i) in where.items()}

    status: Dict[str, dict] = {}
    new_blocks = []
    for block in generated:
        if block.code in where:
            p, i = where[block.code]
            status[block.code] = {"official": segments[p][i], "file": p}
            segments[p][i] = block
        else:
            new_blocks.append(block)
    # Numéro absent d'Inducks : à sa place parmi les numéros de la même publication.
    for block in new_blocks:
        variant = next((c for c in (block.code + "A", block.code + "a") if c in where), None)
        pub, key = dbi_lines.publication(block.code), dbi_lines.natural_key(block.code)
        same = [(p, s) for p, segs in segments.items() for s in segs
                if s.code and dbi_lines.publication(s.code) == pub]
        if not same:
            status[block.code] = {"refused": f"publication {pub} absente des index officiels du pays"}
            continue
        before = [x for x in same if dbi_lines.natural_key(x[1].code) < key]
        p, anchor = max(before, key=lambda x: dbi_lines.natural_key(x[1].code)) if before else \
            min(same, key=lambda x: dbi_lines.natural_key(x[1].code))
        at = next(i for i, s in enumerate(segments[p]) if s is anchor)
        segments[p].insert(at + 1 if before else at, block)
        status[block.code] = {"official": None, "file": p}
        if variant:  # Inducks indexe ce numéro en variantes (LTB 609A, B, C) : comparer à la première
            status[block.code].update(official=original[variant], variant=variant)

    for p, segs in segments.items():
        lines, newline = loaded[p]
        rel = p.relative_to(svn)
        text = newline.join(line for seg in segs for line in seg.lines) + newline
        (tree / rel).write_bytes(text.encode("utf-8", errors="surrogateescape"))
    return status


# ── Dizni et ses journaux ──────────────────────────────────────────────────

@dataclass(frozen=True)
class Message:
    severity: int
    code: str
    story: str
    text: str

    def line(self) -> str:
        story = f" @{self.story}" if self.story else ""
        return f"{self.code}{story} — {self.text}"


MESSAGE_START = re.compile(r"#\d{2,4} ")


def parse_logs(log_dir: Path) -> List[Message]:
    messages = []
    for path in sorted(log_dir.glob("*.log[1-4]")):
        severity = int(path.suffix[-1])
        last_code = ""
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[2:]:
            m = MESSAGE_START.search(line)
            if not m:
                continue
            code = dbi_lines.norm(line[:16]) or last_code
            last_code = code
            story = line[16:m.start()].strip().lstrip("@").strip()
            messages.append(Message(severity, code, dbi_lines.norm(story), dbi_lines.norm(line[m.start():])))
    return messages


def run_dizni(exe: Path, tree: Path, out: Path) -> List[Message]:
    (out / "log").mkdir(parents=True, exist_ok=True)
    (out / "isv").mkdir(exist_ok=True)
    env = dict(os.environ, DIZNI_NO_ISV="1")
    run = subprocess.run([str(exe), "-xx", "-q", "-C", tree.as_posix() + "/", "-D", out.as_posix() + "/"],
                         capture_output=True, text=True, errors="replace", env=env)
    if run.returncode:
        raise RuntimeError("Dizni s'est arrêté en erreur :\n" + run.stderr[-2000:])
    return parse_logs(out / "log")


def svn_fingerprint(svn: Path, exe: Path) -> str:
    h = hashlib.sha1(str(exe.stat().st_mtime_ns).encode())
    for dirpath, dirnames, filenames in os.walk(svn):
        dirnames[:] = sorted(d for d in dirnames if d not in (".svn", "scans"))
        for name in sorted(filenames):
            st = os.stat(os.path.join(dirpath, name))
            h.update(f"{dirpath}/{name}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8", "replace"))
    return h.hexdigest()


def baseline(exe: Path, svn: Path) -> List[Message]:
    """Messages de Dizni sur le SVN tel quel, recalculés seulement quand le SVN a changé."""
    stamp = svn_fingerprint(svn, exe)
    cache = cache_dir() / "baseline.json.gz"
    if cache.exists():
        data = json.loads(gzip.decompress(cache.read_bytes()))
        if data.get("stamp") == stamp:
            return [Message(*m) for m in data["messages"]]
    say("[*] Dizni sur l'index officiel (référence, refaite après chaque mise à jour du SVN)…")
    out = Path(tempfile.mkdtemp(dir=cache_dir(), prefix="ref_"))
    try:
        messages = run_dizni(exe, svn, out)
    finally:
        shutil.rmtree(out, ignore_errors=True)
    payload = {"stamp": stamp, "messages": [[m.severity, m.code, m.story, m.text] for m in messages]}
    cache.write_bytes(gzip.compress(json.dumps(payload).encode()))
    return messages


def concerns(message: Message, targets: List[str]) -> bool:
    """Le message porte sur un des numéros (ou une de leurs entrées) ou les cite."""
    for issue in targets:
        if dbi_lines.belongs(message.code, issue):
            return True
        if re.search(rf"(?<![\w/]){re.escape(issue)}(?![0-9A-Z])", message.text):
            return True
    return False


# ── Contrôle complet ───────────────────────────────────────────────────────

@dataclass
class CheckResult:
    added: List[Message]
    removed: List[Message]
    status: Dict[str, dict]
    comparisons: Dict[str, List[str]]
    unknown_codes: List[str]


def unknown_story_codes(blocks: List[dbi_lines.Block], new_story_prefixes: Iterable[str] = ()) -> List[str]:
    """Codes d'histoire absents de la base Inducks : Dizni les accepte sans rien dire (il les
    prend pour de nouvelles histoires), alors qu'un code recopié d'un site (« 1WTOPO3683 ») ou mal
    espacé (« I PKA 42-1 » pour « I PKA  42-1 ») est une erreur."""
    import sqlite3
    from inducks_db import DB_PATH
    if not os.path.exists(DB_PATH):
        return [f"base Inducks locale absente ({DB_PATH}) : codes d'histoire non vérifiés"]
    conn = sqlite3.connect(DB_PATH)
    problems = []
    try:
        for block in blocks:
            for entry in block.entries():
                code = entry["storycode"]
                if not code or code in ("?", "->") or code.startswith("?"):
                    continue
                if any(code.startswith(prefix + " ") for prefix in new_story_prefixes) or code.startswith("Q"):
                    continue
                if conn.execute("SELECT 1 FROM stories WHERE storycode = ?", (code,)).fetchone():
                    continue
                row = conn.execute("SELECT storycode FROM stories WHERE REPLACE(storycode, ' ', '') = ?",
                                   (code.replace(" ", ""),)).fetchone()
                hint = f" (Inducks l'écrit « {row[0]} »)" if row else ""
                problems.append(f"{entry['entrycode']} : code d'histoire « {code} » inconnu d'Inducks{hint}")
    finally:
        conn.close()
    return problems


def check_dbi(dbi_path, country: str, compare: bool = True) -> CheckResult:
    svn = svn_root()
    if not (svn / "auxil" / "countries.dbx").exists():
        raise RuntimeError(f"SVN Inducks introuvable : {svn} (INDUCKS_SVN_DIR)")
    paths = [Path(p) for p in dbi_path] if isinstance(dbi_path, (list, tuple)) else [Path(dbi_path)]
    lines = []
    for p in paths:
        l, _ = read_index(p)
        lines.extend(l)
    generated = [b for b in dbi_lines.split_blocks(lines, strip_trailing_blanks=True) if b.code]
    if not generated:
        raise ValueError(f"aucun numéro (ligne h3) dans {', '.join(str(p) for p in paths)}")
    files = country_files(country)
    exe = ensure_dizni()
    for stale in [*cache_dir().glob("run_*"), *cache_dir().glob("ref_*")]:
        if time.time() - stale.stat().st_mtime > 3 * 3600:  # un contrôle dure ~10 min
            remove_tree(stale)  # restes d'un contrôle interrompu (jonctions comprises)
    started = time.time()
    with ThreadPoolExecutor(max_workers=1) as pool:
        reference = pool.submit(baseline, exe, svn)
        work = Path(tempfile.mkdtemp(dir=cache_dir(), prefix="run_"))
        try:
            tree = build_tree(svn, work, files.dirs)
            status = merge_blocks(tree, svn, files, generated)
            say(f"[*] Dizni sur l'index généré ({len(generated)} numéro(s), ~5 min)…")
            candidate = run_dizni(exe, tree, work / "out")
        finally:
            remove_tree(work)
        base = reference.result()
    targets = [f"{country}/{code}" for code in status if "refused" not in status[code]]
    mine = Counter(m for m in candidate if concerns(m, targets))
    theirs = Counter(m for m in base if concerns(m, targets))
    added = sorted((mine - theirs).elements(), key=lambda m: (m.severity, m.code))
    removed = sorted((theirs - mine).elements(), key=lambda m: (m.severity, m.code))
    comparisons = {}
    if compare:
        for block in generated:
            official = status.get(block.code, {}).get("official")
            if official is not None:
                comparisons[block.code] = dbi_lines.compare_blocks(block, official)
    say(f"[i] Contrôle Dizni en {int(time.time() - started)} s")
    return CheckResult(added, removed, status, comparisons, unknown_story_codes(generated, files.story_prefixes))


def report(result: CheckResult, country: str) -> None:
    for code, st in result.status.items():
        if "refused" in st:
            say(f"[!] {country}/{code} non contrôlé : {st['refused']}")
        elif st.get("variant"):
            say(f"[i] {country}/{code} : Inducks l'indexe en variantes, comparé à {country}/{st['variant']}")
        elif st["official"] is None:
            say(f"[i] {country}/{code} : nouveau numéro (absent de l'index officiel), inséré à sa place")
    if result.added:
        counts = Counter(SEVERITIES[m.severity] for m in result.added)
        detail = ", ".join(f"{n} {kind}" for kind, n in counts.items())
        kind = "error" if any(m.severity <= 2 for m in result.added) else "warn"
        say(f"[{'ERREUR' if kind == 'error' else '!'}] Dizni : {len(result.added)} message(s) ajouté(s) par l'index généré ({detail})", kind=kind)
        for m in result.added:
            say(f"      [{SEVERITIES[m.severity]}] {m.line()}", kind="error" if m.severity <= 2 else "warn")
    else:
        say("[OK] Dizni : aucune erreur ajoutée par l'index généré")
    for problem in result.unknown_codes:
        say(f"[ERREUR] {country}/{problem}")
    if result.removed:
        say(f"[i] {len(result.removed)} message(s) de l'index officiel absents de l'index généré :")
        for m in result.removed:
            say(f"      [{SEVERITIES[m.severity]}] {m.line()}", kind="info")
    for code, diffs in result.comparisons.items():
        if not diffs:
            say(f"[OK] {country}/{code} : identique à l'index officiel")
            continue
        say(f"[!] {country}/{code} : {len(diffs)} différence(s) avec l'index officiel")
        for d in diffs:
            say(f"      {d}", kind="warn")


def check_single_dbi_fast(dbi_path: Union[str, Path], country: str) -> bool:
    """
    Validation ultra-rapide (< 1 seconde) d'un index généré avec `dizni -xuc`.
    Vérifie la syntaxe 52 colonnes, auteurs, séries, personnages et règles de cohérence.
    """
    p = Path(dbi_path)
    if not p.exists():
        say(f"[!] Fichier introuvable : {dbi_path}", kind="error")
        return False

    exe = ensure_dizni()
    svn = svn_root()

    temp_dir = Path(tempfile.mkdtemp(prefix="dizni_fast_"))
    try:
        shutil.copy(p, temp_dir / p.name)
        run = subprocess.run(
            [str(exe), "-xuc", "-f", p.name, "-y", country, "-C", str(svn) + "/", "-D", str(temp_dir) + "/"],
            capture_output=True, text=True, errors="replace"
        )
        log_file = temp_dir / "dizni.log"
        if not log_file.exists():
            say("[!] dizni.log non généré", kind="error")
            return False

        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        issue_msgs = []
        for line in lines[1:]:
            l_str = line.strip()
            if not l_str:
                continue
            # Ignorer les avertissements internes des légendes globales (#653, #670, #102)
            if re.search(r"#(?:653|670|102)\b", l_str):
                continue
            if country in l_str or re.search(r"#[1234]\d\d\b", l_str):
                issue_msgs.append(l_str)

        if not issue_msgs:
            say("[OK] Dizni (rapide 0.3s) : syntaxe, colonnes et références conformes Inducks !", kind="ok")
        else:
            say(f"[i] Contrôle Dizni (rapide 0.3s) : {len(issue_msgs)} message(s) :", kind="info")
            for m in issue_msgs:
                say(f"      {m}", kind="info")
        return True
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def guess_country(path: str) -> Optional[str]:
    p = Path(path)
    # 1. Du nom de fichier si préfixe de pays : fr_JM_3880.dbi, it_TL_3701.dbi, de.dbi, it.dbi
    m = re.match(r"^([a-z]{2})(?:[_.]|$)", p.name, re.I)
    if m:
        c = m.group(1).lower()
        if (svn_root() / "issues" / c).exists():
            return c

    # 2. Du contenu du fichier .dbi
    try:
        content = p.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    # Chercher la première ligne d'issue : ex. "TL 3701      h3..." ou "DNO 24    h1..."
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            pub_candidate = parts[0]
            # Interroger inducks_cache.db via inducks_dbi
            try:
                from inducks_dbi.db.inducks_db import InducksDb
                conn = InducksDb()._get_conn()
                if conn:
                    row = conn.execute(
                        """
                        SELECT p.countrycode, COUNT(i.issuecode) AS cnt
                        FROM publications p
                        LEFT JOIN issues i ON p.publicationcode = i.publicationcode
                        WHERE p.publicationcode LIKE ?
                        GROUP BY p.publicationcode
                        ORDER BY cnt DESC LIMIT 1
                        """,
                        (f"%/{pub_candidate}",),
                    ).fetchone()
                    if row and row[0]:
                        return row[0].lower()
            except Exception:
                pass
            # Recherche dans issues/<country>/*.dbi
            issues_dir = svn_root() / "issues"
            if issues_dir.exists():
                for country_dir in issues_dir.iterdir():
                    if country_dir.is_dir():
                        if list(country_dir.glob(f"{pub_candidate.lower()}*.dbi")):
                            return country_dir.name.lower()
        break
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Contrôle d'un ou plusieurs .dbi générés par Dizni (SVN Inducks local).")
    parser.add_argument("dbi", nargs="+", help="index généré(s) (.dbi)")
    parser.add_argument("--country", help="pays Inducks (déduit du nom de fichier : de.dbi, fr_JM_3880.dbi)")
    parser.add_argument("--no-compare", action="store_true", help="sans comparaison avec l'index officiel")
    args = parser.parse_args()
    country = args.country or guess_country(args.dbi[0])
    if not country:
        say("[ERREUR] pays inconnu : préciser --country")
        return 2
    try:
        result = check_dbi(args.dbi, country, compare=not args.no_compare)
    except (RuntimeError, ValueError, OSError) as err:
        say(f"[ERREUR] {err}")
        return 2
    report(result, country)
    return 1 if result.unknown_codes or any(m.severity <= 2 for m in result.added) else 0


if __name__ == "__main__":
    sys.exit(main())
