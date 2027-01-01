"""Lecteur et index en mémoire des tables officielles Inducks (.isv).

Source unique partagée par inducks-dbi, Archiving-Helper et DisneyComicsWatcher.
"""
from __future__ import annotations

import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .paths import inducks_data_dir

_LOCK = threading.RLock()
_ENV_DIR_CACHE: Optional[Tuple[str, str, Optional[Path]]] = None
_CACHE_DIR_KEY: Optional[str] = None
_ISSUE_INDEX: Optional[Dict[str, Any]] = None
_PUB_INDEX: Optional[Dict[str, Any]] = None
_COUNTRY_NAMES: Optional[Dict[str, str]] = None
_PUBLISHERS_BY_PUB: Optional[Dict[str, Set[str]]] = None
_ENTRIES_CACHE: Dict[str, List[Dict[str, Any]]] = {}
_STORY_PAGES_CACHE: Dict[str, int] = {}
_INDEXED_PAGES_CACHE: Dict[str, Optional[int]] = {}

_DEFAULT_COUNTRY_NAMES = {
    "ar": "Argentina", "at": "Austria", "au": "Australia", "be": "Belgium",
    "bg": "Bulgaria", "br": "Brazil", "ca": "Canada", "ch": "Switzerland",
    "cl": "Chile", "cn": "China", "co": "Colombia", "cz": "Czech Republic",
    "de": "Germany", "dk": "Denmark", "ee": "Estonia", "eg": "Egypt",
    "es": "Spain", "fi": "Finland", "fr": "France", "gr": "Greece",
    "hr": "Croatia", "hu": "Hungary", "id": "Indonesia", "il": "Israel",
    "in": "India", "is": "Iceland", "it": "Italy", "jp": "Japan",
    "lt": "Lithuania", "lv": "Latvia", "mx": "Mexico", "nl": "Netherlands",
    "no": "Norway", "pl": "Poland", "pt": "Portugal", "ro": "Romania",
    "rs": "Serbia", "ru": "Russia", "se": "Sweden", "si": "Slovenia",
    "sk": "Slovakia", "tr": "Turkey", "uk": "United Kingdom", "us": "USA",
    "yu": "Yugoslavia",
}


def normalize_text(text: str) -> str:
    """Normalisation commune (sans accents, minuscules, ponctuation -> espaces)."""
    s = unicodedata.normalize("NFD", str(text or ""))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower()
    s = re.sub(r"['’`´]", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_code_key(code: str) -> str:
    return re.sub(r"\s+", " ", str(code or "").strip()).lower()


def normalize_stem_key(stem: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(stem or "").lower()).strip("_")


def canonical_stem_for_issue(issue_code: str, publication_code: str, issue_number: str) -> str:
    country = publication_code.split("/", 1)[0] if "/" in publication_code else ""
    pub = publication_code.split("/", 1)[1] if "/" in publication_code else publication_code
    clean_num = re.sub(r"\s+", "_", str(issue_number or "").strip())
    if country and pub and clean_num:
        return f"{country}_{pub}_{clean_num}"
    return re.sub(r"[/\s]+", "_", str(issue_code or "").strip())


def find_inducks_data_dir() -> Optional[Path]:
    """Localise le dossier contenant les tables .isv (inducks_issue.isv)."""
    global _ENV_DIR_CACHE
    env_data = os.environ.get("INDUCKS_DATA_DIR", "").strip()
    env_cache = os.environ.get("INDUCKS_CACHE_DIR", "").strip()
    if _ENV_DIR_CACHE is not None and _ENV_DIR_CACHE[0] == env_data and _ENV_DIR_CACHE[1] == env_cache:
        cached = _ENV_DIR_CACHE[2]
        if cached is None or cached.exists():
            return cached

    candidates: List[Path] = []
    for raw in (env_data, inducks_data_dir()):
        if raw:
            p = Path(raw)
            if p.is_absolute():
                candidates.append(p)
            else:
                candidates.append((Path.cwd() / p).resolve())
                for anc in Path(__file__).resolve().parents:
                    cand = (anc / p).resolve()
                    if cand not in candidates:
                        candidates.append(cand)
    if env_cache:
        candidates.append(Path(env_cache) / "inducks_data")

    here = Path(__file__).resolve()
    for anc in list(here.parents) + [Path.cwd()]:
        candidates.append(anc / "InducksButBetter" / "inducks_extracted")
        candidates.append(anc / "tools" / "dbi-generator" / "inducks_data")

    found: Optional[Path] = None
    for d in candidates:
        if d.exists() and (d / "inducks_issue.isv").exists():
            found = d
            break
    _ENV_DIR_CACHE = (env_data, env_cache, found)
    return found


def _isv_path(filename: str) -> Optional[Path]:
    d = find_inducks_data_dir()
    if not d:
        return None
    p = d / filename
    return p if p.exists() else None


def _reset_caches_if_dir_changed(data_dir: Optional[Path]) -> None:
    global _CACHE_DIR_KEY, _ISSUE_INDEX, _PUB_INDEX, _COUNTRY_NAMES, _PUBLISHERS_BY_PUB
    key = str(data_dir) if data_dir else None
    if key != _CACHE_DIR_KEY:
        _CACHE_DIR_KEY = key
        _ISSUE_INDEX = None
        _PUB_INDEX = None
        _COUNTRY_NAMES = None
        _PUBLISHERS_BY_PUB = None
        _ENTRIES_CACHE.clear()
        _STORY_PAGES_CACHE.clear()
        _INDEXED_PAGES_CACHE.clear()


def _iter_isv_rows(file_path: Path):
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline()
        if not header_line:
            return
        header = [h.strip() for h in header_line.rstrip("\r\n").split("^")]
        col_idx = {name: i for i, name in enumerate(header) if name}
        yield col_idx, None
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            yield col_idx, line.split("^")


def load_country_names() -> Dict[str, str]:
    global _COUNTRY_NAMES
    with _LOCK:
        data_dir = find_inducks_data_dir()
        _reset_caches_if_dir_changed(data_dir)
        if _COUNTRY_NAMES is not None:
            return _COUNTRY_NAMES
        names = dict(_DEFAULT_COUNTRY_NAMES)
        p = _isv_path("inducks_country.isv")
        if p:
            it = _iter_isv_rows(p)
            try:
                cols, _ = next(it)
                i_code = cols.get("countrycode")
                i_name = cols.get("countryname")
                if i_code is not None and i_name is not None:
                    for _, fields in it:
                        c = fields[i_code].strip().lower() if i_code < len(fields) else ""
                        n = fields[i_name].strip() if i_name < len(fields) else ""
                        if c and n:
                            names[c] = n
            except StopIteration:
                pass
        # Inducks nomme "uk" -> "UK" dans inducks_country.isv, mais l'arborescence TelDrive/disque utilise "United Kingdom".
        if names.get("uk", "").upper() == "UK":
            names["uk"] = "United Kingdom"
        _COUNTRY_NAMES = names
        return _COUNTRY_NAMES


def load_publication_index() -> Dict[str, Any]:
    """Charge l'index des publications (par code, titre exact normalisé, sous-chaînes)."""
    global _PUB_INDEX
    with _LOCK:
        data_dir = find_inducks_data_dir()
        _reset_caches_if_dir_changed(data_dir)
        if _PUB_INDEX is not None:
            return _PUB_INDEX

        by_code: Dict[str, Dict[str, str]] = {}
        exact: Dict[str, List[str]] = {}
        p = _isv_path("inducks_publication.isv")
        if p:
            it = _iter_isv_rows(p)
            try:
                cols, _ = next(it)
                i_code = cols.get("publicationcode")
                i_country = cols.get("countrycode")
                i_title = cols.get("title")
                if i_code is not None and i_title is not None:
                    for _, fields in it:
                        code = fields[i_code].strip() if i_code < len(fields) else ""
                        title = fields[i_title].strip() if i_title < len(fields) else ""
                        if not code or not title:
                            continue
                        country = (fields[i_country].strip().lower() if (i_country is not None and i_country < len(fields)) else "") or (code.split("/", 1)[0].lower() if "/" in code else "")
                        pub_short = code.split("/", 1)[1] if "/" in code else code
                        by_code[code] = {"code": code, "country": country, "pubCode": pub_short, "title": title}
                        norm = normalize_text(title)
                        if norm:
                            exact.setdefault(norm, []).append(code)
                        no_paren = normalize_text(re.sub(r"\s*\([^)]*\)", "", title))
                        if no_paren and no_paren != norm:
                            exact.setdefault(no_paren, []).append(code)
                        no_disney = re.sub(r"^(?:walt\s+disneys?|disneys?)\s+", "", no_paren or norm).strip()
                        if no_disney and no_disney not in (norm, no_paren):
                            exact.setdefault(no_disney, []).append(code)
            except StopIteration:
                pass
        _PUB_INDEX = {"by_code": by_code, "exact": exact}
        return _PUB_INDEX


def publication_title(pub_code: str) -> str:
    idx = load_publication_index()
    entry = idx["by_code"].get(pub_code)
    return entry["title"] if entry else ""


def search_publications(query: str, limit: int = 20) -> List[Dict[str, str]]:
    idx = load_publication_index()
    q_norm = normalize_text(query)
    if not q_norm:
        return []
    q_low = query.strip().lower()
    exact_hits: List[Dict[str, str]] = []
    prefix_hits: List[Dict[str, str]] = []
    sub_hits: List[Dict[str, str]] = []
    for code, entry in idx["by_code"].items():
        t_norm = normalize_text(entry["title"])
        if code.lower() == q_low or t_norm == q_norm:
            exact_hits.append({"code": code, "title": entry["title"], "countryCode": entry["country"]})
        elif code.lower().startswith(q_low) or t_norm.startswith(q_norm):
            prefix_hits.append({"code": code, "title": entry["title"], "countryCode": entry["country"]})
        elif q_norm in t_norm:
            sub_hits.append({"code": code, "title": entry["title"], "countryCode": entry["country"]})
    return (exact_hits + prefix_hits + sub_hits)[:limit]


def _load_publishers_index() -> Dict[str, Set[str]]:
    global _PUBLISHERS_BY_PUB
    with _LOCK:
        data_dir = find_inducks_data_dir()
        _reset_caches_if_dir_changed(data_dir)
        if _PUBLISHERS_BY_PUB is not None:
            return _PUBLISHERS_BY_PUB

        pub_names: Dict[str, str] = {}
        p_pub = _isv_path("inducks_publisher.isv")
        if p_pub:
            it = _iter_isv_rows(p_pub)
            try:
                cols, _ = next(it)
                i_id = cols.get("publisherid")
                i_name = cols.get("publishername")
                if i_id is not None and i_name is not None:
                    for _, fields in it:
                        pid = fields[i_id].strip() if i_id < len(fields) else ""
                        pname = fields[i_name].strip() if i_name < len(fields) else ""
                        if pid and pname:
                            pub_names[pid] = normalize_text(pname)
            except StopIteration:
                pass

        by_pub: Dict[str, Set[str]] = {}
        p_job = _isv_path("inducks_publishingjob.isv")
        if p_job:
            it = _iter_isv_rows(p_job)
            try:
                cols, _ = next(it)
                i_pid = cols.get("publisherid")
                i_pub = cols.get("publicationcode")
                if i_pid is not None and i_pub is not None:
                    for _, fields in it:
                        pid = fields[i_pid].strip() if i_pid < len(fields) else ""
                        pub = fields[i_pub].strip() if i_pub < len(fields) else ""
                        if pid in pub_names and pub:
                            by_pub.setdefault(pub, set()).add(pub_names[pid])
            except StopIteration:
                pass
        _PUBLISHERS_BY_PUB = by_pub
        return _PUBLISHERS_BY_PUB


def publishers_of(pub_code: str) -> Set[str]:
    return set(_load_publishers_index().get(pub_code, set()))


def load_issue_index() -> Optional[Dict[str, Any]]:
    """Charge l'index des numéros depuis inducks_issue.isv."""
    global _ISSUE_INDEX
    with _LOCK:
        data_dir = find_inducks_data_dir()
        _reset_caches_if_dir_changed(data_dir)
        if _ISSUE_INDEX is not None:
            return _ISSUE_INDEX
        p = _isv_path("inducks_issue.isv")
        if not p:
            return None

        by_code: Dict[str, Dict[str, Any]] = {}
        by_norm_code: Dict[str, Dict[str, Any]] = {}
        by_pub_num: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        by_pub: Dict[str, List[Dict[str, Any]]] = {}
        by_title: Dict[str, List[Dict[str, Any]]] = {}
        by_stem: Dict[str, Dict[str, Any]] = {}

        it = _iter_isv_rows(p)
        try:
            cols, _ = next(it)
            i_code = cols.get("issuecode")
            i_pub = cols.get("publicationcode")
            i_num = cols.get("issuenumber")
            i_title = cols.get("title")
            i_date = cols.get("oldestdate")
            i_pages = cols.get("pages")
            i_fully = cols.get("fullyindexed")
            if i_code is None or i_pub is None or i_num is None:
                return None
            for _, fields in it:
                issue_code = fields[i_code].strip() if i_code < len(fields) else ""
                pub_code = fields[i_pub].strip() if i_pub < len(fields) else ""
                issue_num = fields[i_num].strip() if i_num < len(fields) else ""
                if not issue_code or not pub_code:
                    continue
                title = fields[i_title].strip() if (i_title is not None and i_title < len(fields)) else ""
                date = fields[i_date].strip() if (i_date is not None and i_date < len(fields)) else ""
                if date.startswith("9999"):
                    date = ""
                pages_raw = fields[i_pages].strip() if (i_pages is not None and i_pages < len(fields)) else ""
                try:
                    page_count = int(pages_raw) if pages_raw.isdigit() else 0
                except Exception:
                    page_count = 0
                fully_raw = fields[i_fully].strip().upper() if (i_fully is not None and i_fully < len(fields)) else ""
                fully_indexed = fully_raw == "Y"

                item = {
                    "issueCode": issue_code,
                    "publicationCode": pub_code,
                    "issueNumber": issue_num,
                    "title": title,
                    "date": date,
                    "pageCount": page_count,
                    "fullyIndexed": fully_indexed,
                }
                by_code[issue_code] = item
                by_norm_code[normalize_code_key(issue_code)] = item
                by_pub_num.setdefault((pub_code, issue_num.lower()), []).append(item)
                by_pub.setdefault(pub_code, []).append(item)
                if title:
                    t_norm = normalize_text(title)
                    if t_norm:
                        by_title.setdefault(t_norm, []).append(item)
                stem = normalize_stem_key(canonical_stem_for_issue(issue_code, pub_code, issue_num))
                if stem:
                    by_stem[stem] = item
        except StopIteration:
            return None

        _ISSUE_INDEX = {
            "by_code": by_code,
            "by_norm_code": by_norm_code,
            "by_pub_num": by_pub_num,
            "by_pub": by_pub,
            "by_title": by_title,
            "by_stem": by_stem,
        }
        return _ISSUE_INDEX


def issue_by_code(code: str) -> Optional[Dict[str, Any]]:
    idx = load_issue_index()
    if not idx:
        return None
    clean = str(code or "").strip()
    return idx["by_code"].get(clean) or idx["by_norm_code"].get(normalize_code_key(clean))


def single_issue_of(pub_code: str) -> Optional[Dict[str, Any]]:
    idx = load_issue_index()
    if not idx:
        return None
    items = idx["by_pub"].get(str(pub_code or "").strip(), [])
    return items[0] if len(items) == 1 else None


def issues_for(pub_code: str, number: str) -> List[Dict[str, Any]]:
    idx = load_issue_index()
    if not idx:
        return []
    num_low = str(number or "").strip().lower()
    hits = list(idx["by_pub_num"].get((pub_code, num_low), []))
    if not hits and num_low.isdigit():
        stripped = str(int(num_low))
        if stripped != num_low:
            hits = list(idx["by_pub_num"].get((pub_code, stripped), []))
    return hits


def issues_by_title(title: str) -> List[Dict[str, Any]]:
    idx = load_issue_index()
    if not idx:
        return []
    t_norm = normalize_text(title)
    if not t_norm:
        return []
    return list(idx["by_title"].get(t_norm, []))


def issues_on_date(pub_code: str, date_prefix: str) -> List[Dict[str, Any]]:
    """Retourne les numéros d'une publication dont oldestdate correspond à YYYY-MM-DD ou YYYY-MM."""
    idx = load_issue_index()
    if not idx or not pub_code or not date_prefix:
        return []
    items = idx["by_pub"].get(pub_code, [])
    exact = [iss for iss in items if iss.get("date") == date_prefix]
    if exact:
        return exact
    if len(date_prefix) >= 7:
        ym = date_prefix[:7]
        return [iss for iss in items if (iss.get("date") or "").startswith(ym)]
    return []


def resolve_scan_stem(stem: str) -> Optional[Dict[str, Any]]:
    idx = load_issue_index()
    if not idx:
        return None
    return idx["by_stem"].get(normalize_stem_key(stem))


def entries_for_issues(issue_codes: Iterable[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Retourne {issueCode: [{entryCode, storyVersionCode, storyCode, title, position, pages}, ...]}."""
    targets: Set[str] = {str(c).strip() for c in issue_codes if str(c).strip()}
    missing = {c for c in targets if c not in _ENTRIES_CACHE}
    if missing:
        p = _isv_path("inducks_entry.isv")
        if p:
            for c in missing:
                _ENTRIES_CACHE[c] = []
            it = _iter_isv_rows(p)
            try:
                cols, _ = next(it)
                i_ec = cols.get("entrycode")
                i_ic = cols.get("issuecode")
                i_sv = cols.get("storyversioncode")
                i_title = cols.get("title")
                i_pos = cols.get("position")
                if i_ic is not None:
                    for _, fields in it:
                        ic = fields[i_ic].strip() if i_ic < len(fields) else ""
                        if ic not in missing:
                            continue
                        sv = fields[i_sv].strip() if (i_sv is not None and i_sv < len(fields)) else ""
                        sc = sv.split("^")[0] if sv else ""
                        _ENTRIES_CACHE[ic].append({
                            "entryCode": fields[i_ec].strip() if (i_ec is not None and i_ec < len(fields)) else "",
                            "storyVersionCode": sv,
                            "storyCode": sc,
                            "title": fields[i_title].strip() if (i_title is not None and i_title < len(fields)) else "",
                            "position": fields[i_pos].strip() if (i_pos is not None and i_pos < len(fields)) else "",
                        })
            except StopIteration:
                pass
    return {c: list(_ENTRIES_CACHE.get(c, [])) for c in targets}


def story_pages_for_codes(story_codes: Iterable[str]) -> Dict[str, int]:
    """Retourne {storyCode: entirepages} depuis inducks_storyversion.isv."""
    targets: Set[str] = {str(c).strip() for c in story_codes if str(c).strip()}
    missing = {c for c in targets if c not in _STORY_PAGES_CACHE}
    if missing:
        p = _isv_path("inducks_storyversion.isv")
        if p:
            for c in missing:
                _STORY_PAGES_CACHE[c] = 0
            it = _iter_isv_rows(p)
            try:
                cols, _ = next(it)
                i_sc = cols.get("storycode")
                i_sv = cols.get("storyversioncode")
                i_pg = cols.get("entirepages")
                if i_pg is not None and (i_sc is not None or i_sv is not None):
                    for _, fields in it:
                        sc = fields[i_sc].strip() if (i_sc is not None and i_sc < len(fields)) else ""
                        sv = fields[i_sv].strip() if (i_sv is not None and i_sv < len(fields)) else ""
                        key = sc if sc in missing else (sv if sv in missing else "")
                        if not key:
                            continue
                        pg_raw = fields[i_pg].strip() if i_pg < len(fields) else ""
                        if pg_raw.isdigit():
                            _STORY_PAGES_CACHE[key] = max(_STORY_PAGES_CACHE.get(key, 0), int(pg_raw))
            except StopIteration:
                pass
    return {c: _STORY_PAGES_CACHE.get(c, 0) for c in targets}


def indexed_pages_of(issue_code: str) -> Optional[int]:
    """Somme des pages entières des entrées de premier niveau d'un numéro (null si inconnue)."""
    issue_code = str(issue_code or "").strip()
    if not issue_code:
        return None
    if issue_code in _INDEXED_PAGES_CACHE:
        return _INDEXED_PAGES_CACHE[issue_code]

    entry_file = _isv_path("inducks_entry.isv")
    version_file = _isv_path("inducks_storyversion.isv")
    total: Optional[int] = None
    if entry_file and version_file:
        versions: Dict[str, int] = {}
        it = _iter_isv_rows(entry_file)
        try:
            cols, _ = next(it)
            i_ic = cols.get("issuecode")
            i_inc = cols.get("includedinentrycode")
            i_sv = cols.get("storyversioncode")
            if i_ic is not None and i_sv is not None:
                for _, fields in it:
                    ic = fields[i_ic].strip() if i_ic < len(fields) else ""
                    if ic != issue_code:
                        continue
                    inc = fields[i_inc].strip() if (i_inc is not None and i_inc < len(fields)) else ""
                    if inc:
                        continue
                    sv = fields[i_sv].strip() if i_sv < len(fields) else ""
                    versions[sv] = versions.get(sv, 0) + 1
        except StopIteration:
            pass

        if versions:
            sum_pages = 0
            unknown = False
            seen: Set[str] = set()
            it_v = _iter_isv_rows(version_file)
            try:
                cols, _ = next(it_v)
                i_sv = cols.get("storyversioncode")
                i_pg = cols.get("entirepages")
                if i_sv is not None and i_pg is not None:
                    for _, fields in it_v:
                        sv = fields[i_sv].strip() if i_sv < len(fields) else ""
                        if sv not in versions:
                            continue
                        seen.add(sv)
                        pg_raw = fields[i_pg].strip() if i_pg < len(fields) else ""
                        m = re.match(r"^\s*(-?\d+)", pg_raw)
                        pages = int(m.group(1)) if m else -1
                        if pages < 0:
                            unknown = True
                        else:
                            sum_pages += pages * versions[sv]
            except StopIteration:
                pass
            total = None if (unknown or len(seen) != len(versions)) else sum_pages

    _INDEXED_PAGES_CACHE[issue_code] = total
    return total
