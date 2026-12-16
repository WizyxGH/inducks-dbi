"""Restore OCR-stripped accents and proper casing on titles using same-language Inducks titles.

OCR drops accents and logos are all-caps. The lexicon is built from `inducks_entry.isv`:
- each word's most frequent accented spelling (or the spelling most often following the
  previous word when ambiguous);
- proper nouns: words capitalized mid-title in the majority of occurrences.
A word is only corrected to a form differing solely by accents (with more accents); unknown
words are left untouched. The lexicon is cached locally and rebuilt when the dump changes.
"""
import difflib
import gzip
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, Optional

try:
    from unidecode import unidecode as _unidecode
except ImportError:
    _unidecode = None

try:
    from rapidfuzz import fuzz as _rapidfuzz
except ImportError:
    _rapidfuzz = None

from .paths import inducks_cache_dir, inducks_data_dir

CACHE_DIR = str(inducks_cache_dir() / ".ocr_cache" / "lexicons")
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_VERSION = 2
_COUNTRY_LANG_CACHE: Optional[Dict[str, str]] = None

_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)
_NON_ALNUM = re.compile(r"[^a-z0-9]")
_LEXICONS: Dict[str, dict] = {}


def plain(word: str) -> str:
    if _unidecode is not None:
        return _unidecode(word or "").lower()
    w = (word or "").replace("đ", "d").replace("Đ", "d")
    return "".join(c for c in unicodedata.normalize("NFD", w) if not unicodedata.combining(c)).lower()


def fuzzy_ratio(a: str, b: str) -> float:
    """Similarity ratio in [0..1] between two strings (uses rapidfuzz C++ if available)."""
    if _rapidfuzz is not None:
        return _rapidfuzz.ratio(a, b) / 100.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def packed(text: str) -> str:
    """Text stripped to lowercase ASCII letters and digits for OCR comparisons."""
    return _NON_ALNUM.sub("", plain(text))


def _accents(word: str) -> int:
    return sum(1 for c in unicodedata.normalize("NFD", word) if unicodedata.combining(c))


def _build(lang: str, source: str) -> dict:
    forms: Dict[str, Counter] = defaultdict(Counter)
    after: Dict[str, Counter] = defaultdict(Counter)
    capital: Counter = Counter()
    lower: Counter = Counter()
    with open(source, encoding="utf-8", errors="ignore") as f:
        header = f.readline().rstrip("\n").split("^")
        i_lang, i_title = header.index("languagecode"), header.index("title")
        for line in f:
            cols = line.split("^")
            if len(cols) <= i_title or cols[i_lang] != lang or not cols[i_title]:
                continue
            words = _WORD.findall(cols[i_title])
            prev = ""
            for n, word in enumerate(words):
                low = word.lower()
                key = plain(low)
                forms[key][low] += 1
                if prev:
                    after[f"{prev} {key}"][low] += 1
                if n and not word.isupper():
                    (capital if word[:1].isupper() else lower)[key] += 1
                prev = key
    words = {p: c.most_common(1)[0][0] for p, c in forms.items() if _accents(c.most_common(1)[0][0])}
    ambiguous = {p for p, c in forms.items() if len(c) > 1}
    pairs = {k: c.most_common(1)[0][0] for k, c in after.items()
             if k.split(" ")[1] in ambiguous and sum(c.values()) >= 2}
    proper = sorted(p for p, n in capital.items() if n >= 3 and n > lower[p])
    return {"words": words, "pairs": pairs, "proper": proper}


def _country_language_map() -> Dict[str, str]:
    """Derive country -> majority language from inducks_cache.db (publications.languagecode)."""
    global _COUNTRY_LANG_CACHE
    if _COUNTRY_LANG_CACHE is not None:
        return _COUNTRY_LANG_CACHE
    mapping: Dict[str, str] = {}
    try:
        from .db.inducks_db import InducksDb
        conn = InducksDb()._get_conn()
        if conn:
            for c, lang, _ in conn.execute(
                "SELECT countrycode, languagecode, COUNT(*) AS n FROM publications "
                "WHERE languagecode IS NOT NULL AND languagecode != '' "
                "GROUP BY countrycode, languagecode ORDER BY n DESC"
            ):
                mapping.setdefault(c.lower(), lang.lower())
    except Exception:
        pass
    _COUNTRY_LANG_CACHE = mapping
    return mapping


def language(country: str) -> str:
    """Inducks title language for a country (fr -> fr, us -> en, dk -> da)."""
    c = country.lower()
    return _country_language_map().get(c, c)


def _read_cache_gz(cache_gz: str, legacy_json: str, stamp: float, version: int = 0) -> Optional[dict]:
    """Read a .json.gz cache (or migrate a legacy .json) if stamp and version match."""
    for path, is_gz in ((cache_gz, True), (legacy_json, False)):
        if not os.path.exists(path):
            continue
        opener = gzip.open if is_gz else open
        mode = "rt" if is_gz else "r"
        with opener(path, mode, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("stamp") == stamp and (not version or data.get("version") == version):
            if not is_gz:
                _write_cache_gz(cache_gz, legacy_json, data)
            return data
    return None


def _write_cache_gz(cache_gz: str, legacy_json: str, payload: dict) -> None:
    with gzip.open(cache_gz, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    if os.path.exists(legacy_json):
        os.remove(legacy_json)


def lexicon(country: str) -> dict:
    lang = language(country)
    if lang in _LEXICONS:
        return _LEXICONS[lang]
    source = os.path.join(inducks_data_dir(), "inducks_entry.isv")
    cache = os.path.join(CACHE_DIR, f"accents_{lang}.json.gz")
    legacy_cache = os.path.join(CACHE_DIR, f"accents_{lang}.json")
    lex: dict = {}
    try:
        stamp = os.path.getmtime(source)
        cached = _read_cache_gz(cache, legacy_cache, stamp, version=CACHE_VERSION)
        if cached:
            lex = cached["lexicon"]
        else:
            lex = _build(lang, source)
            _write_cache_gz(cache, legacy_cache, {"stamp": stamp, "version": CACHE_VERSION, "lexicon": lex})
    except OSError:
        lex = {}
    lex.setdefault("words", {})
    lex.setdefault("pairs", {})
    lex["proper_set"] = set(lex.get("proper", []))
    _LEXICONS[lang] = lex
    return lex


def publication_titles(pub_code: str) -> list:
    """Cached titles already indexed in a publication; recurring sections keep their title across issues."""
    source = os.path.join(inducks_data_dir(), "inducks_entry.isv")
    stem = f"titles_{pub_code.replace('/', '_')}"
    cache = os.path.join(CACHE_DIR, f"{stem}.json.gz")
    legacy_cache = os.path.join(CACHE_DIR, f"{stem}.json")
    try:
        stamp = os.path.getmtime(source)
        cached = _read_cache_gz(cache, legacy_cache, stamp)
        if cached:
            return cached["titles"]
        prefix = pub_code + " "
        extra_prefix = {"id/DBN": "id/DB ", "uk/WDMM": "uk/MM "}.get(pub_code, "")
        counts: Counter = Counter()
        with open(source, encoding="utf-8", errors="ignore") as f:
            header = f.readline().rstrip("\n").split("^")
            i_issue, i_title = header.index("issuecode"), header.index("title")
            for line in f:
                cols = line.split("^")
                if len(cols) > i_title and cols[i_title]:
                    iss = cols[i_issue] + " "
                    if iss.startswith(prefix) or (extra_prefix and iss.startswith(extra_prefix)):
                        counts[cols[i_title]] += 1
        titles = [t for t, _ in counts.most_common()]
        _write_cache_gz(cache, legacy_cache, {"stamp": stamp, "titles": titles})
        return titles
    except (OSError, ValueError):
        return []


def _same_case(model: str, word: str) -> str:
    if model.isupper() and len(model) > 1:
        return word.upper()
    if model[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def restore_accents(text: str, country: str) -> str:
    """Restore accents on words in a title, using the previous word to disambiguate."""
    if not text:
        return text
    lex = lexicon(country)
    if not lex["words"]:
        return text
    prev = [""]

    def fix(m: re.Match) -> str:
        word = m.group(0)
        key = plain(word)
        pair_key = f"{prev[0]} {key}"
        best_pair = lex["pairs"].get(pair_key)
        best_word = lex["words"].get(key)
        prev[0] = key
        if best_pair:
            return _same_case(word, best_pair)
        if best_word:
            if plain(best_word) == key:
                if _accents(best_word) >= _accents(word) or best_word[:1].isupper():
                    return _same_case(word, best_word)
            elif _accents(best_word) > _accents(word):
                return _same_case(word, best_word)
        return word

    return _WORD.sub(fix, text)


def restore_title(text: str, country: str) -> str:
    """Restore sentence case, proper nouns, and accents on an all-caps OCR title."""
    text = re.sub(r"\s+", " ", (text or "")).strip()
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        proper = lexicon(country)["proper_set"]
        out = []
        for n, word in enumerate(text.lower().split(" ")):
            if n == 0 or plain(re.sub(r"\W", "", word)) in proper:
                word = word[:1].upper() + word[1:]
            out.append(word)
        text = " ".join(out)
    return restore_accents(text, country)
