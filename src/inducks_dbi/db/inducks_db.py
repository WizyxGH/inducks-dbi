import os
import re
import sqlite3
from collections import Counter
from pathlib import Path

from ..accents import plain
from ..paths import inducks_cache_dir
from typing import Dict, List, Optional, Tuple


def _default_db_path() -> str:
    return str(inducks_cache_dir() / "inducks_cache.db")


DB_PATH = _default_db_path()


class InducksDb:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._conn = None
        self._official_conn = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if not os.path.exists(self.db_path):
                from .build_cache import build_cache
                print("[*] Base locale Inducks absente (inducks_cache.db) : initialisation automatique en cours...", flush=True)
                build_cache()
            self._conn = sqlite3.connect(self.db_path)
            self._conn.execute("PRAGMA mmap_size = 536870912")
            self._conn.execute("PRAGMA cache_size = -64000")
            self._conn.execute("PRAGMA temp_store = MEMORY")
        return self._conn

    def get_official_conn(self) -> Optional[sqlite3.Connection]:
        """Return a connection to the official inducks.sqlite database (with full ISV tables)."""
        if self._official_conn is None:
            from ..paths import _config
            env_db = _config("INDUCKS_SQLITE_PATH")
            candidates = ([Path(env_db)] if env_db else []) + [
                Path(__file__).resolve().parents[5] / "data" / "inducks-db" / "inducks.sqlite",
                Path("data/inducks-db/inducks.sqlite").resolve(),
            ]
            for c in candidates:
                if c.exists():
                    self._official_conn = sqlite3.connect(str(c))
                    break
        return self._official_conn

    def resolve_serial_part(self, pub_code: str, issue_num: str, story_code: str) -> Optional[int]:
        """Resolve the exact serial part number (1, 2, 3, 4...) from issue history via story_rules."""
        conn = self.get_official_conn()
        if not conn:
            return None
        try:
            from inducks_dbi.story_rules import serial_part_from_history
            return serial_part_from_history(lambda sql, params=(): conn.execute(sql, params).fetchall(), pub_code, issue_num, story_code)
        except Exception:
            return None

    def get_part_lengths(self, story_code: str, total_pages: int) -> Optional[List[int]]:
        """Return the official part page-count split for a story via story_rules."""
        conn = self.get_official_conn()
        if not conn:
            return None
        try:
            from inducks_dbi.story_rules import part_lengths
            return part_lengths(lambda sql, params=(): conn.execute(sql, params).fetchall(), story_code, total_pages)
        except Exception:
            return None

    def find_publication_by_title(self, raw_title: str) -> Optional[str]:
        """Resolves a publication title (any script) to the most recent matching publicationcode."""
        cleaned = re.sub(r"\.(?:cbz|cbr|pdf|zip|rar)$", "", (raw_title or "").strip(), flags=re.I)
        cleaned = re.sub(r"\b\d{1,2}\s+[^\W\d_]{2,12}\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,4}\b", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" -_.,")
        if len(cleaned) < 2:
            return None
        cur = self._get_conn().cursor()
        rows = cur.execute(
            """
            SELECT p.publicationcode, MAX(i.issuedate) AS latest_date
            FROM publications p
            LEFT JOIN issues i ON i.publicationcode = p.publicationcode
            WHERE LOWER(p.title) = LOWER(?)
               OR LOWER(p.title) LIKE LOWER(?) || ' (%'
            GROUP BY p.publicationcode
            ORDER BY latest_date DESC NULLS LAST
            LIMIT 1
            """,
            (cleaned, cleaned),
        ).fetchall()
        return rows[0][0] if rows else None

    def close(self):
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._official_conn is not None:
            self._official_conn.close()
            self._official_conn = None

    def resolve_person(self, name: str) -> Optional[Tuple[str, str]]:
        """
        Resolves a person's name to (personcode, official_fullname).
        Handles full names like 'Alessandro Sisti' or 'A. Sisti', diacritics differences,
        and safely avoids spurious matches on isolated role/brand keywords.
        """
        if not name or not name.strip():
            return None
        clean_name = name.strip()
        # Clean studio mentions and noise
        clean_name = re.sub(r"\s*\([^)]*(?:comics|studio|color|gfb|arancia)[^)]*\)?", "", clean_name, flags=re.I).strip()
        clean_name = re.sub(r"\s*\([^)]*$", "", clean_name).strip()
        clean_name = re.sub(r"^(?:di|de|by|a\s+cura\s+di|testi\s+di|disegni\s+di|colore\s+di)\s+", "", clean_name, flags=re.I).strip()
        clean_name = re.sub(r"\b([A-Za-zÀ-ÿ])\.\s*", r"\1. ", clean_name).strip()
        if not clean_name:
            return None

        # Exclude brand/role noise keywords
        noise_words = {
            "color", "colore", "colori", "colors", "colours", "comics",
            "disegni", "soggetto", "sceneggiatura", "chine", "e chine", "inchiostri", "inchiostro",
            "matite", "supervisione", "lettering", "testi", "script", "story",
            "disney", "walt", "waltdisney", "panini", "topolino", "via", "scan", "scanlations"
        }
        if clean_name.lower() in noise_words:
            return None

        conn = self._get_conn()
        cur = conn.cursor()

        # 1. Direct code match
        cur.execute("SELECT personcode, fullname FROM persons WHERE personcode = ?", (clean_name,))
        res = cur.fetchone()
        if res:
            return res

        # 2. Exact full name match (case-insensitive)
        cur.execute("SELECT personcode, fullname FROM persons WHERE fullname = ? COLLATE NOCASE", (clean_name,))
        res = cur.fetchone()
        if res:
            return res

        # 3. Unaccented full name match
        plain_clean = plain(clean_name).lower()
        parts = [p.replace(".", "").strip() for p in clean_name.split() if p.strip()]

        if len(parts) >= 2:
            first_name = parts[0]
            last_name = parts[-1]

            # Query candidates sharing the last name or initials
            cur.execute("SELECT personcode, fullname FROM persons WHERE fullname LIKE ? COLLATE NOCASE", (f"%{last_name}%",))
            cands = cur.fetchall()

            # Exact unaccented match
            for cand in cands:
                if plain(cand[1] or "").lower() == plain_clean:
                    return cand

            def _person_weight(row: Tuple[str, str]) -> Tuple[int, int]:
                pc = row[0]
                row_cnt = cur.execute(
                    "SELECT COUNT(*) FROM storyversions WHERE artsummary LIKE ? OR writsummary LIKE ?",
                    (f"%{pc}%", f"%{pc}%"),
                ).fetchone()
                return (row_cnt[0] if row_cnt else 0, -len(pc))

            p_first = plain(first_name).lower()
            p_last = plain(last_name).lower()

            # Prefix first name + exact last name match (e.g. OCR missing ending accent: "Niccol Testi" -> "Niccolò Testi")
            if len(first_name) >= 3:
                for cand in cands:
                    c_parts = (cand[1] or "").split()
                    if len(c_parts) >= 2:
                        c_first = plain(c_parts[0]).lower()
                        c_last = plain(c_parts[-1]).lower()
                        if c_last == p_last and (c_first.startswith(p_first) or p_first.startswith(c_first)):
                            return cand

            # Abbreviated match: "A. Sisti" -> '% Sisti', ranked by Inducks credits count
            if len(first_name) == 1 and first_name.lower() not in {"e", "a", "i", "o", "u", "y"}:
                init_rows = [r for r in cands if plain((r[1] or "").split()[-1]).lower() == p_last
                             and plain((r[1] or "")).lower().startswith(p_first)]
                if len(init_rows) == 1:
                    return init_rows[0]
                if init_rows:
                    return max(init_rows, key=_person_weight)

            # Global OCR-fuzzy fallback (e.g. "M.Plrus" -> "Michel Pirus", l/i/1, 0/o, rn/m confusions)
            if len(last_name) >= 4:
                from difflib import SequenceMatcher

                def _ocr_norm(s: str) -> str:
                    return (
                        s.replace("1", "i")
                        .replace("l", "i")
                        .replace("0", "o")
                        .replace("rn", "m")
                        .replace("vv", "w")
                    )

                fuzzy_cands = list(cands)
                if not fuzzy_cands:
                    if len(first_name) == 1:
                        cur.execute(
                            "SELECT personcode, fullname FROM persons WHERE fullname LIKE ? AND fullname LIKE ? COLLATE NOCASE",
                            (f"{first_name}%", f"%{last_name[-3:]}"),
                        )
                        fuzzy_cands = cur.fetchall()
                        if not fuzzy_cands:
                            cur.execute(
                                "SELECT personcode, fullname FROM persons WHERE fullname LIKE ? COLLATE NOCASE",
                                (f"{first_name}% {last_name[:1]}%",),
                            )
                            fuzzy_cands = cur.fetchall()
                    else:
                        cur.execute(
                            "SELECT personcode, fullname FROM persons WHERE fullname LIKE ? COLLATE NOCASE",
                            (f"%{last_name[-3:]}",),
                        )
                        fuzzy_cands = cur.fetchall()

                p_last_ocr = _ocr_norm(p_last)
                p_first_ocr = _ocr_norm(p_first)
                scored_fuzzy = []
                for cand in fuzzy_cands:
                    c_parts = (cand[1] or "").split()
                    if len(c_parts) < 2:
                        continue
                    c_first = plain(c_parts[0]).lower()
                    c_last = plain(c_parts[-1]).lower()
                    if len(first_name) == 1:
                        if not c_first.startswith(p_first):
                            continue
                    elif len(first_name) >= 3:
                        if not (
                            c_first.startswith(p_first)
                            or p_first.startswith(c_first)
                            or SequenceMatcher(None, p_first_ocr, _ocr_norm(c_first)).ratio() >= 0.80
                        ):
                            continue
                    else:
                        continue

                    if abs(len(c_last) - len(p_last)) > 2:
                        continue
                    c_last_ocr = _ocr_norm(c_last)
                    exact_ocr = 1 if c_last_ocr == p_last_ocr else 0
                    sim = 1.0 if exact_ocr else SequenceMatcher(None, p_last_ocr, c_last_ocr).ratio()
                    if sim >= 0.80:
                        scored_fuzzy.append(((exact_ocr, round(sim, 3), _person_weight(cand)), cand))
                if scored_fuzzy:
                    return max(scored_fuzzy, key=lambda x: x[0])[1]

            # Fuzzy OCR match for slight typos (e.g. "l" vs "I", doubled/missing char)
            if len(plain_clean) >= 6:
                import difflib
                best_cand = None
                best_ratio = 0.0
                for cand in cands:
                    cand_plain = plain(cand[1] or "").lower()
                    ratio = difflib.SequenceMatcher(None, plain_clean, cand_plain).ratio()
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_cand = cand
                if best_cand and best_ratio >= 0.88:
                    return best_cand

        # Strip trailing contact/noise words (e.g. "Andrea Cagol Contatti" -> "Andrea Cagol")
        parts = clean_name.split()
        if len(parts) >= 3:
            for sub_len in range(len(parts) - 1, 1, -1):
                sub_res = self.resolve_person(" ".join(parts[:sub_len]))
                if sub_res:
                    return sub_res

        # Spaceless OCR concatenation fallback (e.g. 'PAoLoMotTuRA' -> 'Paolo Mottura')
        if " " not in clean_name and len(clean_name) >= 8:
            sl_rows = cur.execute(
                "SELECT personcode, fullname FROM persons WHERE LOWER(REPLACE(fullname, ' ', '')) = LOWER(?) LIMIT 2",
                (clean_name,),
            ).fetchall()
            if len(sl_rows) == 1:
                return sl_rows[0]

        return None

    def resolve_character(self, name: str) -> Optional[Tuple[str, str]]:
        """
        Resolves a character name (Italian, English, French) to (charactercode, official_name).
        """
        if not name or not name.strip():
            return None
        name = name.strip()
        conn = self._get_conn()
        cur = conn.cursor()

        # Direct code
        cur.execute("SELECT charactercode, charactername FROM characters WHERE charactercode = ? LIMIT 1", (name.upper(),))
        res = cur.fetchone()
        if res:
            return res

        # Exact name
        cur.execute("SELECT charactercode, charactername FROM characters WHERE charactername = ? COLLATE NOCASE LIMIT 1", (name,))
        res = cur.fetchone()
        if res:
            return res

        # Common known Italian mappings
        known_it = {
            "zio paperone": "US",
            "paperone": "US",
            "paperino": "DD",
            "topolino": "MM",
            "pippo": "GO",
            "paperinik": "PK",
            "macchia nera": "PB",
            "battista": "Battista",
            "gambadilegno": "PE",
            "qui, quo, qua": "HDL",
            "bassotti": "BB",
            "filo & brigitta": "BRI",
            "brigitta": "BRI",
            "filo sganga": "Sganga",
            "archimede": "GY",
            "pluto": "PL",
            "paperoga": "FE",
            "rockerduck": "RKD",
            "gastone": "GL",
            "minni": "MI",
            "basettoni": "CAS",
            "manetta": "SCU",
        }
        for k, code in known_it.items():
            if k in name.lower():
                return (code, name)

        return None

    @staticmethod
    def _story_kind_filter(col: str = "storycode", target_pages: int = 0) -> str:
        """SQL predicate excluding covers/articles (and illustrations for multi-page entries) via storyversions.kind."""
        excl_kinds = "('c', 'a', 'i')" if target_pages > 1 else "('c', 'a')"
        return (
            f"{col} NOT LIKE 'Q%' AND {col} NOT LIKE 'X%' AND ("
            f"NOT EXISTS (SELECT 1 FROM storyversions sv WHERE sv.storycode = {col}) "
            f"OR EXISTS (SELECT 1 FROM storyversions sv WHERE sv.storycode = {col} AND sv.kind NOT IN {excl_kinds})"
            f")"
        )

    def find_unique_story_by_title_fragment(self, title: str, target_pages: int = 2) -> Optional[str]:
        """Return storycode only if `title` uniquely matches a non-cover/non-article story in `stories`."""
        if not title or len(title.strip()) < 3:
            return None
        t = title.strip()
        cur = self._get_conn().cursor()
        excl = self._story_kind_filter("storycode", target_pages=target_pages)
        rows = cur.execute(f"SELECT storycode FROM stories WHERE title = ? AND ({excl}) LIMIT 2", (t,)).fetchall()
        if len(rows) == 1:
            return rows[0][0]
        if not rows:
            rows = cur.execute(f"SELECT storycode FROM stories WHERE title LIKE ? AND ({excl}) LIMIT 2", (f"%{t}%",)).fetchall()
            if len(rows) == 1:
                return rows[0][0]
        return None

    def reconcile_story_title(
        self, storycode: str, ocr_title: str, page_lines: List[str], pub_code: str = ""
    ) -> str:
        """Recover or clean a noisy OCR title using Inducks `entry_titles` / `stories` for a known `storycode`."""
        if not storycode:
            return ocr_title
        import difflib
        cur = self._get_conn().cursor()
        try:
            et_rows = [
                r[0] for r in cur.execute("SELECT DISTINCT title FROM entry_titles WHERE storycode = ?", (storycode,)).fetchall()
                if r and r[0]
            ]
        except sqlite3.OperationalError:
            et_rows = []
        try:
            st_row = cur.execute("SELECT title FROM stories WHERE storycode = ?", (storycode,)).fetchone()
        except sqlite3.OperationalError:
            st_row = None
        st_title = st_row[0] if st_row and st_row[0] else ""

        def _sl(s: str) -> str:
            return re.sub(r"[^a-z0-9]", "", plain(s or "").lower())

        splash_sl = _sl(" ".join((page_lines or [])[:15]))
        best_et = ""
        for et in et_rows:
            et_sl = _sl(et)
            if len(et_sl) >= 5 and et_sl in splash_sl and len(et) > len(best_et):
                best_et = et
        if best_et:
            return best_et

        cur_t = (ocr_title or "").strip()
        cur_sl = _sl(cur_t)
        candidates = list(dict.fromkeys(([st_title] if st_title else []) + et_rows))
        if not cur_t or cur_sl in ("disney", "waltdisney") or len(cur_t) < 4:
            return st_title or (et_rows[0] if et_rows else cur_t)

        # If OCR title is garbled/partial/noisy compared to an official title for this storycode, prefer canonical
        for cand in candidates:
            cand_sl = _sl(cand)
            if not cand_sl:
                continue
            if cand_sl == cur_sl or cand_sl in cur_sl or cur_sl in cand_sl:
                return cand
            if difflib.SequenceMatcher(None, cur_sl, cand_sl).ratio() >= 0.55:
                return cand
            # Substring match on last/distinctive word (e.g. 'nvisibuli' vs 'invisibili')
            words = [w for w in re.findall(r"[a-z0-9]{5,}", plain(cand).lower())]
            if any(difflib.SequenceMatcher(None, cur_sl, w).ratio() >= 0.72 for w in words):
                return cand
        return cur_t

    def find_story_by_title(self, title: str, heroes: Optional[set] = None, target_pages: int = 0, pub_code: str = "") -> Optional[Tuple[str, str]]:
        """
        Look up a story from an OCR-extracted title (exact, fuzzy, or prefix match).
        Searches `entry_titles` (localized titles) and `stories` (original titles).
        Returns `(storycode, canonical_title)` or None.
        """
        if not title or len(title.strip()) < 3:
            return None
        t = title.strip()
        conn = self._get_conn()
        cur = conn.cursor()

        non_story_excl = self._story_kind_filter("storycode", target_pages=target_pages)

        # 1. Exact/case-insensitive match in entry_titles (excluding cover/article/illustration codes)
        try:
            rows = cur.execute(f"""
                SELECT storycode, title FROM entry_titles 
                WHERE LOWER(title) = LOWER(?) AND ({non_story_excl})
                LIMIT 10
            """, (t,)).fetchall()
            if not rows and target_pages <= 1:
                rows = cur.execute("SELECT storycode, title FROM entry_titles WHERE LOWER(title) = LOWER(?) LIMIT 5", (t,)).fetchall()
            if len(rows) == 1:
                if target_pages > 2:
                    det = self.get_story_details(rows[0][0], target_pages=target_pages)
                    p_det = det.get("pages", 0)
                    if p_det and abs(p_det - target_pages) > max(3, int(target_pages * 0.35)):
                        pass
                    else:
                        return rows[0]
                else:
                    return rows[0]
            if len(rows) > 1 and target_pages > 0:
                for sc, canon_t in rows:
                    det = self.get_story_details(sc, target_pages=target_pages)
                    if det.get("pages") == target_pages and (not heroes or det.get("hero") in heroes or not det.get("hero")):
                        return sc, canon_t
            if len(rows) > 1 and heroes:
                for sc, canon_t in rows:
                    det = self.get_story_details(sc)
                    if det.get("hero") in heroes:
                        return sc, canon_t
                return rows[0]
            elif len(rows) > 1:
                return rows[0]
        except sqlite3.OperationalError:
            pass

        # 2. Exact match in stories
        rows = cur.execute(f"""
            SELECT storycode, title FROM stories 
            WHERE LOWER(title) = LOWER(?) AND ({non_story_excl})
            LIMIT 10
        """, (t,)).fetchall()
        if not rows and target_pages <= 1:
            rows = cur.execute("SELECT storycode, title FROM stories WHERE LOWER(title) = LOWER(?) LIMIT 5", (t,)).fetchall()
        if len(rows) == 1:
            if target_pages > 2:
                det = self.get_story_details(rows[0][0], target_pages=target_pages)
                p_det = det.get("pages", 0)
                if p_det and abs(p_det - target_pages) > max(3, int(target_pages * 0.35)):
                    pass
                else:
                    return rows[0]
            else:
                return rows[0]
        if len(rows) > 1 and target_pages > 0:
            for sc, canon_t in rows:
                det = self.get_story_details(sc, target_pages=target_pages)
                if det.get("pages") == target_pages and (not heroes or det.get("hero") in heroes or not det.get("hero")):
                    return sc, canon_t

        # 3. Prefix / 1-letter OCR typo (e.g. 'Sinar Pengeci' for 'Sinar Pengecil')
        if len(t) >= 5:
            try:
                p_rows = cur.execute(f"SELECT storycode, title FROM entry_titles WHERE title LIKE ? AND ({non_story_excl}) LIMIT 10", (f"{t}%",)).fetchall()
                if len(p_rows) == 1:
                    return p_rows[0]
                if len(p_rows) > 1 and target_pages > 0:
                    for sc, canon_t in p_rows:
                        det = self.get_story_details(sc, target_pages=target_pages)
                        if det.get("pages") == target_pages and (not heroes or det.get("hero") in heroes or not det.get("hero")):
                            return sc, canon_t
                if len(p_rows) > 1 and heroes:
                    for sc, canon_t in p_rows:
                        det = self.get_story_details(sc)
                        if det.get("hero") in heroes:
                            return sc, canon_t
                    return p_rows[0]

                # Prefix truncated by 1 letter in case the trailing character was misread/missing
                p_rows2 = cur.execute(f"SELECT storycode, title FROM entry_titles WHERE title LIKE ? AND ({non_story_excl}) LIMIT 10", (f"{t[:-1]}%",)).fetchall()
                if len(p_rows2) == 1:
                    return p_rows2[0]
                if len(p_rows2) > 1 and target_pages > 0:
                    for sc, canon_t in p_rows2:
                        det = self.get_story_details(sc, target_pages=target_pages)
                        if det.get("pages") == target_pages and (not heroes or det.get("hero") in heroes or not det.get("hero")):
                            return sc, canon_t
            except sqlite3.OperationalError:
                pass

        # 4. Fuzzy match against publication title dictionary
        if pub_code:
            from ..accents import publication_titles, plain
            import difflib
            pub_titles = publication_titles(pub_code)
            if pub_titles:
                matches = difflib.get_close_matches(plain(t), pub_titles, n=3, cutoff=0.6)
                for m in matches:
                    m_rows = cur.execute("SELECT storycode, title FROM entry_titles WHERE LOWER(title) = LOWER(?) LIMIT 5", (m,)).fetchall()
                    if m_rows:
                        if target_pages > 0:
                            for sc, canon_t in m_rows:
                                det = self.get_story_details(sc, target_pages=target_pages)
                                if det.get("pages") == target_pages and (not heroes or det.get("hero") in heroes or not det.get("hero")):
                                    return sc, canon_t
                        if heroes:
                            for sc, canon_t in m_rows:
                                det = self.get_story_details(sc)
                                if det.get("hero") in heroes:
                                    return sc, canon_t
                        return m_rows[0]

        return None

    def find_story_by_metadata(
        self,
        title: str = "",
        writ_code: str = "",
        art_code: str = "",
        target_pages: int = 0,
        page_text: str = "",
        heroes: Optional[set] = None,
    ) -> Optional[Tuple[str, str]]:
        """
        Multi-criteria fallback story matcher using creator codes, page count,
        origin publication hints (e.g. 'Topolino 536', 'Uncle Scrooge 22'),
        and spaceless/fuzzy title comparison.
        """
        import difflib

        conn = self._get_conn()
        cur = conn.cursor()

        def _spaceless(s: str) -> str:
            return re.sub(r"[^a-z0-9]", "", plain(s or "").lower())

        norm_t = _spaceless(title)
        creator = (art_code or writ_code or "").strip()
        if creator == "->":
            creator = ""

        # Extract origin publication hints from page_text
        origin_prefixes: List[str] = []
        if page_text:
            m_tl = re.search(r"Topolino\s*(?:n[°o.]?|#)?\s*(\d{1,4})", page_text, re.I)
            if m_tl:
                n = m_tl.group(1)
                origin_prefixes.append(f"I TL {n.rjust(4)}-%")
                origin_prefixes.append(f"I TL  {n}-%")
            m_us = re.search(r"Uncle\s+Scrooge\s*(?:n[°o.]?|#)?\s*(\d{1,4})", page_text, re.I)
            if m_us:
                n = m_us.group(1)
                origin_prefixes.append(f"W US {n.rjust(4)}-%")
                if len(n) == 4 and n.endswith(("19", "20")):
                    n2 = n[:2]
                    origin_prefixes.append(f"W US {n2.rjust(4)}-%")
            m_wdc = re.search(r"Walt\s+Disney(?:'s)?\s+Comics.*?(?:n[°o.]?|#)?\s*(\d{1,4})", page_text, re.I)
            if m_wdc:
                n = m_wdc.group(1)
                origin_prefixes.append(f"W WDC {n.rjust(3)}-%")

        candidates: Dict[str, int] = {}

        _COVER_PREFIXES = ("FC ", "IC ", "BC ", "GC ", "RC ")
        for pref in origin_prefixes:
            sql = "SELECT DISTINCT sv.storycode, sv.entirepages, sv.artsummary, sv.writsummary FROM storyversions sv WHERE sv.storycode LIKE ?"
            params: List = [pref]
            if target_pages > 0:
                sql += " AND sv.entirepages BETWEEN ? AND ?"
                params.extend([max(1, target_pages - 3), target_pages + 3])
            for sc, ep, arts, writs in cur.execute(sql, params).fetchall():
                if sc.startswith(_COVER_PREFIXES):
                    continue
                if creator and creator not in (arts or "") and creator not in (writs or ""):
                    continue
                sc_score = 70 + (20 if ep == target_pages else 10)
                candidates[sc] = max(candidates.get(sc, 0), sc_score)

        if creator and target_pages > 0:
            sql = """
                SELECT DISTINCT sv.storycode, sv.entirepages
                FROM storyversions sv
                WHERE (sv.artsummary LIKE ? OR sv.writsummary LIKE ?)
                  AND sv.entirepages BETWEEN ? AND ?
                LIMIT 250
            """
            rows = cur.execute(sql, (f"%{creator}%", f"%{creator}%", max(1, target_pages - 2), target_pages + 2)).fetchall()
            for sc, ep in rows:
                if sc.startswith(_COVER_PREFIXES):
                    continue
                sc_score = 35 + (15 if ep == target_pages else 5)
                candidates[sc] = max(candidates.get(sc, 0), sc_score)

        if not candidates:
            return None

        best_sc = None
        best_title = ""
        best_total = 0

        for sc, base_score in candidates.items():
            total = base_score
            row_s = cur.execute("SELECT title FROM stories WHERE storycode = ?", (sc,)).fetchone()
            canon_t = row_s[0] if row_s and row_s[0] else ""

            t_list = [canon_t] if canon_t else []
            for (et_t,) in cur.execute("SELECT title FROM entry_titles WHERE storycode = ? LIMIT 15", (sc,)).fetchall():
                if et_t and et_t not in t_list:
                    t_list.append(et_t)

            best_t_sim = 0.0
            matched_t = canon_t
            if norm_t and len(norm_t) >= 5:
                for cand_t in t_list:
                    c_norm = _spaceless(cand_t)
                    if not c_norm:
                        continue
                    if c_norm in norm_t or norm_t in c_norm:
                        best_t_sim = 1.0
                        matched_t = cand_t
                        break
                    sim = difflib.SequenceMatcher(None, norm_t[:len(c_norm) + 4], c_norm).ratio()
                    if sim > best_t_sim:
                        best_t_sim = sim
                        matched_t = cand_t

            if best_t_sim >= 0.85:
                total += 80
            elif best_t_sim >= 0.65:
                total += 50

            if heroes:
                det = self.get_story_details(sc, target_pages=target_pages)
                if det.get("hero") in heroes:
                    total += 15

            if total > best_total:
                best_total = total
                best_sc = sc
                best_title = matched_t or canon_t

        if best_sc and best_total >= 80:
            return best_sc, best_title
        return None

    def find_story_by_printed_code(self, printed_code: str, heroes: Optional[set] = None, target_pages: int = 0, page_text: str = "") -> Optional[str]:
        """
        Matches a printed code (e.g. 'IP-3407-1', 'D 2010-115', 'I-TL-3407-1') to canonical storycode.
        """
        if not printed_code or not printed_code.strip():
            return None
        code = printed_code.strip()
        conn = self._get_conn()
        cur = conn.cursor()

        # 1. Exact match in unpackedcode
        cur.execute("SELECT storycode FROM storycodes WHERE unpackedcode = ? COLLATE NOCASE LIMIT 1", (code,))
        res = cur.fetchone()
        if res:
            return res[0]

        # 2. Match normalized altcode (altcodes keep dashes like 'h2023-614', so compare without dashes too)
        norm = re.sub(r"[\s\-_]", "", code).lower()
        cur.execute("SELECT storycode FROM storycodes WHERE altcode = ? OR REPLACE(altcode, '-', '') = ? LIMIT 1",
                    (norm, norm))
        res = cur.fetchone()
        if res:
            return res[0]

        # 2a. Printed codes with trailing version/issue letter (e.g. 'FJM16022D' -> 'F JM 16022')
        if re.match(r"^[a-z]{2,}\d{3,}[a-z]$", norm):
            base_norm = norm[:-1]
            cur.execute("SELECT storycode FROM storycodes WHERE altcode = ? OR REPLACE(altcode, '-', '') = ? LIMIT 1",
                        (base_norm, base_norm))
            res = cur.fetchone()
            if res:
                return res[0]

        # 2a-bis. Truncated trailing digit on hyphenated printed code (e.g. 'IP-3521-0' -> 'ip-3521-01')
        if re.match(r"^[a-z]{1,3}-\d+-\d$", code.lower()):
            cand_rows = cur.execute(
                "SELECT storycode FROM storycodes WHERE altcode LIKE ? LIMIT 5",
                (code.lower() + "_",),
            ).fetchall()
            if len(cand_rows) == 1:
                return cand_rows[0][0]
            if cand_rows and page_text:
                pt_lower = page_text.lower()
                for (sc,) in cand_rows:
                    for (t_cand,) in cur.execute("SELECT title FROM entry_titles WHERE storycode = ?", (sc,)).fetchall():
                        if t_cand and len(t_cand) >= 4 and t_cand.lower() in pt_lower:
                            return sc

        # 2b. OCR confusion or truncation: '0' misread as 'D', or missing last digit for 5-digit Egmont/Dutch codes (e.g. '093414' -> 'd93414', 'D9341' -> 'D 93414', 'H9615' -> 'H 96153')
        if re.match(r"^[0o]\d{5}$", norm):
            d_cand = "d" + norm[1:]
            cur.execute("SELECT storycode FROM storycodes WHERE altcode = ? LIMIT 1", (d_cand,))
            res = cur.fetchone()
            if res:
                return res[0]
        elif re.match(r"^[d0oh]\d{4}$", norm):
            char_prefix = "d" if norm[0] in "0od" else "h"
            prefix = char_prefix + norm[1:]
            cand_rows = cur.execute("SELECT storycode FROM storycodes WHERE altcode LIKE ? LIMIT 10", (prefix + "%",)).fetchall()
            cand_codes = [r[0] for r in cand_rows]
            if len(cand_codes) == 1:
                return cand_codes[0]

            # If page_text is provided, check if story title appears in page text
            if cand_codes and page_text:
                pt_lower = page_text.lower()
                for sc in cand_codes:
                    t_rows = cur.execute("SELECT title FROM entry_titles WHERE storycode = ?", (sc,)).fetchall()
                    for tr in t_rows:
                        if tr[0] and len(tr[0]) >= 4 and tr[0].lower() in pt_lower:
                            return sc

            if cand_codes and target_pages > 0:
                matching_len = []
                for sc in cand_codes:
                    det = self.get_story_details(sc, target_pages=target_pages)
                    if det.get("pages") == target_pages and (not heroes or det.get("hero") in heroes or not det.get("hero")):
                        matching_len.append(sc)
                if len(matching_len) == 1:
                    return matching_len[0]
                elif len(matching_len) > 1:
                    # Deduplicate versions (e.g. 'H 96153' vs 'H 96153B')
                    base_matching = list(dict.fromkeys(sc.rstrip("ABCDEFGH") for sc in matching_len))
                    if len(base_matching) == 1:
                        return base_matching[0]
                    if page_text:
                        pt_lower = page_text.lower()
                        for sc in base_matching:
                            t_rows = cur.execute("SELECT title FROM entry_titles WHERE storycode = ?", (sc,)).fetchall()
                            for tr in t_rows:
                                if tr[0] and len(tr[0]) >= 4 and tr[0].lower() in pt_lower:
                                    return sc
                    # Sort candidates by frequency of appearance across issues
                    best_sc = max(base_matching, key=lambda sc: cur.execute("SELECT COUNT(*) FROM inducks_entry WHERE storyversioncode LIKE ?", (sc + "%",)).fetchone()[0])
                    return best_sc

            # For Dutch 'h' codes, check if a '0' was omitted after 2-digit year (e.g. 'h9519' -> 'h95019')
            if char_prefix == "h":
                alt_norm = f"h{norm[1:3]}0{norm[3:]}"
                cand_alt = cur.execute("SELECT storycode FROM storycodes WHERE altcode = ? LIMIT 1", (alt_norm,)).fetchone()
                if cand_alt:
                    det = self.get_story_details(cand_alt[0], target_pages=target_pages)
                    if not target_pages or det.get("pages") == target_pages:
                        return cand_alt[0]
            if cand_codes and heroes:
                for sc in cand_codes:
                    det = self.get_story_details(sc)
                    if det.get("hero") in heroes:
                        return sc
            elif cand_codes:
                return cand_codes[0]

        # 2c. Multi-part / episode suffix in printed code: 'D 93500 1' -> 'D 93500'
        m_part = re.match(r"^([A-Za-z]{1,2}\s*\d{4,5})\s+\d+$", code)
        if m_part:
            res_sc = self.find_story_by_printed_code(m_part.group(1), heroes)
            if res_sc:
                return res_sc

        # 2d. American prefix variations: 'W-BB24' -> 'wbb24', 'W/USGOA' -> 'W US 60', 'W-MMIIO' -> 'wmm110'
        norm_us = re.sub(r"[\s\-_/]", "", code).lower()

        # Western Publishing series abbreviations: W-A6 (Aristokittens), W-BH7 (Robin Hood)
        m_a = re.match(r"^wa(\d+)$", norm_us)
        if m_a:
            num = m_a.group(1).rjust(2)
            cur.execute("SELECT storycode FROM stories WHERE storycode LIKE ? LIMIT 1", (f"W ARIS {num}-01%",))
            res = cur.fetchone()
            if res:
                return res[0]
        m_rh = re.match(r"^w(?:8h|bh|rh)(\d+)$", norm_us)
        if m_rh:
            num = m_rh.group(1).rjust(3)
            cur.execute("SELECT storycode FROM stories WHERE storycode LIKE ? LIMIT 1", (f"W ARH {num}-01%",))
            res = cur.fetchone()
            if res:
                return res[0]

        # Common OCR substitutions in codes: 'go' -> '60', 'o' -> '0', 'iio' -> '110', '8h' -> 'bh'
        norm_fix = re.sub(r"go(\d*)a?$", r"60\1", norm_us)
        norm_fix = re.sub(r"mm[il1]{2}[o0]", "mm110", norm_fix)
        norm_fix = re.sub(r"w8h", "wbh", norm_fix)
        norm_fix = re.sub(r"ww0c|wwoc", "wwdc", norm_fix)
        norm_fix = re.sub(r"(?<=\d)[oO]|[oO](?=\d)", "0", norm_fix)
        cur.execute("""
            SELECT storycode FROM storycodes 
            WHERE REPLACE(REPLACE(altcode, '-', ''), '/', '') = ? 
               OR REPLACE(REPLACE(altcode, '-', ''), '/', '') = ? 
               OR altcode LIKE ? OR altcode LIKE ?
            ORDER BY (CASE WHEN storycode LIKE '%-00%' OR storycode LIKE 'X%' THEN 1 ELSE 0 END), storycode ASC
            LIMIT 1
        """, (norm_us, norm_fix, f"{norm_us}%", f"{norm_fix}%"))
        res = cur.fetchone()
        if res:
            return res[0]

        # 3. Italian code normalization: 'IP-3407-1' -> 'itl3407-1'
        if norm.startswith("ip") and norm[2:].isdigit():
            alt_it = "itl" + norm[2:]
            cur.execute("SELECT storycode FROM storycodes WHERE altcode = ? LIMIT 1", (alt_it,))
            res = cur.fetchone()
            if res:
                return res[0]

        # 4. Egmont / Danish code normalization: 'D2010115' -> 'd2010-115'
        if norm.startswith("d") and "-" not in norm:
            # Maybe 'd' followed by year: 'd2010115'
            m = re.match(r"^d(\d{4})(\d+)$", norm)
            if m:
                hyphen_code = f"d{m.group(1)}-{m.group(2)}"
                cur.execute("SELECT storycode FROM storycodes WHERE altcode = ? LIMIT 1", (hyphen_code,))
                res = cur.fetchone()
                if res:
                    return res[0]

        # 5. Direct match in storyversions
        cur.execute("SELECT storycode FROM storyversions WHERE storycode = ? LIMIT 1", (code,))
        res = cur.fetchone()
        if res:
            return res[0]

        # 6. Yearly code with misread prefix letter (e.g. 'W 2025-073'): match by number if unique,
        # otherwise disambiguate by letter (D/H/HD) or hero; return None rather than guessing.
        m = re.match(r"^([A-Za-z]{1,2})\s*((?:19|20)\d{2}-\d{2,3})$", code)
        if m:
            cur.execute("SELECT DISTINCT storycode FROM storycodes WHERE unpackedcode LIKE ?",
                        (f"%{m.group(2)}",))
            found = [r[0] for r in cur.fetchall()]
            exact = [sc for sc in found if sc.upper() == f"{m.group(1).upper()} {m.group(2)}"]
            if len(found) == 1 or exact:
                return (exact or found)[0]
            # Otherwise disambiguate using the hero named at the top of the page (e.g. DAISY -> H 2025-073).
            by_hero = [sc for sc in found if heroes and self.get_story_details(sc)["hero"] in heroes]
            if len(by_hero) == 1:
                return by_hero[0]

        return None

    def get_story_details(self, storycode: str, target_pages: int = 0, title: str = "") -> Dict[str, any]:
        """
        Fetches metadata for a storycode: layout, pages, creators, hero, xapp.
        If target_pages > 0, prioritizes the version matching that page count.
        """
        conn = self._get_conn()
        cur = conn.cursor()

        # If storycode is an issue-header code (-00) and we are looking for an N-page story:
        if storycode.endswith("-00"):
            prefix = storycode[:-2] + "%"
            cur.execute("""
                SELECT sv.storycode, s.title
                FROM storyversions sv
                LEFT JOIN stories s ON sv.storycode = s.storycode
                WHERE sv.storycode LIKE ? AND sv.storycode != ?
                ORDER BY (CASE WHEN sv.entirepages = ? THEN 0 ELSE 1 END), sv.storycode ASC
            """, (prefix, storycode, target_pages))
            candidates = cur.fetchall()
            if len(candidates) == 1:
                return self.get_story_details(candidates[0][0], target_pages=target_pages)
            elif len(candidates) > 1:
                if title:
                    import difflib
                    best_sc = max(candidates, key=lambda c: difflib.SequenceMatcher(None, (c[1] or '').lower(), title.lower()).ratio())[0]
                    return self.get_story_details(best_sc, target_pages=target_pages)
                return self.get_story_details(candidates[0][0], target_pages=target_pages)

        details = {
            "storycode": storycode,
            "pages": 0,
            "rowsperpage": 3,
            "kind": "n",
            "plot": "",
            "writ": "",
            "art": "",
            "ink": "",
            "hero": "",
            "xapp": "",
            "brokpg": "",
            "title": "",
        }

        # Query storyversion, prioritizing target_pages if supplied
        # If target_pages is given, prefer exact page match with empty brokpg and rowsperpage in (3, 4)
        if target_pages > 0:
            cur.execute("""
                SELECT entirepages, rowsperpage, kind, plotsummary, writsummary, artsummary, inksummary, appsummary, brokpg
                FROM storyversions WHERE storycode = ?
                ORDER BY (CASE WHEN entirepages = ? THEN 0 ELSE 1 END),
                         (CASE WHEN brokpg = '' THEN 0 ELSE 1 END),
                         (CASE WHEN rowsperpage = 4 THEN 0 WHEN rowsperpage = 3 THEN 1 ELSE 2 END),
                         entirepages ASC LIMIT 1
            """, (storycode, target_pages))
        else:
            cur.execute("""
                SELECT entirepages, rowsperpage, kind, plotsummary, writsummary, artsummary, inksummary, appsummary, brokpg
                FROM storyversions WHERE storycode = ? LIMIT 1
            """, (storycode,))
        row = cur.fetchone()
        if row:
            details["pages"] = row[0]
            details["rowsperpage"] = row[1] or 3
            details["kind"] = row[2] or "n"
            details["plot"] = row[3].strip(",") if row[3] else ""
            details["writ"] = row[4].strip(",") if row[4] else ""
            details["art"] = row[5].strip(",") if row[5] else ""
            details["ink"] = row[6].strip(",") if row[6] else ""
            details["xapp"] = row[7].strip(",") if row[7] else ""
            details["brokpg"] = row[8] or ""
        trow = cur.execute("SELECT title FROM stories WHERE storycode = ?", (storycode,)).fetchone()
        details["title"] = (trow[0] or "") if trow else ""

        # Original story length (canonical entirepages, e.g. 24 for a 24-page serial)
        orig_row = cur.execute("SELECT entirepages FROM storyversions WHERE storycode = storyversioncode AND storycode = ?", (storycode,)).fetchone()
        if orig_row and orig_row[0]:
            details["original_pages"] = orig_row[0]
        else:
            orig_row = cur.execute("SELECT MAX(entirepages) FROM storyversions WHERE storycode = ?", (storycode,)).fetchone()
            details["original_pages"] = orig_row[0] if orig_row and orig_row[0] else details["pages"]

        # Query hero
        cur.execute("SELECT charactercode FROM storyheroes WHERE storycode = ? LIMIT 1", (storycode,))
        hrow = cur.fetchone()
        if hrow:
            details["hero"] = hrow[0]

        return details

    def find_latest_story_template(self, title_prefix: str, target_pages: int = 1) -> Optional[Dict[str, any]]:
        """Return details of the latest known episode of a recurring series (for default credits/layout)."""
        try:
            cur = self._get_conn().cursor()
            row = cur.execute(
                """
                SELECT s.storycode
                FROM stories s
                JOIN storyversions sv ON sv.storycode = s.storycode
                WHERE LOWER(s.title) LIKE LOWER(?)
                  AND (? <= 0 OR sv.entirepages = ?)
                ORDER BY s.storycode DESC
                LIMIT 1
                """,
                (f"{title_prefix}%", target_pages, target_pages),
            ).fetchone()
            if row:
                return self.get_story_details(row[0], target_pages=target_pages)
        except Exception:
            pass
        return None

    def resolve_publication(self, pub_code: str) -> Optional[Tuple[str, str, str]]:
        """
        Returns (publicationcode, countrycode, title) e.g. ('it/TL', 'it', 'Topolino').
        """
        conn = self._get_conn()
        cur = conn.cursor()

        # Check by code
        cur.execute("SELECT publicationcode, countrycode, title FROM publications WHERE publicationcode = ?", (pub_code,))
        res = cur.fetchone()
        if res:
            return res

        # Check by title
        cur.execute("SELECT publicationcode, countrycode, title FROM publications WHERE title = ? COLLATE NOCASE", (pub_code,))
        res = cur.fetchone()
        if res:
            return res

        # Suffix match e.g. "TL" -> "it/TL"
        cur.execute("SELECT publicationcode, countrycode, title FROM publications WHERE publicationcode LIKE ? LIMIT 1", (f"%/{pub_code}",))
        res = cur.fetchone()
        if res:
            return res

        return None

    def find_issue_by_title(self, pub_code: str, title: str) -> Optional[Dict[str, any]]:
        """
        Looks up an issue number by its specific album/issue title.
        e.g. publication='de/LTB', title='Das Buch der Wünsche' -> '221'
        """
        if not title or len(title.strip()) < 3:
            return None
        conn = self._get_conn()
        cur = conn.cursor()
        clean = re.sub(r"[^A-Za-z0-9 ]+", " ", title).strip()
        words = clean.split()
        if not words:
            return None

        # Try exact search
        cur.execute("""
            SELECT issuenumber, title, issuedate, price, pages 
            FROM issues 
            WHERE publicationcode = ? AND title LIKE ? LIMIT 1
        """, (pub_code, f"%{clean}%"))
        row = cur.fetchone()
        if row:
            return {"issuenumber": row[0], "title": row[1], "issuedate": row[2], "price": row[3], "pages": row[4]}

        # Try fuzzy keywords
        if len(words) >= 2:
            lead = " ".join(words[:3])
            cur.execute("""
                SELECT issuenumber, title, issuedate, price, pages 
                FROM issues 
                WHERE publicationcode = ? AND title LIKE ? LIMIT 1
            """, (pub_code, f"%{lead}%"))
            row = cur.fetchone()
            if row:
                return {"issuenumber": row[0], "title": row[1], "issuedate": row[2], "price": row[3], "pages": row[4]}

        return None

    def publications_continued_by(self, number: int, date: Optional[str] = None, gap: int = 10) -> List[str]:
        """Publications this issue continues: a recent issue (within 1 year before the dump's latest)
        between `number - gap` and `number` (and within 4 months before `date` if given).
        Used when neither filename nor folder names the publication."""
        conn = self._get_conn()
        newest = conn.execute("SELECT MAX(issuedate) FROM issues WHERE issuedate < '9999'").fetchone()[0] or ""
        if not newest:
            return []
        since = f"{int(newest[:4]) - 1}{newest[4:]}"
        rows = conn.execute("""
            SELECT publicationcode, MAX(issuedate) FROM issues
            WHERE issuenumber GLOB '[0-9]*' AND CAST(issuenumber AS INTEGER) BETWEEN ? AND ?
              AND issuedate >= ? AND issuedate < '9999'
            GROUP BY publicationcode
        """, (number - gap, number, since)).fetchall()
        if date:
            from datetime import date as _date
            def days(a: str, b: str) -> int:
                return (_date.fromisoformat(b[:10]) - _date.fromisoformat(a[:10])).days
            rows = [(p, d) for p, d in rows if len(d) >= 10 and 0 <= days(d, date) <= 120]
        return sorted(p for p, _ in rows)

    def resolve_hero(self, text: str, lang: str) -> str:
        """Hero code for the character named at the top of a story in the issue's language.
        Matches exact or subset of substantive words, breaking ties by hero frequency; empty if none."""
        STOPWORDS = {
            "walt", "disney", "waltdisney", "panini", "comics", "presente", "presents",
            "una", "un", "uno", "il", "lo", "la", "i", "gli", "le", "di", "da", "del", "della",
            "dei", "degli", "delle", "in", "con", "su", "per", "tra", "fra", "e", "ed",
            "the", "a", "an", "of", "and", "in", "on", "at", "to", "for", "with",
            "le", "la", "les", "un", "une", "des", "du", "de", "d", "et", "en", "dans",
            "der", "die", "das", "ein", "eine", "einer", "und", "in", "von"
        }
        all_tokens = re.findall(r"[a-z]+", plain(text))
        words = set(all_tokens)
        substantive = words - STOPWORDS
        if not substantive:
            return ""
        cache = getattr(self, "_hero_names", {})
        if lang not in cache:
            cur = self._get_conn().cursor()
            counts = dict(cur.execute("SELECT charactercode, COUNT(*) FROM storyheroes GROUP BY charactercode"))
            rows = cur.execute("SELECT charactercode, charactername FROM characters WHERE lang = ?", (lang,)).fetchall()
            hero_candidates = []
            for code, name in rows:
                if code in ("Walt Disney", "Disney", "Panini", "--") or counts.get(code, 0) < 1 or len(name.strip()) < 2:
                    continue
                nw = set(re.findall(r"[a-z]+", plain(name)))
                snw = nw - STOPWORDS
                if snw:
                    hero_candidates.append((code, nw, snw, counts.get(code, 0)))
            cache[lang] = hero_candidates
            self._hero_names = cache

        matches = []
        for code, nw, snw, cnt in cache[lang]:
            if words == nw:
                matches.append((cnt + 100000, code))
            elif substantive == snw:
                matches.append((cnt + 50000, code))
            elif substantive <= snw and all(len(w) >= 4 for w in substantive):
                matches.append((cnt, code))

        return max(matches)[1] if matches else ""

    def issue_code(self, pub_code: str, issue_num: str) -> str:
        """Inducks issue code without country prefix, preserving spacing ('PM  350', 'JM 3880-81').
        Uses the dump's code if known, otherwise infers spacing from same-length issues."""
        cur = self._get_conn().cursor()
        row = cur.execute("SELECT issuecode FROM issues WHERE publicationcode = ? AND issuenumber = ? LIMIT 1",
                          (pub_code, issue_num)).fetchone()
        short = pub_code.split("/")[-1]
        if row and row[0]:
            return row[0].split("/", 1)[-1]
        rows = cur.execute("SELECT issuecode, issuenumber FROM issues WHERE publicationcode = ?", (pub_code,)).fetchall()
        gaps = Counter(len(code.split("/", 1)[-1]) - len(short) - len(num)
                       for code, num in rows if code and num and len(num) == len(issue_num))
        gap = gaps.most_common(1)[0][0] if gaps else 1
        return f"{short}{' ' * max(1, gap)}{issue_num}"

    def cover_code_prefix(self, pub_code: str) -> str:
        """Cover code prefix for a publication ('FC' for fr/JM, 'IC' for it/TL).
        Uses existing indexed covers if unambiguous, otherwise falls back to country."""
        country, short = pub_code.split("/", 1)
        rows = self._get_conn().execute(
            "SELECT DISTINCT substr(storycode, 1, 2) FROM storycodes WHERE storycode GLOB ?",
            (f"?C {short.upper()} [0-9]*",)).fetchall()
        if len(rows) == 1:
            return rows[0][0]
        return {"fr": "FC", "it": "IC", "nl": "HC"}.get(country.lower(), "IC")

    def get_issue_metadata(self, pub_code: str, issue_num: str) -> Optional[Dict[str, any]]:
        """
        Fetches official metadata for a given publication & issue number from local database.
        """
        conn = self._get_conn()
        cur = conn.cursor()
        cur.execute("""
            SELECT title, issuedate, price, pages 
            FROM issues 
            WHERE publicationcode = ? AND issuenumber = ? LIMIT 1
        """, (pub_code, issue_num))
        row = cur.fetchone()
        if row:
            return {"title": row[0], "issuedate": row[1], "price": row[2], "pages": row[3]}
        return None
