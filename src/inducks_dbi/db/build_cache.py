import os
import sqlite3
import time

from ..paths import inducks_data_dir

def _default_cache_dir() -> str:
    env_dir = os.environ.get("INDUCKS_CACHE_DIR", "").strip()
    if env_dir:
        os.makedirs(env_dir, exist_ok=True)
        return env_dir
    local_dir = os.path.dirname(__file__)
    if os.access(local_dir, os.W_OK):
        return local_dir
    fallback_dir = os.path.join(os.path.expanduser("~"), ".archiving-helper", "inducks")
    os.makedirs(fallback_dir, exist_ok=True)
    return fallback_dir


SOURCE_DIR = inducks_data_dir()
CACHE_DIR = _default_cache_dir()
DB_PATH = os.path.join(CACHE_DIR, "inducks_cache.db")


def download_and_extract_isv(target_dir: str):
    """Télécharge le dump officiel Inducks (isv.tgz, ~75 Mo) et extrait les tables .isv."""
    import urllib.request
    import tarfile

    os.makedirs(target_dir, exist_ok=True)
    tar_path = os.path.join(target_dir, "isv.tgz")
    url = "https://inducks.org/inducks/isv.tgz"
    print(f"[*] Base Inducks manquante : téléchargement automatique du dump officiel ({url})...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Archiving-Helper)"})
    with urllib.request.urlopen(req) as response, open(tar_path, "wb") as out_file:
        chunk_size = 1024 * 1024
        downloaded = 0
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            print(f"\r  • Reçu : {downloaded / (1024 * 1024):.1f} Mo...", end="", flush=True)
    print("\n[*] Extraction des tables Inducks (.isv)...", flush=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.name.endswith(".isv"):
                member.name = os.path.basename(member.name)
                tar.extract(member, target_dir)
    try:
        os.remove(tar_path)
    except OSError:
        pass
    print("[OK] Dump Inducks prêt.", flush=True)


def build_cache(source_dir: str = None):
    global SOURCE_DIR
    if source_dir:
        SOURCE_DIR = source_dir
    if not SOURCE_DIR or not os.path.exists(os.path.join(SOURCE_DIR, "inducks_entry.isv")):
        default_dir = os.path.join(CACHE_DIR, "inducks_data")
        if not os.path.exists(os.path.join(default_dir, "inducks_entry.isv")):
            try:
                download_and_extract_isv(default_dir)
            except Exception as e:
                print(f"[!] Téléchargement Inducks impossible ({e}) : fonctionnement hors-ligne sans base Inducks.", flush=True)
        SOURCE_DIR = default_dir

    if os.path.exists(DB_PATH):
        try:
            os.remove(DB_PATH)
        except OSError:
            pass

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("PRAGMA synchronous = OFF")
    cur.execute("PRAGMA journal_mode = MEMORY")
    cur.execute("PRAGMA cache_size = -128000")
    cur.execute("PRAGMA temp_store = MEMORY")

    print("[1/5] Indexing persons...")
    cur.execute("CREATE TABLE persons (personcode TEXT PRIMARY KEY, fullname TEXT, official TEXT)")
    person_path = os.path.join(SOURCE_DIR, "inducks_person.isv")
    if os.path.exists(person_path):
        with open(person_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline() # header
            batch = []
            for line in f:
                parts = line.rstrip("\r\n").split("^")
                if len(parts) >= 4:
                    pcode, _, fname, official = parts[0], parts[1], parts[2], parts[3]
                    batch.append((pcode, fname, official))
                    if len(batch) >= 10000:
                        cur.executemany("INSERT OR REPLACE INTO persons VALUES (?, ?, ?)", batch)
                        batch = []
            if batch:
                cur.executemany("INSERT OR REPLACE INTO persons VALUES (?, ?, ?)", batch)
    cur.execute("CREATE INDEX idx_persons_name ON persons(fullname COLLATE NOCASE)")

    print("[2/5] Indexing characters & localized names...")
    cur.execute("CREATE TABLE characters (charactercode TEXT, lang TEXT, charactername TEXT, PRIMARY KEY(charactercode, lang, charactername))")
    
    # Official base character names
    char_path = os.path.join(SOURCE_DIR, "inducks_character.isv")
    if os.path.exists(char_path):
        with open(char_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline()
            batch = []
            for line in f:
                parts = line.rstrip("\r\n").split("^")
                if len(parts) >= 2 and parts[0]:
                    batch.append((parts[0], "en", parts[1]))
                    if len(batch) >= 10000:
                        cur.executemany("INSERT OR IGNORE INTO characters VALUES (?, ?, ?)", batch)
                        batch = []
            if batch:
                cur.executemany("INSERT OR IGNORE INTO characters VALUES (?, ?, ?)", batch)

    # Localized names (Italian, French, etc.)
    charname_path = os.path.join(SOURCE_DIR, "inducks_charactername.isv")
    if os.path.exists(charname_path):
        with open(charname_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline()
            batch = []
            for line in f:
                parts = line.rstrip("\r\n").split("^")
                if len(parts) >= 3 and parts[0] and parts[2]:
                    batch.append((parts[0], parts[1], parts[2]))
                    if len(batch) >= 10000:
                        cur.executemany("INSERT OR IGNORE INTO characters VALUES (?, ?, ?)", batch)
                        batch = []
            if batch:
                cur.executemany("INSERT OR IGNORE INTO characters VALUES (?, ?, ?)", batch)
    cur.execute("CREATE INDEX idx_chars_name ON characters(charactername COLLATE NOCASE)")
    cur.execute("CREATE INDEX idx_chars_code ON characters(charactercode)")

    print("[3/5] Indexing publications...")
    cur.execute("CREATE TABLE publications (publicationcode TEXT PRIMARY KEY, countrycode TEXT, languagecode TEXT, title TEXT)")
    pub_path = os.path.join(SOURCE_DIR, "inducks_publication.isv")
    if os.path.exists(pub_path):
        with open(pub_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline()
            batch = []
            for line in f:
                parts = line.rstrip("\r\n").split("^")
                if len(parts) >= 4 and parts[0]:
                    batch.append((parts[0], parts[1], parts[2], parts[3]))
            cur.executemany("INSERT OR REPLACE INTO publications VALUES (?, ?, ?, ?)", batch)
    cur.execute("CREATE INDEX idx_pub_title ON publications(title COLLATE NOCASE)")

    print("[4/6] Indexing stories & titles...")
    cur.execute("CREATE TABLE stories (storycode TEXT PRIMARY KEY, title TEXT)")
    story_path = os.path.join(SOURCE_DIR, "inducks_story.isv")
    if os.path.exists(story_path):
        with open(story_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline()
            batch = []
            for line in f:
                parts = line.rstrip("\r\n").split("^")
                # Toutes les histoires, titre vide compris (gags, illustrations sans titre).
                if len(parts) >= 5 and parts[0]:
                    batch.append((parts[0], parts[4]))
                    if len(batch) >= 20000:
                        cur.executemany("INSERT OR REPLACE INTO stories VALUES (?, ?)", batch)
                        batch = []
            if batch:
                cur.executemany("INSERT OR REPLACE INTO stories VALUES (?, ?)", batch)
    cur.execute("CREATE INDEX idx_stories_title ON stories(title COLLATE NOCASE)")

    print("[5/6] Indexing storycodes (printed codes & alternatives)...")
    cur.execute("CREATE TABLE storycodes (storycode TEXT, altcode TEXT, unpackedcode TEXT)")
    sc_path = os.path.join(SOURCE_DIR, "inducks_storycodes.isv")
    if os.path.exists(sc_path):
        with open(sc_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline()
            batch = []
            for line in f:
                parts = line.rstrip("\r\n").split("^")
                if len(parts) >= 3 and parts[0]:
                    batch.append((parts[0], parts[1], parts[2]))
                    if len(batch) >= 20000:
                        cur.executemany("INSERT INTO storycodes VALUES (?, ?, ?)", batch)
                        batch = []
            if batch:
                cur.executemany("INSERT INTO storycodes VALUES (?, ?, ?)", batch)
    cur.execute("CREATE INDEX idx_sc_alt ON storycodes(altcode)")
    cur.execute("CREATE INDEX idx_sc_unpacked ON storycodes(unpackedcode COLLATE NOCASE)")
    cur.execute("CREATE INDEX idx_sc_story ON storycodes(storycode)")

    print("[5/5] Indexing heroes for stories...")
    cur.execute("CREATE TABLE storyheroes (storycode TEXT PRIMARY KEY, charactercode TEXT)")
    hero_path = os.path.join(SOURCE_DIR, "inducks_herocharacter.isv")
    if os.path.exists(hero_path):
        with open(hero_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline()
            batch = []
            for line in f:
                parts = line.rstrip("\r\n").split("^")
                if len(parts) >= 2 and parts[0]:
                    batch.append((parts[0], parts[1]))
                    if len(batch) >= 20000:
                        cur.executemany("INSERT OR REPLACE INTO storyheroes VALUES (?, ?)", batch)
                        batch = []
            if batch:
                cur.executemany("INSERT OR REPLACE INTO storyheroes VALUES (?, ?)", batch)

    print("[6/6] Indexing story versions (layout, creators, xapp)...")
    cur.execute("""
        CREATE TABLE storyversions (
            storyversioncode TEXT PRIMARY KEY,
            storycode TEXT,
            entirepages INTEGER,
            kind TEXT,
            rowsperpage INTEGER,
            appsummary TEXT,
            plotsummary TEXT,
            writsummary TEXT,
            artsummary TEXT,
            inksummary TEXT,
            brokpg TEXT
        )
    """)
    sv_path = os.path.join(SOURCE_DIR, "inducks_storyversion.isv")
    if os.path.exists(sv_path):
        with open(sv_path, "r", encoding="utf-8", errors="ignore") as f:
            f.readline()
            batch = []
            for line in f:
                parts = line.rstrip("\r\n").split("^")
                if len(parts) >= 16 and parts[0]:
                    svcode = parts[0]
                    scode = parts[1]
                    try:
                        pages = int(parts[2]) if parts[2] else 0
                    except ValueError:
                        pages = 0
                    kind = parts[6]
                    try:
                        rows = int(parts[7]) if parts[7] else 0
                    except ValueError:
                        rows = 0
                    xapp = parts[11]
                    plot = parts[12]
                    writ = parts[13]
                    art = parts[14]
                    ink = parts[15]
                    # Fraction de page (xe18) : 1/4 -> q, 1/2 -> h, 1/3 -> d, sinon « n/d » ; '+' si non précisée.
                    num, den = parts[3], parts[4]
                    brokpg = ({"1/4": "q", "1/2": "h", "1/3": "d"}.get(f"{num}/{den}", f"{num}/{den}")
                              if num and den and num != "0" else ("+" if parts[5] == "Y" else ""))
                    batch.append((svcode, scode, pages, kind, rows, xapp, plot, writ, art, ink, brokpg))
                    if len(batch) >= 25000:
                        cur.executemany("INSERT OR REPLACE INTO storyversions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", batch)
                        batch = []
            if batch:
                cur.executemany("INSERT OR REPLACE INTO storyversions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", batch)
    cur.execute("CREATE INDEX idx_sv_storycode ON storyversions(storycode)")

    print("[7/7] Indexing issues (codes, dates, prices, pages)...")
    cur.execute("""CREATE TABLE issues (issuecode TEXT PRIMARY KEY, publicationcode TEXT, issuenumber TEXT,
                   title TEXT, issuedate TEXT, price TEXT, pages INTEGER)""")
    issue_path = os.path.join(SOURCE_DIR, "inducks_issue.isv")
    if os.path.exists(issue_path):
        with open(issue_path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.readline().rstrip("\r\n").split("^")
            col = {name: i for i, name in enumerate(head)}
            batch = []
            for line in f:
                parts = line.rstrip("\r\n").split("^")
                if len(parts) < len(head) - 1 or not parts[0]:
                    continue
                try:
                    pages = int(parts[col["pages"]] or 0)
                except ValueError:
                    pages = 0
                batch.append((parts[0], parts[col["publicationcode"]], parts[col["issuenumber"]], parts[col["title"]],
                              parts[col["oldestdate"]], parts[col["price"]], pages))
            cur.executemany("INSERT OR REPLACE INTO issues VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
    cur.execute("CREATE INDEX idx_issues_pub ON issues(publicationcode, issuenumber)")

    # Couverture reprise (LTB 610a = D 28817) : tables du paquet inducks-dbi (covers), sous leurs
    # noms Inducks ; inducks_storyversion est une vue sur storyversions, pas une copie.
    print("[8/8] Indexing entries and their scans (reprinted covers)...")
    cur.execute("CREATE VIEW inducks_storyversion AS SELECT storyversioncode, storycode, entirepages, rowsperpage FROM storyversions")
    for table, columns, keep in (
            ("inducks_entry", ("entrycode", "issuecode", "storyversioncode", "position"), None),
            # Scans qu'Inducks sert sans compte (site « webusers »), d'une histoire connue.
            ("inducks_entryurl", ("entrycode", "sitecode", "pagenumber", "url", "storycode"),
             lambda row: row[1] == "webusers" and row[4] != "")):
        cur.execute(f"CREATE TABLE {table} ({', '.join(c + ' TEXT' for c in columns)})")
        path = os.path.join(SOURCE_DIR, f"{table}.isv")
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.readline().rstrip("\r\n").split("^")
            index = [head.index(c) for c in columns]
            rows = (tuple(cells[i] if i < len(cells) else "" for i in index)
                    for cells in (line.rstrip("\r\n").split("^") for line in f) if len(cells) > 1)
            cur.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(columns))})",
                            (row for row in rows if keep is None or keep(row)))
    cur.execute("CREATE INDEX idx_entry_sv ON inducks_entry(storyversioncode)")
    cur.execute("CREATE INDEX idx_entry_issue ON inducks_entry(issuecode)")
    cur.execute("CREATE INDEX idx_entryurl_story ON inducks_entryurl(storycode)")

    # Subseries localized names (for series_detector.py)
    cur.execute("CREATE TABLE subseries (subseriescode TEXT, lang TEXT, name TEXT)")
    subname_path = os.path.join(SOURCE_DIR, "inducks_subseriesname.isv")
    if os.path.exists(subname_path):
        with open(subname_path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.readline().rstrip("\r\n").split("^")
            i_code, i_lang, i_name = head.index("subseriescode"), head.index("languagecode"), head.index("subseriesname")
            sub_rows = (
                (cells[i_code], cells[i_lang], cells[i_name])
                for cells in (line.rstrip("\r\n").split("^") for line in f)
                if len(cells) > max(i_code, i_lang, i_name) and cells[i_name]
            )
            cur.executemany("INSERT INTO subseries VALUES (?, ?, ?)", sub_rows)
    cur.execute("CREATE INDEX idx_subseries_lang ON subseries(lang)")

    conn.commit()
    conn.close()
    print(f"Inducks SQLite cache successfully built at {DB_PATH}")

if __name__ == "__main__":
    t0 = time.time()
    build_cache()
    print(f"Finished in {time.time() - t0:.2f}s")
