"""Story exporter for unprecedented (inédit) stories.

When an issue introduces new stories that have never been indexed in Inducks:
- Italian publications (I-coded, e.g. 'I TL 3704-1') are exported in FSB format (stories/fsb/TL.fsb)
  per Bolderbast specification (xh7125_FsbReader).
- Other story codes (e.g. 'D ...', 'S ...', 'F ...') are exported in DBS format (stories/*.dbs)
  per Bolderbast specification (xh7121_DBSReader).
"""
import os
import re
from typing import Dict, List, Optional, Set, Tuple
from inducks_dbi.stories import format_fsb_story, format_dbs_story
from ..models import DbiEntry, DbiIssue

# Common character code to Italian name mappings for FSB
IT_CHARACTER_MAP = {
    "US": "Zio Paperone",
    "DD": "Paperino",
    "MM": "Topolino",
    "MI": "Minni",
    "GO": "Pippo",
    "PL": "Pluto",
    "PE": "Gambadilegno",
    "SCU": "Sgrinfia",
    "OH": "Manetta",
    "CAS": "Basettoni",
    "GD": "Nonna Papera",
    "GY": "Archimede",
    "GU": "Ciccio",
    "BRI": "Brigitta",
    "GL": "Gastone",
    "RKD": "Rockerduck",
    "OR": "Orazio",
    "CL": "Clarabella",
    "DA": "Paperina",
    "HDL": "Qui, Quo, Qua",
    "PB": "Pico de Paperis",
    "BIQ": "Indiana Pipps",
    "Plottigat": "Plottigatt",
    "Billy Goat": "Billy la capra",
}

# Hero names mapping to canonical Italian hero field in FSB
IT_HERO_MAP = {
    "Ciccio": "Ciccio",
    "GU": "Ciccio",
    "Gambadilegno": "Gambadilegno",
    "PE": "Gambadilegno",
    "Topolino": "Topolino",
    "MM": "Topolino",
    "Paperino": "Paperino",
    "DD": "Paperino",
    "Paperoga": "Paperoga",
    "Archimede": "Archimede",
    "GY": "Archimede",
}


def resolve_it_character_name(char: str, conn=None) -> str:
    """Resolve character code or English name to canonical Italian name for FSB."""
    char_clean = char.strip()
    if not char_clean:
        return ""

    if char_clean in IT_CHARACTER_MAP:
        return IT_CHARACTER_MAP[char_clean]

    if conn:
        try:
            # Query official Italian character name from database
            row = conn.execute(
                "SELECT charactername FROM characters WHERE charactercode = ? AND lang = 'it' LIMIT 1",
                (char_clean,)
            ).fetchone()
            if row and row[0]:
                return row[0]
        except Exception:
            pass

    return char_clean


def is_inedit_story(entry: DbiEntry, pub_code: str, issue_num: str, db) -> bool:
    """Determine if an entry corresponds to a newly introduced, unprecedented story (inédit).

    An entry is considered an inédit if:
    - It is a story (starts with 'I ' for Italian publications, not an illustration 'IC ').
    - It is not an editorial or activity item (not starting with 'Q', 'PMF?', etc.).
    - Its story code belongs to this issue's first publication batch (e.g. 'I TL 3704-1', 'I TL 3704-00'),
      or does not exist yet in Inducks stories database.
    """
    code = (entry.story_code or "").strip()
    if not code or code == "?" or code.startswith("Q") or code.startswith("PMF") or code.startswith("IC "):
        return False

    short_pub = pub_code.split("/")[-1].upper()
    issue_clean = str(int(issue_num) if issue_num.isdigit() else issue_num)

    # First publication check for standard naming patterns (e.g. 'I TL 3704-1')
    is_this_issue_story = (
        code.startswith(f"I {short_pub} {issue_clean}-")
        or code.startswith(f"I {short_pub} {issue_clean} ")
    )

    if is_this_issue_story:
        return True

    # If the story belongs to an earlier multi-part saga (e.g. 'I TL 3701-1P'), it is not inédit in 3704
    if re.search(r"\b\d+P\b", code):
        return False

    # Check whether the story already exists in the Inducks cache database
    try:
        conn = db.get_official_conn() or db._get_conn()
        row = conn.execute("SELECT 1 FROM stories WHERE storycode = ?", (code,)).fetchone()
        if not row:
            # Code does not exist in Inducks: it is brand new!
            return True
    except Exception:
        pass

    return False


def get_target_fsb_filename(story_code: str, pub_code: str) -> Optional[str]:
    """Return the canonical .fsb filename in Inducks 'stories/fsb/' if applicable."""
    code = (story_code or "").strip()
    if not (code.startswith("I ") or code.startswith("IC ")):
        return None

    short_pub = pub_code.split("/")[-1].upper()
    known_fsb_files = {
        "TL": "TL.fsb",
        "PM": "PM2.fsb",
        "PM2": "PM2.fsb",
        "AT": "AT.fsb",
        "PK": "PK.fsb",
        "PKNA": "PKNA.fsb",
        "MINNI": "MINNI.fsb",
        "CWD": "CWD.fsb",
        "GM": "GM.fsb",
        "WITCH": "Witch.fsb",
        "XMICKEY": "XMickey.fsb",
        "MMMM": "MMMM.fsb",
        "DMR": "DMR.fsb",
    }
    return known_fsb_files.get(short_pub, f"{short_pub}.fsb")


def export_inedits_for_issue(
    issue: DbiIssue,
    pub_code: str,
    issue_num: str,
    db,
    output_dir: str,
    issue_date: str = "",
) -> Dict[str, str]:
    """Export all inédit stories of an issue into appropriate .fsb or .dbs files.

    Returns a dictionary mapping generated file paths to target Inducks repository locations.
    """
    fsb_blocks: List[str] = []
    dbs_lines: List[str] = []

    target_fsb_name = None
    conn = None
    try:
        conn = db.get_official_conn() or db._get_conn()
    except Exception:
        pass

    # Format publication date for FSB: DD-MM-YYYY
    cdate = ""
    if issue_date:
        m_date = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", issue_date.strip())
        if m_date:
            cdate = f"{m_date.group(3)}-{m_date.group(2)}-{m_date.group(1)}"
        else:
            cdate = issue_date.strip()

    for entry in issue.entries:
        if not is_inedit_story(entry, pub_code, issue_num, db):
            continue

        target_file = get_target_fsb_filename(entry.story_code, pub_code)
        if target_file:
            target_fsb_name = target_file

            # Resolve characters to Italian names
            raw_chars = entry.tags.get("xapp", "")
            char_list = []
            if raw_chars:
                for c in raw_chars.split(","):
                    c_clean = c.strip()
                    if c_clean:
                        # Append '(1st)' if present
                        first_tag = "(1st)" if "(1st)" in c_clean else ""
                        c_base = c_clean.replace("(1st)", "").strip()
                        it_name = resolve_it_character_name(c_base, conn)
                        if first_tag:
                            it_name = f"{it_name} {first_tag}"
                        char_list.append(it_name)

            # Sort character list alphabetically (per Inducks convention)
            char_list = sorted(set(char_list))

            # Resolve hero for FSB line 4
            raw_hero = entry.hero.strip()
            fsb_hero = IT_HERO_MAP.get(raw_hero, "")

            # If hero is in char_list, remove from char_list to avoid redundancy in FSB line 4
            if fsb_hero and fsb_hero in char_list:
                char_list.remove(fsb_hero)

            # Creators
            plot = entry.tags.get("plot", entry.plot if len(entry.plot) > 4 else "")
            writ = entry.tags.get("writ", entry.writ if len(entry.writ) > 4 else "")
            art = entry.tags.get("art", entry.art if len(entry.art) > 4 else "")
            ink = entry.tags.get("ink", entry.ink if len(entry.ink) > 4 else "")

            # If 4-char short code in entry and tag missing, resolve creator name via db
            if not writ and entry.writ and entry.writ != "->":
                res = db.resolve_person(entry.writ)
                if res and len(res) > 1 and res[1]:
                    writ = res[1]
                elif res:
                    writ = res[0]
            if not art and entry.art and entry.art != "->":
                res = db.resolve_person(entry.art)
                if res and len(res) > 1 and res[1]:
                    art = res[1]
                elif res:
                    art = res[0]
            if not plot and entry.plot and entry.plot != "->":
                res = db.resolve_person(entry.plot)
                if res and len(res) > 1 and res[1]:
                    plot = res[1]
                elif res:
                    plot = res[0]
            if not ink and entry.ink and entry.ink != "->":
                res = db.resolve_person(entry.ink)
                if res and len(res) > 1 and res[1]:
                    ink = res[1]
                elif res:
                    ink = res[0]

            # In FSB, if plot is identical to writ, omit plot so line 3 renders as /{writ}/{art}/
            if plot.strip().lower() == writ.strip().lower():
                plot = ""
            # In FSB, if ink is identical to art, omit ink
            if ink.strip().lower() == art.strip().lower():
                ink = ""

            # Format as FSB block
            block = format_fsb_story(
                story_code=entry.story_code,
                title=entry.title,
                pages=entry.pages,
                creation_date=cdate,
                part=entry.tags.get("part", ""),
                plot=plot,
                writ=writ,
                art=art,
                ink=ink,
                hero=fsb_hero,
                characters=char_list,
                description=entry.tags.get("desc", ""),
                series=entry.tags.get("ser", ""),
                color=entry.tags.get("col", entry.tags.get("colore", "")),
                color_supervision=entry.tags.get("supervisione colore", ""),
                printed_code=entry.tags.get("printedcode", entry.tags.get("codice", "")),
                super_code=entry.tags.get("superref", entry.tags.get("supercodice", "")),
                rows_per_page=entry.tags.get("strisce", entry.layout if entry.layout != "3" else ""),
            )
            fsb_blocks.append(block)
        else:
            # Format as DBS line
            line = format_dbs_story(
                story_code=entry.story_code,
                title=entry.title,
                pages=entry.pages,
                plot=entry.plot,
                writ=entry.writ,
                art=entry.art,
                ink=entry.ink,
                hero=entry.hero,
                characters=entry.tags.get("xapp", ""),
                brokpg=entry.broken_pages,
                pagel=entry.layout,
                series=entry.tags.get("ser", ""),
                description=entry.tags.get("desc", ""),
            )
            dbs_lines.append(line)

    results: Dict[str, str] = {}
    clean_pub = pub_code.replace("/", "_")
    base_name = f"{clean_pub}_{issue_num}"

    if fsb_blocks:
        fsb_path = os.path.join(output_dir, f"{base_name}.fsb")
        fsb_content = "\n\n".join(fsb_blocks) + "\n"
        with open(fsb_path, "w", encoding="utf-8") as f:
            f.write(fsb_content)
        target_info = f"stories/fsb/{target_fsb_name}" if target_fsb_name else "stories/fsb/"
        results[fsb_path] = target_info

    if dbs_lines:
        dbs_path = os.path.join(output_dir, f"{base_name}.dbs")
        dbs_content = "\n".join(dbs_lines) + "\n"
        with open(dbs_path, "w", encoding="utf-8") as f:
            f.write(dbs_content)
        results[dbs_path] = "stories/*.dbs"

    return results
