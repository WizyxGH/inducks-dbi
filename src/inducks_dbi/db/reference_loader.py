import os
import re
from typing import Optional
from ..models import DbiIssue, DbiEntry
from inducks_dbi import lines as dbi_lines
from ..paths import inducks_data_dir, inducks_issues_dir

INDUCK_ISSUES_DIR = inducks_issues_dir()

def find_reference_dbi_file(pub_code: str, issue_num: str) -> Optional[str]:
    """
    Finds the official .dbi file in the local Inducks repository that contains the given issue.
    pub_code: e.g. "it/TL", "fr/PM", "fr/JP", "de/MM"
    issue_num: e.g. "3407", "1"
    """
    parts = pub_code.split("/")
    if len(parts) != 2:
        return None
    country, pub = parts[0].lower(), parts[1].upper()
    country_dir = os.path.join(INDUCK_ISSUES_DIR, country)
    if not os.path.isdir(country_dir):
        return None

    candidate_files = [
        os.path.join(country_dir, f)
        for f in os.listdir(country_dir)
        if f.lower().endswith(".dbi")
    ]
    candidate_files.sort(key=lambda p: 0 if pub.lower() in os.path.basename(p).lower() else 1)

    # Support exact issue numbers as well as double/combined issues (e.g. 3882 matches 3882-83, 3882/3883)
    target_pat = re.compile(rf"^{pub}\s+{re.escape(issue_num)}(?:[-/]\d+)?\s+", re.MULTILINE)
    for path in candidate_files:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(25_000_000)
                if target_pat.search(content):
                    return path
        except Exception:
            continue

    return None


ISV_DIR = inducks_data_dir()

def parse_reference_from_isv(pub_code: str, issue_num: str) -> Optional[DbiIssue]:
    """
    Fallback loader when no local .dbi file exists (e.g. Vietnam, Brazil, rare countries).
    Reads directly from raw Inducks dump tables: inducks_issue.isv and inducks_entry.isv.
    """
    issue_isv = os.path.join(ISV_DIR, "inducks_issue.isv")
    entry_isv = os.path.join(ISV_DIR, "inducks_entry.isv")
    if not os.path.exists(issue_isv) or not os.path.exists(entry_isv):
        return None

    from .inducks_db import InducksDb
    db = InducksDb()

    # Normalize issue code candidates: "vn/DVBH  52", "vn/DVBH 52"
    prefix_candidates = [
        f"{pub_code}  {issue_num}^",
        f"{pub_code} {issue_num}^",
        f"{pub_code}   {issue_num}^"
    ]

    issue_data = None
    with open(issue_isv, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if any(line.startswith(p) for p in prefix_candidates):
                parts = line.strip().split("^")
                title = parts[4] if len(parts) > 4 else ""
                pg_str = parts[6] if len(parts) > 6 else "0"
                pages = int(pg_str) if pg_str.isdigit() else 0
                price = parts[7] if len(parts) > 7 else ""
                issdate = parts[10] if len(parts) > 10 else ""
                issue_data = {
                    "title": title,
                    "pages": pages,
                    "price": price,
                    "issdate": issdate,
                    "indexer": "-"
                }
                break

    if not issue_data:
        db.close()
        return None

    issue = DbiIssue(
        publication_code=pub_code,
        issue_number=issue_num,
        issue_date=issue_data["issdate"],
        indexer="-",
        pages=issue_data["pages"],
        price=issue_data["price"],
        comment=issue_data["title"]
    )

    entries_found = []
    with open(entry_isv, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if any(line.startswith(p[:-1]) for p in prefix_candidates):
                parts = line.strip().split("^")
                if len(parts) < 9:
                    continue
                full_entry_code = parts[0]
                svcode = parts[2]
                entry_title = parts[8]
                printed_c = parts[6]

                # In Bolderbast, a storycode never contains a country slash (except Q articles like Qfr/... and X drawings like Xvn/...)
                # If parts[2] contains a slash, it's an entry-to-entry reprint pointer, not a storycode.
                if "/" in svcode and not svcode.startswith("Q") and not svcode.startswith("X"):
                    svcode = ""

                ec = full_entry_code.split("/")[-1].strip()
                det = db.get_story_details(svcode) if svcode else {"rowsperpage": 0, "pages": 1, "hero": "", "xapp": "", "art": "", "writ": "", "plot": ""}
                layout = str(det["rowsperpage"]) if det["rowsperpage"] in [3, 4] else ("c" if "a" in ec else "3")

                tags = {}
                if printed_c:
                    tags["printedcode"] = printed_c
                if det["xapp"]:
                    tags["xapp"] = det["xapp"]
                if det["art"] and len(det["art"]) > 4:
                    tags["art"] = det["art"]
                if det["writ"] and len(det["writ"]) > 4:
                    tags["writ"] = det["writ"]

                art_trig = det["art"] if len(det["art"]) <= 4 else ""
                writ_trig = det["writ"] if len(det["writ"]) <= 4 else ""
                plot_trig = det["plot"] if len(det["plot"]) <= 4 else ""

                entry = DbiEntry(
                    entry_code=ec,
                    story_code=svcode,
                    pages=det["pages"] if det["pages"] > 0 else 1,
                    layout=layout,
                    plot=plot_trig,
                    writ=writ_trig,
                    art=art_trig,
                    hero=det["hero"],
                    title=entry_title,
                    tags=tags
                )
                entries_found.append(entry)

    entries_found.sort(key=lambda x: x.entry_code)
    issue.entries = entries_found
    db.close()
    return issue


def parse_reference_issue(pub_code: str, issue_num: str) -> Optional[DbiIssue]:
    """
    Extracts the official Inducks DbiIssue for a given publication and issue number.
    Checks local .dbi files first, and falls back to raw Inducks ISV tables.
    """
    path = find_reference_dbi_file(pub_code, issue_num)
    if not path:
        return parse_reference_from_isv(pub_code, issue_num)

    short_pub = pub_code.split("/")[-1].upper()

    issue = None
    lines_block = []
    in_block = False

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line_str = line.rstrip("\r\n")
            if not line_str.strip():
                if in_block:
                    break
                continue

            # Header line: e.g. "TL 3407      h3  [issdate:2021-03-10] ..." or "JM 3882-83   h3 ..."
            if not in_block:
                m_hdr = re.match(rf"^({short_pub}\s+({re.escape(issue_num)}(?:[-/]\d+)?))\s+h[123]", line_str)
                if m_hdr:
                    in_block = True
                    matched_full_code = m_hdr.group(1)
                    matched_num = m_hdr.group(2)
                    lines_block.append(line_str)
                    continue
            else:
                # Still part of the issue if entry belongs to this issue or is continuation
                if (
                    re.match(rf"^{short_pub}\s+{re.escape(matched_num)}[a-z0-9]", line_str)
                    or re.match(rf"^{short_pub}\s+{re.escape(issue_num)}[a-z0-9]", line_str)
                    or line_str.startswith("->")
                    or line_str.startswith(" ")
                ):
                    lines_block.append(line_str)
                else:
                    # New issue reached
                    break

    if not lines_block:
        return None

    # Parse header line
    hdr = lines_block[0]
    hdr_code = matched_full_code
    if not hdr_code and len(lines_block) > 1:
        m_entry = re.match(rf"^({short_pub}\s+({re.escape(issue_num)}(?:[-/]\d+)?))[a-z0-9]", lines_block[1])
        if m_entry:
            hdr_code = m_entry.group(1)
    if not hdr_code:
        m_code = re.match(rf"^({short_pub}\s+({re.escape(issue_num)}(?:[-/]\d+)?))\s+h[123]", hdr)
        if m_code:
            hdr_code = m_code.group(1)

    m_date = re.search(r"\[issdate:([^\]]+)\]", hdr)
    m_inx = re.search(r"\[inx:([^\]]+)\]", hdr)
    m_pages = re.search(r"\[pages:(\d+)\]", hdr)
    m_price = re.search(r"\[price:([^\]]+)\]", hdr)
    clean_hdr = re.sub(r"\[(issdate|inx|pages|price):[^\]]+\]", "", hdr)
    m_comment = re.search(r"\[([^\]]+)\]", clean_hdr)

    issue = DbiIssue(
        publication_code=pub_code,
        issue_number=matched_num if "matched_num" in locals() and matched_num else issue_num,
        issue_code=hdr_code or f"{short_pub} {issue_num}",
        issue_date=m_date.group(1) if m_date else "",
        indexer=m_inx.group(1) if m_inx else "REF",
        pages=int(m_pages.group(1)) if m_pages else 0,
        price=m_price.group(1) if m_price else "",
        comment=m_comment.group(1).strip() if m_comment else ""
    )

    # Parse entries (colonnes et balises Bolderbast : inducks_dbi.lines, la même lecture que le contrôle Dizni)
    for line_str in lines_block[1:]:
        if len(line_str) < 26:
            continue
        fields = dbi_lines.parse_entry(line_str)
        # Code trop long pour sa colonne : « -> » et le vrai code en [entrycode:] / [storycode:]
        # (JM 3880-81p12) ; parse_entry les a déjà repris des balises.
        tag_dict = dbi_lines.tags_of(line_str[52:])
        tag_dict.pop("entrycode", None)
        tag_dict.pop("storycode", None)
        entry = DbiEntry(
            entry_code=fields["entrycode"],
            story_code=fields["storycode"],
            pages=int(fields["pages"]) if fields["pages"].isdigit() else 1,
            layout=fields["pagel"],
            broken_pages=fields["brokpg"],
            plot=fields["plot"],
            writ=fields["writ"],
            art=fields["art"],
            ink=fields["ink"],
            hero=fields["hero"],
            title=fields["title"],
            tags=tag_dict
        )
        issue.entries.append(entry)

    return issue
