import json
import re
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class DbiEntry:
    """Represents a single entry line in an Inducks .dbi file."""
    entry_code: str       # e.g. "TL 3407p009" (padded to 12 chars in output)
    story_code: str       # e.g. "I TL 3407-1P" or "IC TL 3407" (padded to 14 chars)
    pages: int            # Page count (2 chars in output)
    broken_pages: str = " "   # " " or "+", "h", "q", "d"; "1/12" goes into [brokpg:1/12]
    layout: str = ""      # pagel: empty = default layout (4 rows) or story default
    plot: str = ""        # 3 or 4-char creator code or "" (4 chars)
    writ: str = ""        # 3 or 4-char creator code or "" (4 chars)
    art: str = ""         # 3 or 4-char creator code or "" (4 chars)
    ink: str = ""         # 3 or 4-char creator code or "" (4 chars)
    hero: str = ""        # Main hero code or "" (4 chars)
    title: str = ""       # Story or article title
    tags: Dict[str, str] = field(default_factory=dict) # e.g. {"printedcode": "...", "xapp": "..."}

    def format_dbi(self) -> str:
        """
        Formats entry according to Inducks Dizni / Bolderbast fixed column specs:
        0..11  (12 chars): EntryCode
        12..25 (14 chars): StoryCode
        26..27 ( 2 chars): Pages (right aligned or left aligned)
        28     ( 1 char) : BrokPg
        29..30 ( 2 chars): PageL
        31     ( 1 char) : space
        32..35 ( 4 chars): Plot
        36..39 ( 4 chars): Writ
        40..43 ( 4 chars): Art
        44..47 ( 4 chars): Ink
        48..51 ( 4 chars): Hero
        52+              : Title and [tag:value] pairs
        """
        # Handle codes > 12 characters (Bolderbast arrow rule)
        if len(self.entry_code) <= 12:
            ec = self.entry_code.ljust(12)
        else:
            ec = "->".ljust(12)
            self.tags["entrycode"] = self.entry_code

        # Handle story codes > 14 characters
        if len(self.story_code) <= 14:
            sc = self.story_code.ljust(14)
        else:
            sc = "->".ljust(14)
            self.tags["storycode"] = self.story_code

        # Bolderbast (xh7111 & Dizni rule #294):
        # - If a 4-char role column has an official Inducks code <= 4 chars, it goes in the
        #   fixed column and NO [role:...] tag may be emitted.
        # - If the name is > 4 chars or multi-author, the column holds '->' and the full name
        #   is placed in [role:Name].
        for role_field in ("plot", "writ", "art", "ink"):
            val = getattr(self, role_field, "").strip()
            if val and len(val) <= 4 and val != "->":
                self.tags.pop(role_field, None)

        # Dizni rule #210: if hero is set (and doesn't end with !, ) or -), it must appear in [xapp:...]
        h_clean = self.hero.strip().rstrip("!)?-")
        if h_clean and h_clean != "--":
            cur_xapp = [x.strip() for x in self.tags.get("xapp", "").split(",") if x.strip()]
            if cur_xapp and h_clean not in cur_xapp:
                cur_xapp.append(h_clean)
                cur_xapp.sort()
                self.tags["xapp"] = ",".join(cur_xapp)

        def column(name: str, value: str, width: int) -> str:
            value = (value or "").strip()
            # If an explicit tag exists for this role, the 4-char column points to it with '->'.
            if name in self.tags and self.tags[name]:
                return "->".ljust(width)
            if value and len(value) <= width and value != "->":
                return value.ljust(width)
            if value and (len(value) > width or value == "->"):
                if value != "->":
                    self.tags[name] = value
                return "->".ljust(width)
            return " " * width

        pg = column("pages", str(self.pages if self.pages > 0 else 0), 2).strip().rjust(2)
        broken = (self.broken_pages or "").strip()
        if len(broken) > 1:
            self.tags["brokpg"] = broken
            broken = "+"
        bp = broken or " "
        pl = column("pagel", self.layout, 2)
        sp = " "

        c_plot = column("plot", self.plot, 4)
        c_writ = column("writ", self.writ, 4)
        c_art  = column("art", self.art, 4)
        c_ink  = column("ink", self.ink, 4)
        c_hero = column("hero", self.hero, 4)

        prefix = f"{ec}{sc}{pg}{bp}{pl}{sp}{c_plot}{c_writ}{c_art}{c_ink}{c_hero}"
        assert len(prefix) == 52, f"Prefix length must be 52, got {len(prefix)}"

        # Title starts at col 53, right after hero, followed by [x:y] tags (xh7111).
        tags = [f"[{k}:{str(v).strip()}]" for k, v in self.tags.items() if v is not None and str(v).strip()]
        return (prefix + " ".join(filter(None, [self.title.strip()] + tags))).rstrip()

    def to_dumili_dict(self) -> dict:
        """Converts to DuMILi / DucksManager compatible item structure."""
        return {
            "entrycode": self.entry_code,
            "storyversioncode": self.story_code,
            "entirepages": self.pages,
            "brokenpages": self.broken_pages.strip(),
            "pagelayout": self.layout.strip(),
            "plot": self.plot.strip() or self.tags.get("plot", ""),
            "writ": self.writ.strip() or self.tags.get("writ", ""),
            "art": self.art.strip() or self.tags.get("art", ""),
            "ink": self.ink.strip() or self.tags.get("ink", ""),
            "hero": self.hero.strip(),
            "title": self.title,
            "tags": self.tags,
        }


@dataclass
class DbiIssue:
    """Represents an entire issue index in Inducks .dbi format."""
    publication_code: str # e.g. "it/TL" or "TL"
    issue_number: str     # e.g. "3407"
    issue_date: str = ""  # YYYY-MM-DD
    indexer: str = "-"   # Indexer initials (Archiving Helper default)
    pages: int = 0        # Total physical pages
    price: str = ""       # e.g. "EUR 3.00"
    comment: str = ""     # Optional editorial comments
    publisher: str = ""   # e.g. "Egmont Ehapa Media", "Panini Comics", "Disney Hachette"
    issue_code: str = ""  # Inducks issue code without country, spacing preserved (e.g. "PM  350")
    issue_title: str = "" # Issue/volume-specific title
    publication_title: str = "" # Full publication name if new series
    is_new_publication: bool = False # If True, emit h2 publication header line
    entries: List[DbiEntry] = field(default_factory=list)

    def header_issue_code(self) -> str:
        pub = self.publication_code.split("/")[-1].strip()
        code = self.issue_code
        if not code:
            try:
                from .db.inducks_db import InducksDb
                code = InducksDb().issue_code(self.publication_code, self.issue_number)
            except Exception:
                code = ""
        if not code and self.entries:
            first_entry = self.entries[0].entry_code
            m = re.match(rf"^({re.escape(pub)}\s+{re.escape(self.issue_number.strip())})", first_entry)
            if m:
                code = m.group(1)
        if not code:
            code = f"{pub} {self.issue_number.strip()}"
        return code[:12].ljust(12)

    def format_dbi(self) -> str:
        """Renders the complete Inducks .dbi text."""
        pub = self.publication_code.split("/")[-1].strip()
        hcode = self.header_issue_code()

        lines = []

        # h2 line (new publication or subseries)
        if self.is_new_publication:
            h2_code = pub[:12].ljust(12)
            h2_title = f" {self.publication_title}".rstrip() if self.publication_title else ""
            h2_tags = []
            if self.publisher:
                h2_tags.append(f"[publisher:{self.publisher}]")
            h2_tag_str = f" {' '.join(h2_tags)}" if h2_tags else ""
            lines.append(f"{h2_code} h2{h2_title}{h2_tag_str}")

        # h3 line (xh7111): 'h' at col 14, level at 15, title then fields from col 17.
        # Official field order: issdate, price, inx, pages.
        tags = []
        if self.issue_date:
            tags.append(f"[issdate:{self.issue_date}]")
        if self.price:
            tags.append(f"[price:{self.price}]")
        if self.indexer:
            tags.append(f"[inx:{self.indexer}]")
        if self.pages:
            tags.append(f"[pages:{self.pages}]")
        if self.comment:
            tags.append(f"[{self.comment}]")

        tag_line = " ".join(tags)
        ititle = f" {self.issue_title}" if self.issue_title else ""
        header_line = f"{hcode} h3{ititle} {tag_line}".rstrip() if tag_line else f"{hcode} h3{ititle}".rstrip()

        lines.append(header_line)
        for e in self.entries:
            lines.append(e.format_dbi())

        return "\n".join(lines) + "\n"

    def to_dumili_json(self) -> str:
        """Produces a DuMILi-compatible JSON format."""
        data = {
            "publicationcode": self.publication_code,
            "issuenumber": self.issue_number,
            "issdate": self.issue_date,
            "pages": self.pages,
            "price": self.price,
            "publisher": self.publisher,
            "comment": self.comment,
            "entries": [e.to_dumili_dict() for e in self.entries]
        }
        return json.dumps(data, indent=2, ensure_ascii=False)
