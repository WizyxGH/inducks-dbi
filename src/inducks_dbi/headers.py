"""Bolderbast .dbi issue/publication header rules (h1..h3, xh7111)."""

from typing import List


def format_header_issue_code(pub_code: str, issue_number: str, explicit_code: str = "") -> str:
    """Format the 12-char issue code column (cols 0..11) for an h3 header line."""
    pub = (pub_code or "").split("/")[-1].strip()
    code = explicit_code.strip() if explicit_code else ""
    if not code:
        code = f"{pub} {issue_number.strip()}".strip()
    return code[:12].ljust(12)


def format_h2_header(pub_code: str, publication_title: str = "", publisher: str = "") -> str:
    """Format an h2 publication header line ('h' at col 14, '2' at col 15)."""
    pub = (pub_code or "").split("/")[-1].strip()
    h2_code = pub[:12].ljust(12)
    h2_title = f" {publication_title}".rstrip() if publication_title else ""
    h2_tags: List[str] = []
    if publisher:
        h2_tags.append(f"[publisher:{publisher}]")
    h2_tag_str = f" {' '.join(h2_tags)}" if h2_tags else ""
    return f"{h2_code} h2{h2_title}{h2_tag_str}"


def format_h3_header(
    hcode: str,
    issue_title: str = "",
    issue_date: str = "",
    price: str = "",
    indexer: str = "",
    pages: int = 0,
    comment: str = "",
) -> str:
    """Format an h3 issue header line ('h' at col 14, '3' at col 15).
    Official Bolderbast field order: issdate, price, inx, pages, then comment/extra tags.
    """
    tags: List[str] = []
    if issue_date:
        tags.append(f"[issdate:{issue_date}]")
    if price:
        tags.append(f"[price:{price}]")
    if indexer:
        tags.append(f"[inx:{indexer}]")
    if pages:
        tags.append(f"[pages:{pages}]")
    if comment:
        tags.append(f"[{comment}]")

    tag_line = " ".join(tags)
    ititle = f" {issue_title}" if issue_title else ""
    return f"{hcode} h3{ititle} {tag_line}".rstrip() if tag_line else f"{hcode} h3{ititle}".rstrip()
