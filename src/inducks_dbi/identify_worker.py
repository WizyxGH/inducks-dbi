"""Worker JSON persistant (NDJSON sur stdin/stdout) pour exposer inducks-dbi à Electron/Node."""
from __future__ import annotations

import json
import sys
from typing import Any, Dict

from .identify import identify_name, identify_names
from .isv import (
    entries_for_issues,
    issue_by_code,
    load_country_names,
    publication_title,
    publishers_of,
    search_publications,
    single_issue_of,
    story_pages_for_codes,
)


def handle_command(req: Dict[str, Any]) -> Any:
    cmd = str(req.get("cmd") or "").strip()
    if cmd == "identify":
        return identify_name(req.get("name", ""), **(req.get("options") or {}))
    if cmd == "identify_names":
        return identify_names(req.get("requests") or [], entries=bool(req.get("entries")))
    if cmd == "issue_by_code":
        return issue_by_code(req.get("code", ""))
    if cmd == "single_issue_of":
        return single_issue_of(req.get("publicationCode", ""))
    if cmd == "entries_for_issues":
        return entries_for_issues(req.get("codes") or [])
    if cmd == "story_pages_for_codes":
        return story_pages_for_codes(req.get("codes") or [])
    if cmd == "search_publications":
        return search_publications(req.get("query", ""), limit=int(req.get("limit") or 20))
    if cmd == "publication_title":
        return publication_title(req.get("code", ""))
    if cmd == "publishers_of":
        return sorted(publishers_of(req.get("code", "")))
    if cmd == "load_country_names":
        return load_country_names()
    raise ValueError(f"Commande inconnue : {cmd}")


def main() -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        req_id = None
        try:
            req = json.loads(raw)
            req_id = req.get("id")
            result = handle_command(req)
            sys.stdout.write(json.dumps({"id": req_id, "ok": True, "result": result}, ensure_ascii=False) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"id": req_id, "ok": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
