"""Moteur unique d'identification Inducks (partagé entre inducks-dbi, Archiving-Helper et DisneyComicsWatcher)."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List, Optional, Set

from .isv import (
    canonical_stem_for_issue,
    entries_for_issues,
    indexed_pages_of,
    issues_by_title,
    issues_for,
    issues_on_date,
    load_country_names,
    load_issue_index,
    load_publication_index,
    normalize_text,
    publication_title,
    publishers_of,
    resolve_scan_stem,
)

_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_PANINI_RE = re.compile(r"\b(GCDN|TL|PM|MP|JM|SPG|LTB)\s*[-_ ]?(\d{1,5}[a-z]?)\b", re.I)
_NOISE_PARENS_RE = re.compile(
    r"\s*\((?:[^)]*(?:nur\s+download|digital|scan|pdf|cbr|cbz|french|german|italian|english|vf|vostfr|bd|comic|ehapa|gl[eé]nat|panini|dargaud|dupuis|lombard|delcourt|soleil|ed\.?|\d{4})[^)]*)\)",
    re.I,
)
_EXT_RE = re.compile(r"\.(?:cbz|cbr|pdf|zip|rar|7z)$", re.I)
_MONTHS = {
    "janvier": 1, "january": 1, "gennaio": 1, "januar": 1, "jan": 1,
    "fevrier": 2, "février": 2, "february": 2, "febbraio": 2, "februar": 2, "feb": 2, "fev": 2,
    "mars": 3, "march": 3, "marzo": 3, "marz": 3, "märz": 3, "mar": 3,
    "avril": 4, "april": 4, "aprile": 4, "apr": 4, "avr": 4,
    "mai": 5, "may": 5, "maggio": 5,
    "juin": 6, "june": 6, "giugno": 6, "juni": 6, "jun": 6,
    "juillet": 7, "july": 7, "luglio": 7, "juli": 7, "jul": 7,
    "aout": 8, "août": 8, "august": 8, "agosto": 8, "aug": 8,
    "septembre": 9, "september": 9, "settembre": 9, "sep": 9, "sept": 9,
    "octobre": 10, "october": 10, "ottobre": 10, "oktober": 10, "oct": 10,
    "novembre": 11, "november": 11, "nov": 11,
    "decembre": 12, "décembre": 12, "december": 12, "dicembre": 12, "dezember": 12, "dec": 12,
}
_DMY_RE = re.compile(r"\b(\d{1,2})\s+(janvier|january|gennaio|januar|f[eé]vrier|february|febbraio|februar|mars|march|marzo|m[aä]rz|avril|april|aprile|mai|may|maggio|juin|june|giugno|juni|juillet|july|luglio|juli|ao[uû]t|august|agosto|septembre|september|settembre|octobre|october|ottobre|oktober|novembre|november|d[eé]cembre|december|dicembre|dezember)\s+((?:19|20)\d{2})\b", re.I)
_MY_RE = re.compile(r"\b(janvier|january|gennaio|januar|f[eé]vrier|february|febbraio|februar|mars|march|marzo|m[aä]rz|avril|april|aprile|mai|may|maggio|juin|june|giugno|juni|juillet|july|luglio|juli|ao[uû]t|august|agosto|septembre|september|settembre|octobre|october|ottobre|oktober|novembre|november|d[eé]cembre|december|dicembre|dezember)\s+((?:19|20)\d{2})\b", re.I)


def _year_of(date_str: str) -> Optional[int]:
    m = re.match(r"^(\d{4})", str(date_str or "").strip())
    return int(m.group(1)) if m else None


def _safe_folder(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", str(name or "")).strip()


def _parse_name(raw_name: str) -> Dict[str, Any]:
    s = _EXT_RE.sub("", str(raw_name or "").strip())
    stem = s
    years = [int(y) for y in _YEAR_RE.findall(s)]
    cleaned_raw = _NOISE_PARENS_RE.sub(" ", s)
    cleaned_raw = re.sub(r"[_]+", " ", cleaned_raw)
    cleaned_raw = re.sub(r"(?:\bn[°º]|\bno\.?|\bnr\.?|\btome\b|\bvol\.?|\bvolume\b|\bband\b|\bissue\b|#)\s*", " ", cleaned_raw, flags=re.I)
    cleaned_raw = re.sub(r"\bT(\d{1,4})\b", r" \1 ", cleaned_raw)
    cleaned_norm = normalize_text(cleaned_raw)
    parsed_date: Optional[str] = None
    m_dmy = _DMY_RE.search(cleaned_raw)
    if m_dmy:
        mon = _MONTHS.get(m_dmy.group(2).lower())
        if mon:
            parsed_date = f"{int(m_dmy.group(3)):04d}-{mon:02d}-{int(m_dmy.group(1)):02d}"
        cleaned_raw = _DMY_RE.sub(" ", cleaned_raw)
    elif (m_my := _MY_RE.search(cleaned_raw)):
        mon = _MONTHS.get(m_my.group(1).lower())
        if mon:
            parsed_date = f"{int(m_my.group(2)):04d}-{mon:02d}"
        cleaned_raw = _MY_RE.sub(" ", cleaned_raw)
    cleaned_norm = normalize_text(cleaned_raw)

    # Hypothèses de découpe <titre> <numéro> [sous-titre], y compris plages (3760-3761 -> 3760-61) et numéro en tête ("02 - Io Paperino")
    hypotheses: List[Dict[str, Any]] = []
    tokens = cleaned_norm.split()
    for i in range(len(tokens) - 1, 0, -1):
        tok = tokens[i]
        if not re.match(r"^\d{1,5}[a-z]?$", tok):
            continue
        title_part = " ".join(tokens[:i]).strip()
        if len(title_part) < 2:
            continue
        alts = [tok]
        if tok.isdigit():
            alts.append(str(int(tok)))
        if i + 1 < len(tokens) and re.match(r"^\d{1,5}$", tokens[i + 1]):
            nxt = tokens[i + 1]
            if len(nxt) <= 2:
                alts.insert(0, f"{tok}-{nxt}")
            elif len(tok) == len(nxt) and len(nxt) >= 3:
                alts.insert(0, f"{tok}-{nxt[-2:]}")
                alts.insert(1, f"{tok}-{nxt}")
        hyp_years = [y for y in years if str(y) != tok and not (y == 2000 and "mega 2000" in title_part)]
        hypotheses.append({
            "title": title_part,
            "number": alts[0],
            "alternatives": list(dict.fromkeys(alts)),
            "years": hyp_years,
            "subtitle": " ".join(tokens[i + 1:]).strip(),
        })

    if len(tokens) >= 2 and re.match(r"^\d{1,4}$", tokens[0]) and not re.match(r"^(?:19|20)\d{2}$", tokens[0]):
        lead_num = tokens[0]
        rest_title = " ".join(tokens[1:]).strip()
        if len(rest_title) >= 3:
            alts_lead = [lead_num, str(int(lead_num))]
            hypotheses.append({
                "title": rest_title,
                "number": str(int(lead_num)),
                "alternatives": list(dict.fromkeys(alts_lead)),
                "years": years,
                "subtitle": "",
            })

    return {
        "stem": stem,
        "cleaned": cleaned_norm,
        "years": years,
        "parsed_date": parsed_date,
        "hypotheses": hypotheses,
    }


_TITLE_ALIASES: Dict[str, List[str]] = {
    "jdm": ["fr/JM"],
    "picmag": ["fr/PM"],
    "spg": ["fr/SPG"],
    "mp": ["fr/MP"],
    "mega": ["it/MG"],
    "mega 2000": ["it/MG"],
    "mickey donald et cie": ["fr/MDC"],
    "i grandi classici disney serie ii": ["it/GCDN"],
    "i classici disney serie ii": ["it/CD"],
    "paperino": ["it/PM", "it/PAOL"],
    "albi di topolino": ["it/AR", "it/ATM"],
    "ltb sonderband": ["de/LTBSB"],
}
_LEADING_ARTICLES = ("le", "la", "les", "l", "the", "il", "lo", "i", "gli", "der", "die", "das")


def _candidate_publications(title_norm: str) -> List[str]:
    idx = load_publication_index()
    exact = idx["exact"]
    if title_norm in _TITLE_ALIASES:
        return list(_TITLE_ALIASES[title_norm])
    if title_norm in exact:
        return list(dict.fromkeys(exact[title_norm]))
    # Repli sans articles initiaux (ou avec ajout d'article), suffixes génériques, ou abréviation LTB
    expanded = re.sub(r"\bltb\b", "lustiges taschenbuch", title_norm).strip()
    variants = [
        expanded,
        re.sub(r"^(?:le|la|les|l|the|il|lo|i|gli|der|die|das|de|het|een)\s+", "", title_norm).strip(),
        re.sub(r"\s+(?:magazin|magazine|revista)$", "", title_norm).strip(),
        *(f"{art} {title_norm}" for art in _LEADING_ARTICLES),
    ]
    for v in variants:
        if v and v in exact:
            return list(dict.fromkeys(exact[v]))
    return []


def _publication_hint(codes: Iterable[str], preferred_country: Optional[str] = None, issue_number: Optional[str] = None) -> Optional[Dict[str, Any]]:
    pool = [c for c in codes if c]
    if not pool:
        return None
    if preferred_country:
        local = [c for c in pool if c.startswith(f"{preferred_country.lower()}/")]
        if local:
            pool = local
    code = pool[0]
    return {
        "publicationCode": code,
        "title": publication_title(code) or code,
        **({"issueNumber": issue_number} if issue_number else {}),
    }


def _prefix_hint(cleaned: str, preferred_country: Optional[str] = None, issue_number: Optional[str] = None) -> Optional[Dict[str, Any]]:
    idx = load_publication_index()
    exact = idx["exact"]
    tokens = cleaned.split()
    for end in range(len(tokens), 1, -1):
        prefix = " ".join(tokens[:end])
        if len(prefix) >= 5 and prefix in exact:
            return _publication_hint(exact[prefix], preferred_country, issue_number)
    return None


def _uncertified_result(stem: str, reasons: List[str], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "name": stem,
        "isCertified": False,
        "canonicalStem": None,
        "archiveFilename": None,
        "countryCode": None,
        "pubCode": None,
        "publicationCode": None,
        "issueNumber": None,
        "issueCode": None,
        "issuePageCount": None,
        "issueDate": None,
        "imagePrefix": None,
        "countryFolder": None,
        "seriesFolder": None,
        "relativeDirectory": None,
        "matchedPublication": None,
        "officialTitle": None,
        "confidence": "not_certified",
        "reasons": reasons,
        "hint": None,
        "candidates": [],
        "coverVerdict": None,
        "issueEntries": [],
        "partialContent": None,
    }
    if extra:
        res.update(extra)
    return res


def _certified_result(stem: str, issue: Dict[str, Any], confidence: str, reasons: List[str]) -> Dict[str, Any]:
    pub_code = issue["publicationCode"]
    country = pub_code.split("/", 1)[0] if "/" in pub_code else ""
    pub_short = pub_code.split("/", 1)[1] if "/" in pub_code else pub_code
    official_title = publication_title(pub_code) or pub_code
    c_stem = canonical_stem_for_issue(issue["issueCode"], pub_code, issue["issueNumber"])
    countries = load_country_names()
    country_folder = _safe_folder(countries.get(country, country.upper() or "Unknown"))
    series_folder = _safe_folder(official_title)
    return {
        "name": stem,
        "isCertified": True,
        "canonicalStem": c_stem,
        "archiveFilename": f"{c_stem}.cbz",
        "countryCode": country,
        "pubCode": pub_short,
        "publicationCode": pub_code,
        "issueNumber": issue["issueNumber"],
        "issueCode": issue["issueCode"],
        "issuePageCount": issue.get("pageCount") or 0,
        "issueDate": issue.get("date") or "",
        "imagePrefix": f"{c_stem}_",
        "countryFolder": country_folder,
        "seriesFolder": series_folder,
        "relativeDirectory": os.path.join(country_folder, series_folder),
        "matchedPublication": {"country": country, "code": pub_short, "title": official_title},
        "officialTitle": official_title,
        "confidence": confidence,
        "reasons": reasons,
        "hint": None,
        "candidates": [issue["issueCode"]],
        "coverVerdict": None,
        "issueEntries": [],
        "partialContent": None,
    }


def _narrow(matches: List[Dict[str, Any]], predicate, reasons: List[str], label: str) -> List[Dict[str, Any]]:
    if len(matches) <= 1:
        return matches
    kept = [m for m in matches if predicate(m)]
    if kept and len(kept) < len(matches):
        reasons.append(f"{label} : {len(kept)}/{len(matches)}")
        return kept
    return matches


def identify_name(raw_name: str, **options: Any) -> Dict[str, Any]:
    """Identifie un titre/nom de fichier contre le dump Inducks officiel (.isv)."""
    parsed = _parse_name(raw_name)
    stem = parsed["stem"]
    if not load_issue_index():
        return _uncertified_result(stem, ["données Inducks absentes (INDUCKS_DATA_DIR)"])
    if re.search(r"\b(?:couvertures|copertine|covers)\b", stem, re.I):
        return _uncertified_result(stem, ["recueil de couvertures (hors numéro Inducks)"])

    reasons: List[str] = []
    expected: Optional[Set[str]] = set(options["expected_publications"]) if options.get("expected_publications") else None
    if expected is None and options.get("expectedPublications"):
        expected = set(options["expectedPublications"])
    pref_raw = options.get("preferred_country") or options.get("preferredCountry")
    preferred_country = str(pref_raw).lower() if pref_raw else None
    publisher = normalize_text(options.get("publisher") or "")
    image_count = options.get("image_count") if options.get("image_count") is not None else options.get("imageCount")

    def _page_tolerance(pages: int) -> int:
        return max(8, round(pages * 0.15))

    def _check_pages(issue: Dict[str, Any], count: Any) -> Optional[Dict[str, Any]]:
        if not count or not issue.get("pageCount"):
            return None
        pc = int(issue["pageCount"])
        ic = int(count)
        if abs(ic - pc) <= _page_tolerance(pc):
            return None
        indexed = indexed_pages_of(issue["issueCode"])
        base = f"pages : archive {ic} images, Inducks {pc} pages ({issue['issueCode']})"
        if indexed and indexed >= pc * 0.5 and abs(ic - indexed) <= _page_tolerance(indexed):
            return {"partial": {"images": ic, "issuePages": pc, "indexedPages": indexed}}
        return {"reason": f"{base}, contenu indexé {indexed} pages" if indexed else base}

    def finish(issue: Dict[str, Any], confidence: str) -> Dict[str, Any]:
        if expected and issue["publicationCode"] not in expected:
            return _uncertified_result(
                stem,
                reasons + [f"publication hors des publications attendues : {issue['publicationCode']}"],
                {"candidates": [issue["issueCode"]], "hint": {"publicationCode": issue["publicationCode"], "title": publication_title(issue["publicationCode"])}},
            )
        pages = _check_pages(issue, image_count)
        if pages and "reason" in pages:
            return _uncertified_result(stem, reasons + [pages["reason"]], {"candidates": [issue["issueCode"]]})
        res_reasons = list(reasons)
        partial = pages.get("partial") if pages else None
        if partial:
            res_reasons.append(
                f"contenu partiel : {partial['images']} images pour {partial['issuePages']} pages, "
                f"contenu indexé {partial['indexedPages']} pages (publicité / rédactionnel absents)"
            )
        res = _certified_result(stem, issue, confidence, res_reasons)
        res["partialContent"] = partial
        return res

    # 1. Nom de scan exact (fr_JM_3560, fr_PMHS_S5...)
    if not options.get("custom_tome_num") and not options.get("customTomeNum"):
        scan = resolve_scan_stem(stem)
        if scan:
            return finish(scan, "scan_stem_exact")
    if options.get("scan_only") or options.get("scanOnly"):
        return _uncertified_result(stem, ["pas un nom de scan Inducks"])

    # 2. Titre + numéro (hypothèses)
    hypotheses = parsed["hypotheses"]
    title_codes: Set[str] = set()
    matches: List[Dict[str, Any]] = []
    seen_issue_codes: Set[str] = set()
    is_supplement = bool(re.search(r"\bsup(?:p?l[eé]ment)?s?\b", stem, re.I))
    is_hs = bool(re.search(r"\b(?:hors[-\s]?s[eé]rie|hs)\b", stem, re.I))

    for hyp in hypotheses:
        codes = _candidate_publications(hyp["title"])
        for code in codes:
            title_codes.add(code)
            search_codes = [code]
            if is_supplement and publication_title(f"{code}S"):
                search_codes.append(f"{code}S")
            if is_hs and publication_title(f"{code}HS"):
                search_codes = [f"{code}HS", code]
            for sc in search_codes:
                for num in hyp["alternatives"]:
                    for iss in issues_for(sc, num):
                        if iss["issueCode"] not in seen_issue_codes:
                            seen_issue_codes.add(iss["issueCode"])
                            matches.append({"issue": iss, "hypothesis": hyp})

    if matches:
        dated = [
            m for m in matches
            if not m["hypothesis"]["years"]
            or _year_of(m["issue"]["date"]) is None
            or any(abs(y - _year_of(m["issue"]["date"])) <= 1 for y in m["hypothesis"]["years"])
        ]
        if not dated:
            detail = ", ".join(f"{m['issue']['issueCode']} ({m['issue']['date'] or '?'})" for m in matches)
            return _uncertified_result(
                stem,
                [f"date du nom incompatible : {detail}"],
                {
                    "candidates": [m["issue"]["issueCode"] for m in matches],
                    "hint": _publication_hint({m["issue"]["publicationCode"] for m in matches}, preferred_country),
                    "issueNumber": matches[0]["hypothesis"]["number"],
                },
            )
        matches = dated

        if expected:
            in_exp = [m for m in matches if m["issue"]["publicationCode"] in expected]
            if not in_exp:
                return _uncertified_result(stem, [f"publication hors des publications attendues : {', '.join(m['issue']['issueCode'] for m in matches)}"])
            matches = in_exp

        matches = _narrow(matches, lambda m: preferred_country and m["issue"]["publicationCode"].startswith(f"{preferred_country}/"), reasons, "pays préféré")
        if preferred_country and any(c.startswith(f"{preferred_country}/") for c in title_codes) and not any(m["issue"]["publicationCode"].startswith(f"{preferred_country}/") for m in matches):
            return _uncertified_result(
                stem,
                [f"seul un homonyme étranger porte ce numéro : {', '.join(m['issue']['issueCode'] for m in matches)}"],
                {
                    "candidates": [m["issue"]["issueCode"] for m in matches],
                    "hint": _publication_hint([c for c in title_codes if c.startswith(f"{preferred_country}/")], preferred_country),
                    "issueNumber": matches[0]["hypothesis"]["number"],
                },
            )

        pdate = parsed.get("parsed_date")
        if pdate:
            matches = _narrow(matches, lambda m: (m["issue"].get("date") or "").startswith(pdate), reasons, f"date {pdate}")
        if re.search(r"\bbis\b", stem, re.I):
            matches = _narrow(matches, lambda m: m["issue"]["publicationCode"] == "fr/SPGP", reasons, "ancienne série (bis)")
        if is_supplement:
            matches = _narrow(matches, lambda m: "suppl" in (publication_title(m["issue"]["publicationCode"]) or "").lower(), reasons, "supplément")
        elif not re.search(r"\b(?:mini|ristampa|nuova\s+serie|edizione|neuauflage|trade\s+paperback|s[eé]curit[eé]|tour\s+de\s+france)\b", stem, re.I):
            matches = _narrow(matches, lambda m: "(" not in (publication_title(m["issue"]["publicationCode"]) or ""), reasons, "série principale")
        if not re.search(r"\b(?:2nd|3rd|4th|second|third|series|s[eé]rie\s*(?:2|ii))\b", stem, re.I):
            matches = _narrow(matches, lambda m: not re.search(r"\s-\s*(?:2nd|3rd|4th|\d+(?:st|nd|rd|th)|new|second|third)\s+series\b", publication_title(m["issue"]["publicationCode"]) or "", re.I), reasons, "1ère série")
        matches = _narrow(matches, lambda m: len(normalize_text(m["issue"]["title"])) >= 3 and m["hypothesis"]["subtitle"].startswith(normalize_text(m["issue"]["title"])), reasons, "sous-titre = titre Inducks")
        matches = _narrow(matches, lambda m: publisher and any(publisher in p or p in publisher for p in publishers_of(m["issue"]["publicationCode"])), reasons, f"éditeur {publisher}")
        if len(matches) > 1 and not is_supplement:
            matches = _narrow(matches, lambda m: "suppl" not in (publication_title(m["issue"]["publicationCode"]) or "").lower(), reasons, "hors supplément")
        if image_count:
            matches = _narrow(
                matches,
                lambda m: m["issue"].get("pageCount") and "reason" not in (_check_pages(m["issue"], image_count) or {}),
                reasons,
                f"pages ({image_count} images)",
            )
        if not re.search(r"\b(?:giornale|ristampa|collezione|sfusi)\b", stem, re.I):
            matches = _narrow(matches, lambda m: m["issue"]["publicationCode"] == "it/TL", reasons, "Topolino libretto")
        if len(matches) > 1 and len({m["issue"]["publicationCode"].split("/")[0] for m in matches}) == 1:
            by_pub = load_issue_index().get("byPublication", {})
            ranked = sorted(((pub, len(by_pub.get(pub, {}))) for pub in {m["issue"]["publicationCode"] for m in matches}), key=lambda x: -x[1])
            if len(ranked) >= 2 and ranked[0][1] >= 500 and ranked[0][1] >= ranked[1][1] * 4:
                flagship = ranked[0][0]
                matches = _narrow(matches, lambda m: m["issue"]["publicationCode"] == flagship, reasons, "publication de référence")
        matches = _narrow(matches, lambda m: m["issue"]["issueNumber"].lower() == m["hypothesis"]["number"].lower(), reasons, "numéro exact")

        if len(matches) == 1:
            return finish(matches[0]["issue"], "title_issue_exact")
        return _uncertified_result(
            stem,
            reasons + [f"ambigu : {', '.join(m['issue']['issueCode'] for m in matches)}"],
            {
                "candidates": [m["issue"]["issueCode"] for m in matches],
                "hint": _publication_hint({m["issue"]["publicationCode"] for m in matches}, preferred_country),
                "issueNumber": matches[0]["hypothesis"]["number"],
            },
        )

    # 3. Repli sur titre exact d'un numéro (inducks_issue.title), y compris en retirant l'année en tête (ex: "1962 Donald roi de la citronnade")
    pub_idx = load_publication_index()
    cleaned = parsed["cleaned"]
    title_candidates = [cleaned]
    no_lead_year = re.sub(r"^(?:19|20)\d{2}\s+", "", cleaned).strip()
    if no_lead_year and no_lead_year != cleaned:
        title_candidates.append(no_lead_year)
    no_parens = normalize_text(re.sub(r"\([^)]*\)", " ", _EXT_RE.sub("", str(raw_name or "").strip())))
    no_parens_lead = re.sub(r"^(?:19|20)\d{2}\s+", "", no_parens).strip()
    for extra_t in (no_parens, no_parens_lead):
        if extra_t and extra_t not in title_candidates:
            title_candidates.append(extra_t)

    for cand_title in title_candidates:
        if " " not in cand_title or cand_title in pub_idx["exact"]:
            continue
        by_title = issues_by_title(cand_title)
        if parsed["years"] and by_title:
            filtered_by_year = [
                iss for iss in by_title
                if _year_of(iss["date"]) is None or any(abs(y - _year_of(iss["date"])) <= 1 for y in parsed["years"])
            ]
            if filtered_by_year:
                by_title = filtered_by_year
        if expected:
            by_title = [iss for iss in by_title if iss["publicationCode"] in expected]
        if preferred_country and len(by_title) > 1:
            local = [iss for iss in by_title if iss["publicationCode"].startswith(f"{preferred_country}/")]
            if local:
                by_title = local
        if len(by_title) == 1:
            return finish(by_title[0], "issue_title_exact")
        if len(by_title) > 1:
            reasons.append(f"titre de numéro ambigu : {', '.join(i['issueCode'] for i in by_title)}")
            break

    # 4. Recherche par publication + date (ex: Bookys "Le Journal de Mickey - 23 Décembre 2026")
    issue_date_hint = options.get("issue_date") or options.get("issueDate") or parsed.get("parsed_date")
    if issue_date_hint:
        date_hint = _prefix_hint(cleaned, preferred_country)
        pub_pool = list(expected) if expected else (list(title_codes) or ([date_hint["publicationCode"]] if date_hint else []))
        if len(pub_pool) == 1:
            by_date = issues_on_date(pub_pool[0], str(issue_date_hint))
            if len(by_date) == 1:
                return finish(by_date[0], "publication_date_exact")

    if title_codes:
        nums = list(dict.fromkeys(h["number"] for h in hypotheses))
        reasons.append(f"numéro {'/'.join(nums)} absent d'Inducks pour {', '.join(sorted(title_codes))}" if nums else "aucun numéro dans le nom")
    else:
        reasons.append("aucune publication Inducks ne porte ce titre" if hypotheses else "aucun numéro dans le nom")

    target_num = hypotheses[0]["number"] if hypotheses else None
    hint = _publication_hint(title_codes, preferred_country, target_num) or _prefix_hint(cleaned, preferred_country, target_num)
    return _uncertified_result(stem, reasons, {"hint": hint, "issueNumber": target_num})


def identify_names(requests: Iterable[Any], entries: bool = False) -> List[Dict[str, Any]]:
    """Identifie un lot de titres/requêtes et enrichit optionnellement les sommaires."""
    results: List[Dict[str, Any]] = []
    for req in requests:
        if isinstance(req, str):
            results.append(identify_name(req))
        elif isinstance(req, dict):
            opts = {k: v for k, v in req.items() if k != "name"}
            results.append(identify_name(req.get("name", ""), **opts))
        else:
            results.append(_uncertified_result("", ["requête invalide"]))

    if entries:
        codes = [r["issueCode"] for r in results if r.get("isCertified") and r.get("issueCode")]
        emap = entries_for_issues(codes)
        for r in results:
            if r.get("isCertified") and r.get("issueCode"):
                r["issueEntries"] = emap.get(r["issueCode"], [])
    return results
