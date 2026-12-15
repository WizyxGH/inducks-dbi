"""
disney_filter.py - Filtrage global Disney vs non-Disney pour toutes les entrées DBI.

S'appuie sur la documentation Bolderbast (xe11, xe12, xe18) :
- Codes Inducks officiels (hors Qxx/..., sauf films QM)
- Références officielles, crédits d'auteurs Inducks, personnages (xapp/hero/OCR/Vision)
- Mots-clés éditoriaux Disney vs rubriques/BD franco-belges/publicités hors Disney.
"""

import re
from typing import Iterable, List, Optional, Tuple


_DISNEY_ARTICLE_KW = re.compile(
    r"\b(?:"
    r"disney|picsou|donald|mickey|dingo|daisy|pluto|minnie|pat\s*hibulaire|gontran|"
    r"castors?\s*juniors?|rapetou|flagada|g[eé]o|flairsou|balthazar|calisota|"
    r"duckburg|paperino|topolino|zio\s*paperone|scrooge|mcduck|duck|mouse|"
    r"carl\s*barks|don\s*rosa|scarpa|cavazzano|carpi|bottaro|picsoumaniak|club\s*313|"
    r"comix\s*intro|fan\s*art|inducks|w\.i\.t\.c\.h\.|kingdom\s*hearts"
    r")\b",
    re.IGNORECASE,
)

_NON_DISNEY_ARTICLE_KW = re.compile(
    r"\b(?:"
    r"courrier|zevent|t[eé]l[eé]chat|hello\s*kitty|actu\s*films?|actu\s*musique|"
    r"pixels|manga|horoscope|jeux\s*vid[eé]o|monstrueusement\s*bon|"
    r"photo[\s-]*gag|vos\s+(?:dessins|meilleures\s+blagues)|dessins\s+et\s+photos|"
    r"blagues|astuces|bricolage|recettes?|devinette|"
    r"loisirs?(?:\s+cr[eéil1]atifs?)?|atelier|diy|crafts?|basteln|ricette|"
    r"tiktok|youtubeur|influenceur|t[eé]l[eé]r[eé]alit[eé]"
    r")\b",
    re.IGNORECASE,
)

_NON_DISNEY_COMIC_RE = re.compile(
    r"\b(?:"
    r"les?\s+sisters|titeuf|kid\s+paddle|game\s+over|garfield|les?\s+profs|"
    r"boule\s+et\s+bill|c[eé]dric|ducobu|marsupilami|schtroumpfs?|lou\s*!|"
    r"mortelle\s+ad[eè]le|pico\s+bogue|ast[eé]rix|lucky\s+luke|nelson|tamara|"
    r"m[eé]lusine|les?\s+nombrils|gaston\s+lagaffe|tintin|calvin\s+et\s+hobbes|"
    r"snoopy|peanuts|seuls|dad|les\s+l[eé]gendaires|sardine\s+de\s+l['’]espace|"
    r"ariol|anatole\s+latuile|tom[\s-]tom\s+et\s+nana|mini[\s-]loup|yakari|"
    r"spirou|l[eé]onard|mafalda|rahan|pif|placid\s+et\s+muzo|cubitus|babar|"
    r"calimero|snoopy|winx"
    r")\b",
    re.IGNORECASE,
)

_AD_PROMO_RE = re.compile(
    r"\b(?:"
    r"publicit[eé]|bon\s+de\s+commande|abonnez[\s-]vous|abonnement|"
    r"offre\s+sp[eé]ciale|calciatori|pencil\s+tin|tin\s+speciale|"
    r"operazione\s+a\s+premio|regolamento|abbonamenti|abbonati|spedizione|"
    r"en\s+kiosque\s+d[eè]s\s+le|disponible\s+en\s+librairie|"
    r"panini\s*\.?\s*it|panini\s*comics|fumetteria|libreria|edicol[ae]|"
    r"in\s+vendita|collezione|attacca|calciobalilla|poster|speciale\s+regalo|"
    r"rendi\s+magic[ao]|"
    r"dal\s*\d+\s*(?:ottobre|novembre|dicembre|gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre)"
    r")\b",
    re.IGNORECASE,
)

_MASTHEAD_BOILERPLATE_RE = re.compile(
    r"\b(?:"
    r"le\s+journal\s+de\s+mickey|picsou\s+magazine|super\s+picsou\s+g[eé]ant|"
    r"mickey\s+parade|topolino|micky\s+maus|lustiges?\s+taschenbuch|"
    r"donald\s+duck\s+weekblad|anders\s+and"
    r")\b|©\s*disney",
    re.IGNORECASE,
)


def strip_magazine_boilerplate(lines: Iterable[str]) -> str:
    """Supprime les en-têtes/pieds de page récurrents du magazine pour éviter les faux positifs Disney."""
    cleaned = [
        _MASTHEAD_BOILERPLATE_RE.sub(" ", ln)
        for ln in list(lines)[:25]
    ]
    return " ".join(cleaned)


def is_disney_content(
    kind: str,
    title: str = "",
    page_lines: Optional[List[str]] = None,
    story_code: str = "",
    printed_code: str = "",
    hero: str = "",
    xapp: str = "",
    has_comic_credits: bool = False,
    entry_tags: Optional[dict] = None,
    matched_by_ref: bool = False,
    is_credited_issue: bool = False,
) -> Tuple[bool, str]:
    """
    Filtre global Disney vs non-Disney (tous types d'entrées : cover, story, gag, illustration, article, game, text).
    Retourne (is_disney, reason).
    """
    tags = entry_tags or {}
    lines = page_lines or []
    cleaned_body = strip_magazine_boilerplate(lines)
    top_txt = " ".join(lines[:10])
    combined = f"{title} {cleaned_body}".strip()
    sc = (story_code or "").strip()

    # 1. Couverture (entrée a) : conservée sauf si manifestement hors Disney
    if kind == "cover":
        if _NON_DISNEY_COMIC_RE.search(title or ""):
            return (False, "cover_non_disney_series")
        return (True, "cover_default")

    # 2. Référence officielle Inducks ou code d'histoire Disney valide (non-Q, ou film QM)
    if matched_by_ref:
        return (True, "matched_official_ref")
    if sc and (not sc.startswith("Q") or sc.startswith("QM")):
        return (True, "valid_disney_storycode")
    if printed_code:
        return (True, "valid_printed_code")
    if tags.get("xref"):
        return (True, "explicit_disney_xref")

    # 3. Exclusions fortes : BD franco-belges / presse jeunesse connues, ou publicité pure
    if _NON_DISNEY_COMIC_RE.search(title or "") or _NON_DISNEY_COMIC_RE.search(top_txt):
        return (False, "known_non_disney_comic")
    if _AD_PROMO_RE.search(top_txt) and not _DISNEY_ARTICLE_KW.search(combined) and not (hero or xapp):
        return (False, "advertisement_or_promo")

    # 4. Contenu éditorial (article, texte, jeu) : exige un signal Disney explicite (xe11 Q-code)
    if kind in ("article", "game", "text"):
        if re.match(r"^\s*(?:du|le|au|n°|num[eé]ro|sortie|parution)?\s*\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\s*$", title or "", re.I):
            return (False, "date_only_header")
        if _NON_DISNEY_ARTICLE_KW.search(title or "") and not _DISNEY_ARTICLE_KW.search(title or ""):
            return (False, "non_disney_article_keyword")
        if _DISNEY_ARTICLE_KW.search(combined):
            return (True, "disney_editorial_keyword")
        if (hero and hero != "--") or xapp:
            return (True, "disney_character_in_editorial")
        return (False, "no_disney_signal_in_editorial")

    # 5. Bandes dessinées, gags, illustrations sans code d'histoire reconnu
    has_disney_char = bool((hero and hero != "--") or xapp or _DISNEY_ARTICLE_KW.search(combined))
    if kind in ("story", "gag", "illustration"):
        if has_comic_credits or has_disney_char:
            return (True, "disney_credits_or_character")
        # Dans un numéro qui imprime les crédits sur ses BD Disney, l'absence totale de code/crédit/personnage = hors Disney
        if is_credited_issue:
            return (False, "uncredited_comic_in_credited_issue")
        # Même hors numéro crédité, une illustration sans aucun signal Disney est filtrée
        if kind == "illustration":
            return (False, "unidentified_non_disney_illustration")
        return (True, "unverified_comic_kept")

    return (bool(has_disney_char or has_comic_credits), "fallback")
