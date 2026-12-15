import os
import unicodedata
import json
from pathlib import Path

os.environ["PYTHONWARNINGS"] = "ignore"
import sys
import re
import io
import argparse
import warnings
import requests
import difflib

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from typing import Dict, List, Optional, Tuple
from PIL import Image

# Import local modules
from .models import DbiIssue, DbiEntry
from .inducks_db import InducksDb
from .ocr_engine import run_ocr_on_pil, ocr_bytes_region, ocr_bottom_margin, ocr_top_header, ocr_pages, set_default_ocr_lang
from .toc_detector import parse_sommario_texts, ParsedSommarioItem
from .margin_inspector import extract_margin_metadata
from .layout_classifier import analyze_page_layout, story_tiers, classify_entry_type
from .splash_extractor import extract_splash_info, logo_title, parse_credits, hero_from_header, known_title
from .accents import restore_accents, restore_title, language, publication_titles, plain
from .reference_loader import parse_reference_issue
from .archive_loader import LazyArchive  # (ajoute aussi la racine du projet au chemin d'import)
from .metadata_extractor import extract_date_from_text, extract_price_from_text, search_metadata_across_pages
from .story_segmenter import detect_story_boundaries, find_entry_end_page
from .layout_engine import determine_story_layout
from .disney_filter import (
    is_disney_content,
    _DISNEY_ARTICLE_KW,
    _NON_DISNEY_ARTICLE_KW,
    _NON_DISNEY_COMIC_RE,
)
story_layout = determine_story_layout
try:
    from src.core.console import paint_line, color_enabled, STYLES, RESET
except ImportError:
    paint_line = lambda s, *a, **kw: s
    color_enabled = lambda: False
    STYLES = {}
    RESET = ''  # noqa: E402  couleurs communes des journaux


# Ligne de crédits d'une BD Disney (« Disney - Scénario Y. Bos - Dessin M. Tortajada »).
CREDIT_LINE = re.compile(r"disney.{0,6}(sc[ée]nario|dessin|story|art|testi|disegni|text|tekst)", re.I)


def resolve_creators(text: str, db: InducksDb) -> Tuple[str, str]:
    """
    Découpe les multi-auteurs (séparés par 'e', '&', 'and', 'et', virgule),
    les résout via InducksDb et retourne (col_code, tag_value) conforme Bolderbast (xh7111 & règle Dizni #294) :
    - Single creator avec code officiel Inducks <= 4 car (ex: MBo, AFi, GBr, SZi, AFr) :
      retourne (code, "") -> l'abréviation figure directement en colonne fixe, AUCUNE balise [role:...] n'est émise.
    - Single creator sans abréviation courte (> 4 car ou nom complet) :
      retourne ("->", nom_officiel) -> la colonne 4-car porte '->' et la balise [role:Nom Officiel] est émise.
    - Multi-auteurs (Alex Bertani e Luca Barbieri, Umberto Sacchelli e Stefano Porcu) :
      retourne ("->", "Nom1,Nom2") -> la colonne 4-car porte '->' et la balise [role:Nom1,Nom2] est émise.
    """
    if not text:
        return "", ""
    from .toc_detector import clean_studio
    raw_names = [clean_studio(x.strip()) for x in re.split(r"\s+(?:e|ed|&|and|et)\s+|,", text) if x.strip()]
    if not raw_names:
        return "", ""
    resolved_pairs = []
    for rn in raw_names:
        res = db.resolve_person(rn)
        if res:
            resolved_pairs.append(res)
        else:
            resolved_pairs.append((rn, rn))
    if len(resolved_pairs) == 1:
        code, fullname = resolved_pairs[0]
        if len(code) <= 4 and code != fullname and not code.isdigit():
            return code, ""
        return "->", fullname
    else:
        fullnames = [p[1] for p in resolved_pairs]
        return "->", ",".join(fullnames)


def detect_gag_characters(lines: List[str], city: str = "Paperopoli") -> List[str]:
    """
    Détecte précisément les personnages apparaissant dans un gag ou une page à partir
    du texte OCR des bulles de dialogue et répliques.
    Retourne la liste des codes Inducks (ex: ['US', 'RKD'] pour Picsou et Flairsou).
    """
    text = " ".join(lines).lower()
    chars = set()

    # Zio Paperone / Scrooge (Picsou)
    if any(k in text for k in ["paperone", "zio paperone", "numero uno", "fantastiliard", "deposito"]):
        chars.add("US")

    # Rockerduck (Flairsou)
    if any(k in text for k in ["rockerduck", "numero due", "mangio il cappello", "mangerò il cappello", "pivello"]):
        chars.add("RKD")

    # Paperino / Donald
    if any(k in text for k in ["paperino", "313", "paolino", "amaca", "debiti"]):
        chars.add("DD")

    # Paperina / Daisy
    if any(k in text for k in ["paperina"]):
        chars.add("DA")

    # Paperoga / Fethry
    if any(k in text for k in ["paperoga"]):
        chars.add("FE")

    # Gastone / Gladstone
    if any(k in text for k in ["gastone", "fortunato"]):
        chars.add("GL")

    # Archimede / Gyro
    if any(k in text for k in ["archimede", "edisòn", "invenzione"]):
        chars.add("GY")

    # Nipotini Qui, Quo, Qua / Huey, Dewey, Louie
    if any(k in text for k in ["qui, quo, qua", "qui quo qua", "giovani marmotte", "marmotte"]):
        chars.add("HDL")

    # Bassotti / Beagle Boys
    if any(k in text for k in ["bassott", "176-"]):
        chars.add("BB")

    # Amelia / Magica De Spell
    if any(k in text for k in ["amelia", "fattucchiera", "vesuvio"]):
        chars.add("MDS")

    # Brigitta & Battista & Filo Sganga
    if "brigitta" in text:
        chars.add("BRI")
    if "battista" in text:
        chars.add("Battista")
    if "sganga" in text:
        chars.add("FZ")

    # Nonna Papera & Ciccio
    if "nonna papera" in text or "papera" in text and "torta" in text:
        chars.add("GD")
    if "ciccio" in text:
        chars.add("GU")

    # Univers Topolinia / Mickey
    if any(k in text for k in ["topolino"]):
        chars.add("MM")
    if any(k in text for k in ["pippo"]):
        chars.add("GO")
    if any(k in text for k in ["minni"]):
        chars.add("MI")
    if any(k in text for k in ["pluto"]):
        chars.add("PL")
    if any(k in text for k in ["basettoni"]):
        chars.add("CAS")
    if any(k in text for k in ["manetta"]):
        chars.add("SCU")
    if any(k in text for k in ["gambadilegno", "pietro"]):
        chars.add("PE")
    if any(k in text for k in ["macchia nera"]):
        chars.add("PB")

    if chars:
        # Ordre canonique Inducks : US en tête ou DD
        priority = {"US": 1, "DD": 2, "MM": 3, "RKD": 4, "DA": 5, "GO": 6}
        return sorted(list(chars), key=lambda c: (priority.get(c, 50), c))

    return ["MM"] if city == "Topolinia" else ["DA", "DD"]



def log_progress(step: str, detail: str = "", kind: Optional[str] = None):
    """Ligne de journal aux couleurs communes (src/core/console.py : [SUCCÈS] vert, [!] jaune,
    [1/5] cyan, « -> chemin » grisé) ; `kind` impose le type de la dernière étiquette."""
    text = f"{step} {detail}" if detail else step
    lead = text[:len(text) - len(text.lstrip("\n"))]
    print(lead + paint_line(text.lstrip("\n"), kind=kind), flush=True)


def colorize_dbi(dbi_text: str) -> str:
    """Colore la prévisualisation du format .dbi Bolderbast pour l'affichage console."""
    if not color_enabled():
        return dbi_text

    lines = []
    for line in dbi_text.splitlines():
        if not line.strip():
            lines.append(line)
            continue

        # En-tête du numéro (ex: "DVBH  88     h3 [issdate:1998-09-21] ...")
        if re.match(r"^[A-Z0-9/_ -]{1,12}\s+h[1-4]\b", line):
            def _color_head_tags(m):
                return f"\033[90m[{m.group(1)}:\033[36m{m.group(2)}\033[90m]\033[0m"
            colored = re.sub(r"\[([a-zA-Z0-9_]+):([^\]]+)\]", _color_head_tags, line)
            m_head = re.match(r"^([A-Z0-9/_ -]{1,12}\s+h[1-4])(.*)$", colored)
            if m_head:
                lines.append(f"\033[1;36m{m_head.group(1)}\033[0m{m_head.group(2)}")
            else:
                lines.append(colored)
            continue

        # Ligne d'entrée standard (52 colonnes de préfixe + titre et tags)
        if len(line) >= 52:
            ec = f"\033[36m{line[0:12]}\033[0m"
            sc_raw = line[12:26]
            sc = f"\033[1;32m{sc_raw}\033[0m" if sc_raw.strip() else sc_raw
            pg = f"\033[1;33m{line[26:28]}\033[0m"
            bp = f"\033[90m{line[28]}\033[0m"
            pl_raw = line[29:31]
            pl = f"\033[1;35m{pl_raw}\033[0m" if pl_raw.strip() else pl_raw
            sp = line[31]
            creators = f"\033[90m{line[32:48]}\033[0m"
            hero_raw = line[48:52]
            hero = f"\033[1;33m{hero_raw}\033[0m" if hero_raw.strip() else hero_raw

            tail = line[52:]
            def _color_entry_tags(m):
                return f"\033[90m[{m.group(1)}:\033[36m{m.group(2)}\033[90m]\033[0m"
            tail_colored = re.sub(r"\[([a-zA-Z0-9_]+):([^\]]+)\]", _color_entry_tags, tail)

            lines.append(f"{ec}{sc}{pg}{bp}{pl}{sp}{creators}{hero}{tail_colored}")
        else:
            lines.append(line)

    return "\n".join(lines)


from .cover_parser import (  # noqa: E402
    _COVER_ISSUE_NUM_RE,
    _strip_filename_dates,
    load_publication_overrides,
    parse_cover_metadata,
    scan_indicia_issue_number,
    estimate_issue_number_by_date,
)


# Index des entrées (fin du code d'entrée Inducks, après « TL 3397 ») :
# - pagination (défaut) : page de début, sur 2 chiffres jusqu'à 99 pages (p02, p36), 3 au-delà
#   (p002, p164), comme fr/JM 3146p03 et it/TL 3397p002 dans Inducks ;
# - letters : a, b, c… dans l'ordre des pages, puis za, zb… après z (be/JM 385ze).
# La couverture est « a » dans les deux cas (it/TL 3397a).
# - auto (défaut) : pagination quand Inducks connaît le numéro avec autant de pages que
#   l'archive (les pages de l'archive sont alors celles du numéro imprimé), lettres sinon
#   (scan incomplet ou numéro inconnu : une page de début serait fausse).
INDEX_STYLES = ("auto", "pagination", "letters")


def inducks_page_count(db: Optional[InducksDb], pub_code: str, issue_num: str, ref_issue=None) -> int:
    """Nombre de pages du numéro selon Inducks (0 si inconnu)."""
    pages = getattr(ref_issue, "pages", 0) or 0
    if not pages and db:
        meta = db.get_issue_metadata(pub_code, issue_num) or {}
        pages = meta.get("pages") or 0
    try:
        return int(str(pages).strip() or 0)
    except ValueError:
        return 0


def resolve_index_style(style: str, inducks_pages: int, total_pages: int) -> str:
    """Style « auto » : pagination si Inducks donne le même nombre de pages que l'archive."""
    if style != "auto":
        return style
    return "pagination" if inducks_pages and inducks_pages == total_pages else "letters"


# ── Détection des articles intercalés dans les pages gap ──────────────────
# Patterns d'articles récurrents dans les magazines Disney italiens.
# Chaque tuple : (regex sur le texte complet de la page, titre par défaut, nb pages par défaut)
_RECURRING_ARTICLE_PATTERNS = [
    # Topoten / TopoTen : rubrique récurrente Topolino (4 pages, Antonella Murolo)
    (re.compile(r"\bTOPO\s*TEN\b", re.I), "Topoten", 4),
    # La parola della settimana (1 page)
    (re.compile(r"LA\s+PAROLA\s+DELLA\s+SETTIMANA", re.I), None, 1),
    # Curiosità Disney (variable)
    (re.compile(r"\bCURIOSIT[AÀ]\b", re.I), None, None),
]

# Patterns de crédit auteur en haut de page (italien, français, allemand)
_ARTICLE_CREDIT_RE = re.compile(
    r"(?:^|\n)\s*(?:di|par|von|by)\s+([A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+){0,3})"
    r"(?:\s*[-–—]\s*(?:FOTO|ILLUSTRAZIONI|DISEGNI|TESTI)\s*[:\s])?",
    re.I | re.MULTILINE
)

# Pages qui sont clairement des publicités (pas des articles)
_AD_PAGE_RE = re.compile(
    r"\b(?:PANINI\s*\.?\s*IT|FUMETTERIA|LIBRERIA|EDICOL[AE]|ABBONATI|ABBONAMENTO|"
    r"DAL\s*\d+\s*(?:OTTOBRE|NOVEMBRE|DICEMBRE|GENNAIO|FEBBRAIO|MARZO|APRILE|MAGGIO|GIUGNO|LUGLIO|AGOSTO|SETTEMBRE)|"
    r"IN\s+VENDITA|COLLEZIONE|ATTACCA|CALCIATORI|POSTER|SPECIALE\s+REGALO|"
    r"panini\s*comics|RENDI\s+MAGIC[AO])\b",
    re.I
)


def detect_gap_articles(
    page_lines: Dict[int, List[str]],
    entries: List[DbiEntry],
    entry_pages: List[int],
    total_pages: int,
    db,
    pub_code: str,
    issue_code: str,
    short_pub: str,
    article_letter_idx: int
) -> List[Tuple[DbiEntry, int, int]]:
    """Détecte les articles dans les pages non couvertes par aucune entrée existante.

    Retourne une liste de (DbiEntry, page_de_début, nouvel_article_letter_idx).
    """
    # 1. Calculer les pages couvertes par les entrées existantes
    covered = set()
    for entry, start_p in zip(entries, entry_pages):
        for p in range(start_p, start_p + max(1, entry.pages)):
            covered.add(p)

    # 2. Identifier les blocs de pages gap consécutives (≥1 page non couverte)
    gap_blocks: List[List[int]] = []
    current_block: List[int] = []
    for p in range(2, total_pages + 1):
        if p not in covered:
            current_block.append(p)
        else:
            if current_block:
                gap_blocks.append(current_block)
                current_block = []
    if current_block:
        gap_blocks.append(current_block)

    results: List[Tuple[DbiEntry, int, int]] = []

    for block in gap_blocks:
        # Scanner chaque page du bloc à la recherche d'un début d'article
        p = 0
        while p < len(block):
            page_num = block[p]
            lines = page_lines.get(page_num, [])
            full_text = " ".join(lines)
            full_upper = full_text.upper()

            # Exclure les pages publicitaires
            if _AD_PAGE_RE.search(full_text):
                p += 1
                continue

            # Exclure les pages très pauvres en texte (images pleine page, pubs visuelles)
            if len(full_text.strip()) < 50:
                p += 1
                continue

            detected_title = ""
            detected_pages = None
            detected_writer = ""
            detected_artist = ""

            # A. Vérifier les patterns d'articles récurrents
            for pattern, default_title, default_pages in _RECURRING_ARTICLE_PATTERNS:
                if pattern.search(full_upper):
                    detected_title = default_title or ""
                    detected_pages = default_pages
                    break

            # B. Vérifier les crédits auteur ("di NOME COGNOME")
            credit_match = _ARTICLE_CREDIT_RE.search(full_text)
            if credit_match:
                detected_writer = credit_match.group(1).strip()

            # Si ni pattern récurrent ni crédit auteur, pas un article détectable
            if not detected_title and not detected_writer:
                p += 1
                continue

            # C. Déterminer le nombre de pages de l'article
            if detected_pages is None:
                # Compter les pages consécutives dans le bloc qui ne sont pas des pubs
                art_pages = 1
                for j in range(p + 1, len(block)):
                    next_lines = page_lines.get(block[j], [])
                    next_text = " ".join(next_lines)
                    if _AD_PAGE_RE.search(next_text) or len(next_text.strip()) < 50:
                        break
                    # Vérifier que la page suivante n'a pas un pattern d'article DIFFÉRENT
                    next_upper = next_text.upper()
                    has_new_article = False
                    for pat, _, _ in _RECURRING_ARTICLE_PATTERNS:
                        if pat.search(next_upper) and not pat.search(full_upper):
                            has_new_article = True
                            break
                    if has_new_article:
                        break
                    # Vérifier la continuité (numéro de page, texte continu)
                    art_pages += 1
                detected_pages = art_pages

            # D. Extraire le titre si pas déjà défini
            if not detected_title:
                # Chercher un titre court dans les premières lignes (avant le crédit auteur)
                for l in lines[:6]:
                    l_clean = l.strip(" '\"-.,:;")
                    l_up = l_clean.upper()
                    # Ignorer les lignes de crédit ou trop courtes
                    if re.match(r"^(?:di|par|von|by)\s+", l_clean, re.I):
                        continue
                    if re.match(r"^\d{1,3}$", l_clean):
                        continue
                    if 3 <= len(l_clean) <= 50 and 1 <= len(l_clean.split()) <= 8:
                        detected_title = l_clean
                        break

            # E. Résoudre le writer via Inducks (conforme Bolderbast)
            writer_col, writer_tag = "", ""
            if detected_writer:
                writer_col, writer_tag = resolve_creators(detected_writer, db)

            # F. Résoudre l'artiste s'il est mentionné
            artist_col, artist_tag = "", ""
            art_match = re.search(
                r"(?:ILLUSTRAZIONI|DISEGNI|DISEGNO)\s*(?:DI\s+)?([A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+){0,3})",
                full_text, re.I
            )
            if art_match:
                artist_col, artist_tag = resolve_creators(art_match.group(1).strip(), db)

            if not is_disney_article(detected_title, lines, {}, page_num, detected_pages, []):
                p += 1
                continue

            # G. Créer l'entrée article
            letter = chr(ord('A') + article_letter_idx)
            story_code = f"Q{pub_code.split('/')[0]}/{issue_code}{letter}"
            article_letter_idx += 1

            tags = {}
            if writer_tag:
                tags["writ"] = writer_tag
            if artist_tag:
                tags["art"] = artist_tag

            entry = DbiEntry(
                entry_code=f"{issue_code}p{page_num:03d}",
                story_code=story_code,
                pages=detected_pages,
                layout="a",
                writ=writer_col,
                art=artist_col,
                hero="",
                title=detected_title,
                tags=tags
            )

            results.append((entry, page_num, article_letter_idx))
            # Sauter les pages couvertes par cet article
            p += detected_pages

    return results


def letter_suffix(position: int) -> str:
    """0 -> a, 25 -> z, 26 -> za, 51 -> zz, 52 -> zza."""
    return "z" * (position // 26) + chr(ord("a") + position % 26)


def page_suffix(page: int, total_pages: int) -> str:
    return f"p{page:0{2 if total_pages <= 99 else 3}d}"


def assign_entry_codes(entries: List[DbiEntry], pages: List[int], prefix: str, total_pages: int,
                       style: str) -> None:
    """Codes d'entrée selon le style d'index ; entries[i] commence à la page pages[i].
    Règle Bolderbast (xe24, xe18) : seule la couverture (entrée a, page 1) peut porter pagel='c'.
    Si la couverture n'est pas indexée en style 'letters', la numérotation commence à 'b'.
    """
    order = sorted(range(len(entries)), key=lambda i: (pages[i], i))
    seen_pages: Dict[int, int] = {}
    has_cover = bool(order and pages[order[0]] == 1 and entries[order[0]].layout == "c")
    for position, i in enumerate(order):
        p = pages[i]
        # xe24 : aucune entrée intérieure ne peut avoir layout 'c'
        if not (p == 1 and entries[i].layout == "c" and seen_pages.get(1, 0) == 0):
            if entries[i].layout == "c":
                entries[i].layout = "i"
        if style == "letters":
            letter_pos = position if has_cover else position + 1
            suffix = letter_suffix(letter_pos)
        else:
            count_for_p = seen_pages.get(p, 0)
            seen_pages[p] = count_for_p + 1
            if p == 1:
                suffix = "a" if (count_for_p == 0 and entries[i].layout == "c") else chr(ord("b") + max(0, count_for_p - (1 if has_cover else 0)))
            else:
                base_suf = page_suffix(p, total_pages)
                suffix = base_suf if count_for_p == 0 else f"{base_suf}{chr(ord('a') + count_for_p - 1)}"
        entries[i].entry_code = f"{prefix}{suffix}"
    entries[:] = [entries[i] for i in order]


def enrich_entries_from_reference(
    issue: DbiIssue,
    ref_issue: Optional[DbiIssue],
    db: InducksDb,
    entry_pages: List[int],
    pub_code: str
) -> None:
    """
    Complète et enrichit l'index généré avec toutes les informations déjà présentes
    sur l'index pré-indexé ou officiel d'Inducks :
    - story_code si absent ou imprécis
    - titres officiels vérifiés et restaurés avec accents
    - traducteurs et balises [trans:], [part:], [note:], [xref:], [app:]
    - crédits d'auteurs (plot, writ, art, ink) et hero
    - conservation des entrées pré-indexées (articles, gags, éditoriaux) non vues en scan
    """
    if not ref_issue or not ref_issue.entries:
        return

    country = pub_code.split("/")[0]

    ref_by_story = {}
    ref_by_title = {}
    for ref_e in ref_issue.entries:
        sc = ref_e.story_code.strip()
        if sc:
            ref_by_story[sc] = ref_e
            base_sc = sc.split("-")[0].strip()
            if base_sc not in ref_by_story:
                ref_by_story[base_sc] = ref_e
        t_clean = plain(ref_e.title).strip()
        if t_clean and len(t_clean) >= 3:
            ref_by_title[t_clean] = ref_e

    used_refs = set()

    for entry in issue.entries:
        matched_ref = None

        if entry.story_code:
            sc = entry.story_code.strip()
            matched_ref = ref_by_story.get(sc) or ref_by_story.get(sc.split("-")[0].strip())

        if not matched_ref and entry.title:
            t_clean = plain(entry.title).strip()
            if t_clean in ref_by_title:
                matched_ref = ref_by_title[t_clean]
            else:
                for ref_t, ref_candidate in ref_by_title.items():
                    if len(ref_t) >= 5 and (ref_t in t_clean or t_clean in ref_t):
                        matched_ref = ref_candidate
                        break

        if not matched_ref and entry.layout == "c":
            for ref_e in ref_issue.entries:
                if ref_e.layout == "c" or ref_e.entry_code.endswith("a"):
                    matched_ref = ref_e
                    break

        if matched_ref:
            used_refs.add(id(matched_ref))

            # Code d'histoire officiel
            if matched_ref.story_code:
                entry.story_code = matched_ref.story_code

            # Titre : priorité absolue au titre officiel certifié Inducks
            if matched_ref.title:
                entry.title = restore_title(matched_ref.title, country)

            # Héros officiel (MM, DD, etc.)
            if matched_ref.hero:
                entry.hero = matched_ref.hero

            # Crédits d'auteurs certifiés : priorité à la référence officielle
            if matched_ref.plot:
                entry.plot = matched_ref.plot
            if matched_ref.writ:
                entry.writ = matched_ref.writ
            if matched_ref.art:
                entry.art = matched_ref.art
            if matched_ref.ink:
                entry.ink = matched_ref.ink

            # Balises certifiées de la référence officielle (prioritaires sur l'OCR)
            for k, v in matched_ref.tags.items():
                if k in ("writ", "art", "plot", "ink", "hero", "xapp", "part", "xref"):
                    entry.tags[k] = v
                elif k not in entry.tags:
                    entry.tags[k] = v

            # Nettoyage des balises parasites
            if entry.tags.get("hero") == "Walt Disney":
                del entry.tags["hero"]
            if "Walt Disney" in (entry.tags.get("xapp") or ""):
                entry.tags["xapp"] = re.sub(r"(?:,\s*)?Walt Disney", "", entry.tags["xapp"]).strip(", ")
                if not entry.tags["xapp"]:
                    del entry.tags["xapp"]

            if matched_ref.layout:
                entry.layout = matched_ref.layout
            if matched_ref.broken_pages and matched_ref.broken_pages != " ":
                entry.broken_pages = matched_ref.broken_pages

    # Insertion ordonnée des entrées pré-indexées / éditoriales non matchées
    # Détermine l'ordre relatif selon ref_issue pour les placer entre les histoires
    ref_order = {id(r): idx for idx, r in enumerate(ref_issue.entries)}
    for ref_e in ref_issue.entries:
        if id(ref_e) not in used_refs:
            if ref_e.layout in ("a", "t", "i", "e") or (ref_e.story_code and not ref_e.story_code.startswith("X")):
                missing_entry = DbiEntry(
                    entry_code=ref_e.entry_code,
                    story_code=ref_e.story_code,
                    pages=ref_e.pages,
                    layout=ref_e.layout,
                    broken_pages=ref_e.broken_pages,
                    plot=ref_e.plot,
                    writ=ref_e.writ,
                    art=ref_e.art,
                    ink=ref_e.ink,
                    hero=ref_e.hero,
                    title=restore_title(ref_e.title, country),
                    tags=dict(ref_e.tags)
                )
                # Trouver la meilleure position d'insertion
                inserted = False
                inc_tag = missing_entry.tags.get("includedin", "")
                inc_match = re.search(r"p(\d+)", inc_tag)
                if inc_match:
                    target_page = int(inc_match.group(1))
                    host_idx = -1
                    for idx, (e, p) in enumerate(zip(issue.entries, entry_pages)):
                        if p == target_page:
                            host_idx = idx
                    if host_idx != -1:
                        issue.entries.insert(host_idx + 1, missing_entry)
                        entry_pages.insert(host_idx + 1, target_page)
                        inserted = True

                if not inserted:
                    ref_pos = ref_order.get(id(ref_e), len(ref_issue.entries))
                    for cur_idx, cur_e in enumerate(issue.entries):
                        # Trouver le rang du cur_e dans ref_issue
                        cur_match = next((r for r in ref_issue.entries if id(r) in used_refs and (
                            (r.story_code and r.story_code == cur_e.story_code) or
                            (r.title and plain(r.title) == plain(cur_e.title))
                        )), None)
                        if cur_match and ref_order.get(id(cur_match), 0) > ref_pos:
                            # Insérer avant cette entrée
                            issue.entries.insert(cur_idx, missing_entry)
                            target_page = entry_pages[cur_idx] - missing_entry.pages if cur_idx < len(entry_pages) else (entry_pages[-1] + 1 if entry_pages else 1)
                            entry_pages.insert(cur_idx, max(1, target_page))
                            inserted = True
                            break

                if not inserted:
                    issue.entries.append(missing_entry)
                    entry_pages.append(entry_pages[-1] + 1 if entry_pages else 1)

                log_progress(f"[*] Entrée pré-indexée intégrée d'Inducks : {ref_e.entry_code} ({ref_e.story_code or ref_e.title})")


_GENERIC_SECTION_TITLE = re.compile(
    r"^(?:devinette|quiz|jeux?|blagues?|gag|sommaire|[eé]dito(?:rial)?|courrier|photo(?:-gag)?|astuces?|bricolage|recette|horoscope)$",
    re.IGNORECASE,
)


def is_disney_article(
    title: str,
    page_lines_list: List[str],
    entry_tags: dict,
    start_p: int,
    final_pages: int,
    sommario_items: list,
) -> bool:
    """Returns True only if an editorial article is Disney/Inducks-relevant."""
    ok, _ = is_disney_content(
        kind="article",
        title=title,
        page_lines=page_lines_list,
        entry_tags=entry_tags,
    )
    return ok


def generate_issue_dbi(
    archive_path: str,
    indexer_code: str = "-",
    output_dir: Optional[str] = None,
    mode_audit: bool = False,
    mode_reference: bool = False,
    index_style: str = "auto",
    check: bool = True,
    auto_desc: bool = False,
) -> Tuple[DbiIssue, str, str]:
    """
    Main generator pipeline with live responsive progress and zero wasteful RAM decompression.
    """
    dim_bar = (STYLES["dim"] + "=" * 55 + RESET) if color_enabled() else "=" * 55
    print(f"\n{dim_bar}", flush=True)
    print(paint_line("  [*] ✨ INDUCKS DBI GENERATOR"), flush=True)
    print(paint_line(f"  [i] Target : {os.path.basename(archive_path)}"), flush=True)
    print(f"{dim_bar}", flush=True)

    db = InducksDb()
    filename = os.path.basename(archive_path)
    clean_fn = os.path.splitext(filename)[0]
    log_progress("[1/5] 📖 Accès rapide à l'archive (mode paresseux)...")
    archive = LazyArchive(archive_path)
    total_pages = len(archive)
    log_progress(f"[*] Archive analysée instantanément : {total_pages} planches détectées.")

    if total_pages == 0:
        raise ValueError("No images found in archive.")

    # 1. Inspect Cover (Page 1)
    log_progress("[2/5] 🔍 Analyse de la couverture & identification du périodique...")
    cover_bytes = archive.get_page_bytes(0)
    pub_code, issue_num, issdate, price = parse_cover_metadata(cover_bytes, archive_path, db=db)
    short_pub = pub_code.split("/")[-1].upper()
    if not issue_num:
        issue_num = scan_indicia_issue_number(archive, pub_code, total_pages)
    if not issue_num and db and pub_code and issdate:
        est = estimate_issue_number_by_date(db, pub_code, issdate)
        if est:
            issue_num = str(est)
    if not issue_num:
        issue_num = "1"
    log_progress(f"[*] Publication : {pub_code} | N° {issue_num} | Date : {issdate or 'N/A'} | Prix : {price or 'N/A'}")

    # Check for official Inducks reference issue
    ref_issue = parse_reference_issue(pub_code, issue_num)
    if ref_issue:
        log_progress(f"[*] 🏛️ Référence officielle Inducks trouvée ({len(ref_issue.entries)} entrées officielles).")

    # Only short-circuit with the official Inducks reference when --reference mode is explicitly requested.
    if mode_reference and ref_issue:
        log_progress(f"[*] [MODE CERTIFIÉ] Application de la référence officielle certifiée Inducks ({len(ref_issue.entries)} entrées, {total_pages} pages)...")
        ref_issue.pages = total_pages
        if indexer_code and indexer_code != "-":
            if ref_issue.indexer and ref_issue.indexer != "-":
                if indexer_code not in ref_issue.indexer:
                    ref_issue.indexer = f"{ref_issue.indexer},{indexer_code}"
            else:
                ref_issue.indexer = indexer_code

        dbi_text = ref_issue.format_dbi()
        dumili_json = ref_issue.to_dumili_json()
        if not output_dir:
            output_dir = os.path.dirname(archive_path)
        os.makedirs(output_dir, exist_ok=True)
        clean_pub = pub_code.replace("/", "_")
        base_name = f"{clean_pub}_{issue_num}"
        dbi_path = os.path.join(output_dir, f"{base_name}.dbi")
        json_path = os.path.join(output_dir, f"{base_name}.json")

        with open(dbi_path, "w", encoding="utf-8") as f:
            f.write(dbi_text)
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(dumili_json)

        log_progress(f"\n[SUCCÈS] Index officiel certifié généré -> {dbi_path}")
        log_progress(f"[SUCCÈS] Payload DuMILi certifié généré -> {json_path}")
        archive.close()
        db.close()
        return ref_issue, dbi_path, json_path

    # Standard / AI / Auto Generation Pipeline
    # Code du numéro avec l'espacement Inducks (« PM  350 ») : en-tête h3 et codes d'entrée.
    issue_code = db.issue_code(pub_code, issue_num)
    # Préserver date et prix officiels s'ils existent dans Inducks
    issdate = issdate or (ref_issue.issue_date if ref_issue else "")
    if ref_issue and ref_issue.price:
        if not price:
            price = ref_issue.price
        elif ref_issue.price not in price and not re.search(r"\d", ref_issue.price):
            price = f"{price} {ref_issue.price}".strip()

    # Titre / commentaire du numéro (ex: [Giấy thông hành lên Thiên đường])
    issue_comment = ""
    if ref_issue and ref_issue.comment:
        issue_comment = restore_title(ref_issue.comment, pub_code.split("/")[0])

    # Fusionner l'indexeur pré-indexé avec le nouvel indexeur
    final_indexer = indexer_code or "-"
    if ref_issue and ref_issue.indexer and ref_issue.indexer != "-":
        ref_inx = ref_issue.indexer.strip()
        parts = [p.strip() for p in final_indexer.split(",") if p.strip()]
        if ref_inx not in parts:
            final_indexer = f"{ref_inx},{final_indexer}" if final_indexer != "-" else ref_inx

    issue = DbiIssue(
        publication_code=pub_code,
        issue_number=issue_num,
        issue_code=issue_code,
        issue_date=issdate,
        indexer=final_indexer,
        pages=total_pages,
        price=price,
        comment=issue_comment
    )

    # 2. Add Cover Entry
    # Couverture (xe11) : lettre de l'éditeur + « C » + code du numéro (FC JM 3880-81).
    cover_entry_code = f"{issue_code}a"
    # Couverture (xe11) : ne jamais inventer un code (ex: IC DBN  49) s'il n'existe pas dans Inducks.
    cover_cand = ""
    ref_cover_hero = ""
    ref_cover_title = ""
    ref_cover_tags = {}
    if ref_issue and ref_issue.entries:
        for ref_e in ref_issue.entries:
            if ref_e.entry_code.endswith("a") or ref_e.layout == "c":
                sc = ref_e.story_code or ""
                # Un code d'histoire Bolderbast ne contient jamais de slash de pays (sauf article Q ou code X)
                if sc and ("/" not in sc or sc.startswith("Q") or sc.startswith("X")):
                    conn = db._get_conn()
                    if conn.execute("SELECT 1 FROM stories WHERE storycode = ?", (sc,)).fetchone():
                        cover_cand = sc
                if ref_e.hero:
                    ref_cover_hero = ref_e.hero
                if ref_e.title:
                    ref_cover_title = ref_e.title
                if ref_e.tags:
                    ref_cover_tags = dict(ref_e.tags)
                break
    if not cover_cand:
        prefix_cand = f"{db.cover_code_prefix(pub_code)} {issue_code}"
        # Ne garder que s'il est formellement répertorié dans les histoires Inducks
        conn = db._get_conn()
        if conn.execute("SELECT 1 FROM stories WHERE storycode = ?", (prefix_cand,)).fetchone():
            cover_cand = prefix_cand
        elif not ref_issue or not ref_issue.entries:
            # Nouveau numéro d'une publication connue (ex: it/TL 3701 -> IC TL 3701)
            cover_cand = prefix_cand
    cover_story_code = cover_cand
    cover_details = db.get_story_details(cover_story_code) if cover_story_code else {"art": "", "hero": ""}
    c_art = cover_details["art"]
    c_hero = ref_cover_hero or cover_details["hero"]
    if not c_hero and short_pub == "TL":
        c_hero = ""
    cover_tags = dict(ref_cover_tags)

    # Titre de couverture si présent (xe11 / xe14)
    cand_album_title = re.sub(r"^\d+[\s\-_]+", "", clean_fn)
    cand_album_title = re.sub(r"\([^)]*\)", "", cand_album_title).replace("_", " ").strip()
    clean_norm = re.sub(r"[\s\-_]", "", clean_fn).lower()
    pub_issue_norm = re.sub(r"[\s\-_/]", "", f"{pub_code}{issue_num}").lower()
    short_issue_norm = re.sub(r"[\s\-_/]", "", f"{short_pub}{issue_num}").lower()
    pub_row = db._get_conn().execute("SELECT title FROM publications WHERE publicationcode = ?", (pub_code,)).fetchone()
    pub_title_norm = re.sub(r"[\s\-_/]", "", (pub_row[0] if pub_row else "")).lower()
    is_technical = (
        clean_norm in (pub_issue_norm, short_issue_norm) or
        bool(pub_title_norm and clean_norm in (pub_title_norm, f"{pub_title_norm}{issue_num}".lower())) or
        bool(re.match(r"^[a-z]{2}[a-z0-9]*\d+$", clean_norm)) or
        (len(cand_album_title.split()) <= 2 and any(clean_norm.startswith(x) for x in ["ukmm", "vndvbh", "iddbn", "frjm"]))
    )
    if is_technical:
        cand_album_title = ""

    issue_ocr_lang = pub_code.split("/")[0].lower()
    set_default_ocr_lang(issue_ocr_lang)
    cover_title = ""
    cover_lines: List[str] = []
    ref_cover_has_entry = False
    if ref_issue and ref_issue.entries:
        for ref_e in ref_issue.entries:
            if ref_e.layout == "c":
                ref_cover_has_entry = True
                if ref_e.title:
                    cover_title = ref_e.title
                break
    if not cover_title and cand_album_title and len(cand_album_title) >= 3:
        cover_title = cand_album_title
    if not cover_title and not ref_cover_has_entry:
        from .metadata_extractor import is_known_publisher, extract_publisher_from_text
        cover_lines = ocr_bytes_region(cover_bytes, max_dim=1200, lang=issue_ocr_lang)
        for cl in reversed(cover_lines):
            cl_clean = cl.strip(" '\"-:,.")
            if is_known_publisher(cl_clean):
                if not issue.publisher:
                    issue.publisher = extract_publisher_from_text(cl_clean) or cl_clean.title()
                continue
            if re.match(r"^(?:N[°o.]?\s*)?\d{1,5}$", cl_clean, re.I):
                continue
            if 4 <= len(cl_clean) <= 40 and 1 <= len(cl_clean.split()) <= 6:
                if not any(kw in cl_clean.upper() for kw in [
                    "DISNEY", "WALT", "EDISI", "NOSTALGIA", "PAGE", "NUMBER", "TOON",
                    "PANINI", "COMICS", "MAGAZINE", "PERIODICO", "SETTIMANALE", "MENSILE"
                ]):
                    cover_title = cl_clean.title()
                    break

    # Detect character appearances (xapp / hero) on the cover when not provided by reference
    if not ref_cover_has_entry and not cover_tags.get("xapp"):
        if not cover_lines:
            cover_lines = ocr_bytes_region(cover_bytes, max_dim=1200, lang=pub_code.split("/")[0].lower())
        if cover_lines:
            from .character_detector import detect_characters_for_story
            c_lang = pub_code.split("/")[0].lower()
            cov_hero, cov_chars = detect_characters_for_story({1: cover_lines}, 1, 1, lang=c_lang, min_count=1, db=db)
            if not c_hero and cov_hero and cov_hero != "--":
                c_hero = cov_hero
            if cov_chars:
                cover_tags["xapp"] = ",".join(cov_chars)
    if not ref_cover_has_entry and cover_bytes:
        try:
            from inducks_dbi.vision import detect_cover_characters
            vis_chars = detect_cover_characters(cover_bytes, min_score=0.55)
            if vis_chars:
                merged_cov = sorted(set(
                    [c.strip() for c in cover_tags.get("xapp", "").split(",") if c.strip()] + list(vis_chars)
                ))
                cover_tags["xapp"] = ",".join(merged_cov)
                if not c_hero and len(vis_chars) == 1:
                    c_hero = vis_chars[0]
        except Exception:
            pass

    from .metadata_extractor import is_known_publisher, extract_publisher_from_text
    if cover_title and is_known_publisher(cover_title):
        if not issue.publisher:
            issue.publisher = extract_publisher_from_text(cover_title) or cover_title
        cover_title = ""

    pub_titles = publication_titles(pub_code)
    if cover_title:
        p_cand = plain(cover_title)
        best_t, best_r = None, 0.0
        for t in pub_titles:
            p_t = plain(t)
            if p_t == p_cand:
                cover_title = t
                best_t = t
                break
            r = difflib.SequenceMatcher(None, p_cand, p_t).ratio()
            if r > best_r:
                best_r = r
                best_t = t
        if best_t and best_r >= 0.78:
            cover_title = best_t
        elif not ref_cover_has_entry and cand_album_title:
            cover_title = cand_album_title
        else:
            # Périodique régulier : pas de faux titre en couverture
            cover_title = ""

    if cover_title:
        cover_title = restore_title(cover_title, pub_code.split("/")[0])
    if not issue.comment and cover_title:
        issue.comment = cover_title

    # Page de début de chaque entrée : les codes d'entrée sont attribués à la fin (style d'index).
    entry_pages: List[int] = []

    def add_entry(entry: DbiEntry, page: int) -> None:
        # Éviter tout doublon d'entrée sur le même code d'entrée ou même page
        if any(e.entry_code == entry.entry_code for e in issue.entries):
            return
        # Accents et casse des titres rendus d'après les titres Inducks de la langue (accents.py).
        entry.title = restore_title(entry.title, pub_code.split("/")[0])
        issue.entries.append(entry)
        entry_pages.append(page)

    cover_entry = DbiEntry(
        entry_code=cover_entry_code,
        story_code=cover_story_code,
        pages=1,
        layout="c",
        art=c_art,
        hero=c_hero,
        title=cover_title,
        tags=cover_tags
    )
    add_entry(cover_entry, 1)

    # 3. Add Fixed Illustrated Pages (p.2) if present in Italian Topolino (hors publicité)
    if short_pub == "TL" and total_pages >= 4:
        p2_bytes = archive.get_page_bytes(1)
        p2_ocr = " ".join(ocr_bytes_region(p2_bytes, max_dim=800)).lower()
        is_p2_ad = any(w in p2_ocr for w in ["calciatori", "pencil tin", "tin speciale", "collezione", "attacca", "calciobalilla", "abbonati", "poster"])
        if not is_p2_ad:
            p2_entry = DbiEntry(
                entry_code=f"{short_pub} {issue_num}p002",
                story_code=f"IC {short_pub} {issue_num}D",
                pages=1,
                layout="i",
                tags={"xref": f"I {short_pub} {issue_num}-1P(illustration),IC {short_pub} {issue_num}(same idea)"}
            )
            add_entry(p2_entry, 2)

    # 4. Check for Page 3 Gag (Silvia Ziche in Topolino)
    if short_pub == "TL" and total_pages >= 3:
        p3_bytes = archive.get_page_bytes(2)
        p3_top = ocr_top_header(p3_bytes)
        top_str = " ".join(p3_top).lower()
        if "che aria tira" in top_str or "aria tira" in top_str:
            gag_code = f"I {short_pub} {issue_num}-00"
            city = "Topolinia" if "topolinia" in top_str else "Paperopoli"
            p3_img = Image.open(io.BytesIO(p3_bytes))
            p3_full_lines = run_ocr_on_pil(p3_img, max_dim=1400, silent=True)
            chars_found = detect_gag_characters(p3_full_lines, city)
            gag_entry = DbiEntry(
                entry_code=f"{short_pub} {issue_num}p003",
                story_code=gag_code,
                pages=1,
                layout="1a",
                plot="SZi",
                writ="SZi",
                title=f"Che aria tira a... {city}",
                tags={"xapp": ",".join(chars_found)}
            )
            add_entry(gag_entry, 3)

    # 5. Scan for Sommaire / Inhalt / Contents across pages 2..10
    # 3. Lecture de chaque page, une seule fois (texte réutilisé pour le sommaire et les débuts
    # d'histoire). Le sommaire ne suffit pas : il omet des histoires (gags, pages d'activités),
    # annonce une page voisine, ou n'existe pas. Un code d'histoire imprimé et reconnu par
    # Inducks (« D2024-125 », « IP-3626-4 ») marque un début d'histoire, annoncé ou non.
    log_progress("[3/5] 📖 Lecture de chaque page...")
    def _ocr_progress(done, total):
        msg = f"\r  \033[90m• Lecture : {done}/{total} pages\033[0m   " if color_enabled() else f"\r  • Lecture : {done}/{total} pages   "
        print(msg, end="", flush=True)

    page_lines: Dict[int, List[str]] = ocr_pages(
        archive_path, list(range(2, total_pages + 1)),
        _ocr_progress, lang=pub_code.split("/")[0].lower())
    print(flush=True)
    coded: Dict[int, dict] = {}
    seen_codes = set()
    for p_num in range(2, total_pages + 1):
        if sys.stdout.isatty():
            msg = f"\r  \033[90m• Page {p_num}/{total_pages} : {len(coded)} histoire(s) à code imprimé\033[0m   " if color_enabled() else f"\r  • Page {p_num}/{total_pages} : {len(coded)} histoire(s) à code imprimé   "
            print(msg, end="", flush=True)
        p_bytes = archive.get_page_bytes(p_num - 1)
        page_img = Image.open(io.BytesIO(p_bytes))
        info = extract_splash_info(p_bytes, p_num, db, lines=page_lines[p_num])
        # Strip ou gag sur une page de jeux : le code imprimé, minuscule, échappe à la lecture
        # de la page entière. Une ligne de crédits Disney sans code reconnu fait relire le bas
        # puis le haut de la page agrandis (H-2023-614 sous les solutions des jeux).
        if not info.get("story_code") and CREDIT_LINE.search(" ".join(page_lines[p_num])):
            w, h = page_img.size
            for box in ((0, int(h * 0.65), w, h), (0, 0, w, int(h * 0.35))):
                band = page_img.crop(box)
                zoom = run_ocr_on_pil(band.resize((band.width * 2, band.height * 2)), max_dim=band.width * 2)
                info = extract_splash_info(p_bytes, p_num, db, lines=page_lines[p_num] + zoom)
                if info.get("story_code"):
                    page_lines[p_num] += zoom
                    break
        # Un code répété sur les pages suivantes (rare) ne recommence pas l'histoire.
        code_key = info.get("story_code") or info.get("printed_code")

        # Un code répété sur les pages suivantes (rare) ne recommence pas l'histoire.
        if code_key and code_key not in seen_codes:
            seen_codes.add(code_key)
            coded[p_num] = info
    print(flush=True)

    # Inspection du colophon / ours pour les crédits de couverture (dessin et coloriste), traduction globale et solutions des jeux
    colophon_game_titles = {}
    colophon_translator = ""
    colophon_pages = list(range(2, min(6, total_pages) + 1)) + list(range(max(2, total_pages - 8), total_pages + 1))
    seen_coloph: set[int] = set()
    for p_coloph in colophon_pages:
        if p_coloph in seen_coloph:
            continue
        seen_coloph.add(p_coloph)
        txt_coloph = " ".join(page_lines.get(p_coloph, []))
        txt_coloph_u = txt_coloph.upper()
        if "COPERTINA" in txt_coloph_u or "COUVERTURE" in txt_coloph_u:
            m_cart = re.search(
                r"(?:COPERTINA|COUVERTURE).*?(?:Disegno|Dessin(?:\s+de\s+couverture)?)\s*:?\s*([A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ.-]+){1,3})",
                txt_coloph, re.I | re.DOTALL,
            )
            if not m_cart:
                m_cart = re.search(r"(?:Disegno|Dessin\s+de\s+couverture)\s*:?\s*([A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+)+)", txt_coloph, re.I)
            if m_cart and not cover_entry.art:
                art_cand = m_cart.group(1).split("\n")[0].strip(" -–:,.")
                col_c, tag_v = resolve_creators(art_cand, db)
                if col_c:
                    cover_entry.art = col_c
                    if tag_v:
                        cover_entry.tags["art"] = tag_v
            m_ccol = re.search(
                r"(?:COPERTINA|COUVERTURE).*?(?:Colore|Couleurs?(?:\s+de\s+couverture)?)\s*:?\s*([A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ.-]+){1,3})",
                txt_coloph, re.I | re.DOTALL,
            )
            if not m_ccol:
                m_ccol = re.search(r"(?:Colore|Couleurs?\s+de\s+couverture)\s*:?\s*([A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+)+)", txt_coloph, re.I)
            if m_ccol and not cover_entry.tags.get("col"):
                col_cand = m_ccol.group(1).split("\n")[0].strip(" -–:,.")
                p_col = db.resolve_person(col_cand)
                c_col = p_col[1] if p_col else col_cand
                if c_col:
                    cover_entry.tags["col"] = c_col

        if not colophon_translator and any(k in txt_coloph_u for k in ("OURS", "RÉDACTION", "REDACTION", "ÉDITEUR", "EDITEUR", "DIRECTEUR", "IMPRIMÉ", "DEPOT LEGAL", "DÉPÔT LÉGAL")):
            m_tr = re.search(
                r"Traductions?\s*:?\s*([A-ZÀ-Ÿ][A-Za-zÀ-ÿ'.-]+(?:\s+[A-ZÀ-Ÿ][A-Za-zÀ-ÿ'.-]+){1,3})",
                txt_coloph,
            )
            if m_tr:
                tr_cand = m_tr.group(1).strip(" -–:,.")
                p_tr = db.resolve_person(tr_cand)
                colophon_translator = p_tr[0] if p_tr else tr_cand

        if "SOLUZIONI GIOCHI" in txt_coloph_u or "SOLUZIONI" in txt_coloph_u:
            for m_sol in re.finditer(r"([A-Za-z0-9\s!'\"-]+?)\s+(?:Pagina|pag\.|p\.)\s*(\d{1,3})", txt_coloph, re.I):
                g_t = m_sol.group(1).strip()
                g_p = int(m_sol.group(2))
                if 2 <= g_p <= total_pages and len(g_t) >= 3 and not any(kw in g_t.upper() for kw in ["REDAZIONE", "CONTRIBUTO", "COLLABORAZIONE", "GFB"]):
                    colophon_game_titles[g_p] = g_t.strip(" -–:,.")

    # Compléter Date et Prix avec l'inspection multi-pages si manquants ou incomplets (ex: symbole seul 'đ')
    price_has_amount = bool(re.search(r"\d", price or ""))
    if not issdate or not price_has_amount:
        extra_date, extra_price = search_metadata_across_pages(archive, total_pages, pub_code, page_lines_dict=page_lines)
        if not issdate and extra_date:
            issdate = extra_date
            issue.issue_date = extra_date
            log_progress(f"[*] 📅 Date résolue par inspection des pages : {issdate}")
        if not price_has_amount and extra_price:
            price = extra_price
            issue.price = extra_price
            log_progress(f"[*] 💰 Prix résolu par inspection des pages : {price}")

    # 4. Sommaire / Table of Contents (TOC) : détection universelle automatique
    log_progress("[4/5] 📑 Recherche automatique du sommaire...")
    from .toc_detector import score_toc_page, parse_toc_texts
    sommario_texts = []
    for p_num in range(2, min(12, total_pages + 1)):
        p_lines = page_lines.get(p_num, [])
        score = score_toc_page(p_lines, p_num, total_pages)
        if score >= 0.7:
            log_progress(f"  [OK] Sommaire localisé sur la page {p_num} (score: {score:.2f})")
            p_bytes = archive.get_page_bytes(p_num - 1)
            page_img = Image.open(io.BytesIO(p_bytes))
            head = " ".join(p_lines[:12]).upper()
            # Si le sommaire présente deux colonnes (ex: Topolino Storie a fumetti + Servizi e rubriche)
            if short_pub == "TL" or ("STORIE" in head and ("SERVIZI" in head or "RUBRICHE" in head)):
                from .toc_detector import split_sommario_two_columns
                left_l, right_l = split_sommario_two_columns(page_img)
                sommario_texts.append((p_num, ["STORIE A FUMETTI"] + right_l))
                sommario_texts.append((p_num, ["SERVIZI E RUBRICHE"] + left_l))
            else:
                sommario_texts.append((p_num, p_lines))
        elif sommario_texts:
            break  # fin des pages de sommaire

    sommario_items: List[ParsedSommarioItem] = parse_toc_texts(sommario_texts) if sommario_texts else []
    if sommario_items:
        stories = sum(1 for it in sommario_items if it.item_type != "other")
        log_progress(f"[*] {len(sommario_items)} rubrique(s) au sommaire, dont {stories} BD.")

    # Segmentation intelligente globale : débuts d'histoires par codes, marqueurs de fin, en-têtes et splash
    cand_album_title = re.sub(r"^\d+[\s\-_]+", "", clean_fn)
    cand_album_title = re.sub(r"\([^)]*\)", "", cand_album_title).replace("_", " ").strip()
    sommario_items = detect_story_boundaries(
        page_lines=page_lines,
        coded=coded,
        sommario_items=sommario_items,
        total_pages=total_pages,
        db=db,
        album_title=cand_album_title,
        get_page_bytes=archive.get_page_bytes,
    )
    sommario_items.sort(key=lambda it: it.start_page)
    log_progress(f"[*] {len(coded)} histoire(s) à code imprimé ; "
                 f"{sum(1 for it in sommario_items if it.item_type == 'story')} BD à indexer.")

    # 6. Détection systématique du crayonné / bozzetto de couverture ("Prima della copertina")
    cover_sketch_p = None
    for p_chk in range(4, min(9, total_pages + 1)):
        p_txt = " ".join(page_lines.get(p_chk, [])).lower()
        if re.search(r"prima\s+della\s+copertina|bozzetto(?:\s+di|\s+della)?\s+copertina|crayonné(?:\s+de\s+(?:la\s+)?)?couverture", p_txt):
            cover_sketch_p = p_chk
            # Extraire l'artiste s'il est mentionné ("Prima della copertina di ANDREA FRECCERO")
            m_art = re.search(r"(?:di|par|by)\s+([A-Za-z\s]+?)(?:$|\n|\s+topolino|\s+disney)", p_txt, re.I)
            sketch_art = c_art
            if m_art:
                cand_name = m_art.group(1).strip()
                res = db.resolve_person(cand_name)
                if res and res[0]:
                    sketch_art = res[0]
                    if not c_art:
                        c_art = sketch_art

            sc_code = cover_story_code or f"{db.cover_code_prefix(pub_code)} {issue_code}"
            sketch_entry = DbiEntry(
                entry_code=f"{issue_code}p{p_chk:03d}",
                story_code=sc_code,
                pages=1,
                layout="i",
                art=sketch_art or "AFr",
                hero=c_hero or ("MM" if short_pub == "TL" else ""),
                title="",
            )
            add_entry(sketch_entry, p_chk)
            log_progress(f"[*] p.{p_chk} : crayonné de couverture détecté ({sc_code}) par {sketch_art or '?'}")
            break

    # 6c. Détection systématique de l'éditorial (page 4 ou 5)
    editorial_p = None
    for p_chk in range(4, min(7, total_pages + 1)):
        p_txt = " ".join(page_lines.get(p_chk, []))
        if re.search(r"\b(?:di\s+Alex\s+Bertani|editoriale|mot\s+du\s+r[ée]dacteur)\b", p_txt, re.I):
            editorial_p = p_chk
            ed_writer = "Alex Bertani"
            m_ed_auth = re.search(r"\bdi\s+([A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+)+)", p_txt)
            if m_ed_auth:
                cand_auth = m_ed_auth.group(1).strip()
                res_auth = db.resolve_person(cand_auth)
                if res_auth:
                    ed_writer = res_auth[1]
            letter = chr(ord('A') + 2) # Qit/TL 3701C
            ed_sc = f"Q{pub_code.split('/')[0]}/{issue_code}{letter}"
            ed_entry = DbiEntry(
                entry_code=f"{issue_code}p{p_chk:03d}",
                story_code=ed_sc,
                pages=1,
                layout="a",
                writ="",
                art="",
                hero="",
                title="",
                tags={"writ": ed_writer}
            )
            add_entry(ed_entry, p_chk)
            log_progress(f"[*] p.{p_chk} : éditorial détecté ({ed_sc}) par {ed_writer}")
            break

    # 7. Process Sommario Stories & Articles using Splash Page Intelligence
    log_progress("[*] 🎨 Analyse des histoires & inspection des pages de splash...")
    lang = language(pub_code.split("/")[0])
    pub_titles = publication_titles(pub_code)
    skipped: List[str] = []
    credited_issue = False  # le numéro imprime des crédits Disney sur ses histoires
    article_letter_idx = 2
    story_seq_idx = 1
    total_items = len(sommario_items)
    locked_until_page = 0

    def reconcile_title(cand: str, p_titles: List[str], a_title: str) -> str:
        if not cand:
            return cand
        p_cand = plain(cand)
        if not p_cand:
            return cand
        best_t, best_r = None, 0.0
        for t in p_titles:
            p_t = plain(t)
            if p_t == p_cand:
                return t
            r = difflib.SequenceMatcher(None, p_cand, p_t).ratio()
            if r > best_r:
                best_r = r
                best_t = t
        if best_t and best_r >= 0.78:
            return best_t
        if a_title:
            p_a = plain(a_title)
            if p_a == p_cand or difflib.SequenceMatcher(None, p_cand, p_a).ratio() >= 0.78:
                return a_title
        return cand

    _PART_RE = re.compile(
        r"\b(?:t[aậ]p|ph[aầ]n|partie|part|teil|parte|episodio|capitolo)\s*(?:n[°o.]?\s*)?(\d+)\b"
        r"|\b(\d+)\s*(?:[eè]me|[eè]|re|st|nd|rd|th|\.)\s*(?:partie|part|teil|parte)\b",
        re.I,
    )
    i = -1
    while i + 1 < len(sommario_items):
        i += 1
        it = sommario_items[i]
        start_p = it.start_page
        if start_p == cover_sketch_p or start_p < locked_until_page or start_p > total_pages or it.item_type == "other":
            continue

        pct = int(((i + 1) / max(1, total_items)) * 100)
        if sys.stdout.isatty():
            msg = f"\r  \033[90m• Analyse histoire {i+1}/{total_items} (p.{start_p:03d})...\033[0m" if color_enabled() else f"\r  • Analyse histoire {i+1}/{total_items} (p.{start_p:03d})..."
            print(msg, end="", flush=True)

        if i + 1 < len(sommario_items):
            next_start = sommario_items[i + 1].start_page
            same_page_next = (next_start == start_p)
            max_end = max(start_p, next_start - 1) if not same_page_next else start_p
        else:
            same_page_next = False
            max_end = min(total_pages, start_p + 29)

        end_p = find_entry_end_page(
            start_page=start_p,
            max_end_page=max_end,
            page_lines=page_lines,
            get_page_bytes=archive.get_page_bytes,
            is_comic=(it.item_type == "story" or start_p in coded),
        )
        item_pages = max(1, end_p - start_p + 1)

        start_img_bytes = archive.get_page_bytes(start_p - 1)
        layout_code, _ = analyze_page_layout(start_img_bytes)

        p_plot, p_writ, p_art, p_ink = "", "", "", ""
        entry_tags = {}
        final_title = it.title
        resolved_storycode = None
        final_layout = "3"

        page_cls = classify_entry_type(
            start_img_bytes,
            ocr_lines=page_lines.get(start_p, []),
            is_cover=False,
            page_num=start_p,
            total_pages=total_pages,
            has_story_code=bool(start_p in coded),
            has_comic_credits=bool(it.writer or it.artist),
            item_pages=item_pages,
        )
        # Un article/jeu/illustration clair (sans code imprimé ni crédits BD) ne doit pas lancer de recherche de titre BD
        if (
            start_p not in coded
            and not (it.writer or it.artist)
            and page_cls.kind in ("article", "game", "illustration", "text")
            and page_cls.confidence >= 0.80
        ):
            is_comic_story = False
            if it.item_type == "story" and page_cls.kind in ("game", "article", "illustration", "text"):
                it.item_type = page_cls.kind
        else:
            is_comic_story = (it.item_type == "story") or (start_p in coded) or (page_cls.kind in ("story", "gag") and page_cls.confidence >= 0.85)
        if is_comic_story:
            page_hero = hero_from_header(page_lines.get(start_p, []), db, lang)
            cand_heroes = {page_hero} if page_hero else set()
            splash_info = coded.get(start_p) or extract_splash_info(start_img_bytes, start_p, db,
                                                                     lines=page_lines.get(start_p))
            has_comic_credits = bool(
                splash_info.get("writ") or splash_info.get("art") or splash_info.get("plot")
                or it.writer or it.artist
            )
            if splash_info.get("story_code"):
                resolved_storycode = splash_info["story_code"]
            elif splash_info.get("printed_code"):
                resolved_storycode = db.find_story_by_printed_code(splash_info["printed_code"], cand_heroes, target_pages=item_pages)

            # Déduction systématique globale pour les codes imprimés universels (Italie, Egmont, Pays-Bas, France)
            pc = (splash_info.get("printed_code") or "").strip()
            if pc:
                norm_pc = re.sub(r"^[1l|!]P\s*[-–]\s*", "IP-", pc)
                m_pc = re.match(r"^IP-(\d+)-(\w+)$", norm_pc)
                if m_pc:
                    norm_pc = f"IP-{m_pc.group(1)}-{m_pc.group(2)}"
                    entry_tags["printedcode"] = norm_pc
                    if not resolved_storycode:
                        resolved_storycode = f"I TL {m_pc.group(1)}-{m_pc.group(2)}"
                else:
                    if not resolved_storycode:
                        resolved_storycode = db.find_story_by_printed_code(pc, cand_heroes, target_pages=item_pages)
                    entry_tags["printedcode"] = pc

            # Recherche intelligente par titre (exact ou approché / préfixe) dans la base Inducks
            skip_title_lookup = (
                not pc
                and not has_comic_credits
                and (
                    _GENERIC_SECTION_TITLE.match((final_title or "").strip())
                    or (start_p <= 3 and len((final_title or "").split()) <= 1)
                )
            )
            if not resolved_storycode and final_title and not skip_title_lookup:
                t_cand = restore_title(final_title, lang) or final_title
                t_res = (
                    db.find_story_by_title(t_cand, heroes=cand_heroes, target_pages=item_pages, pub_code=pub_code)
                    or db.find_story_by_title(final_title, heroes=cand_heroes, target_pages=item_pages, pub_code=pub_code)
                )
                if t_res:
                    resolved_storycode, canon_title = t_res
                    if canon_title:
                        final_title = canon_title
                elif not (start_p <= 3 and not has_comic_credits and len((final_title or "").split()) <= 1):
                    conn = db._get_conn()
                    cover_excl = (
                        "storycode NOT LIKE 'X%' AND storycode NOT LIKE 'Q%' "
                        "AND storycode NOT LIKE 'FC %' AND storycode NOT LIKE 'IC %' "
                        "AND storycode NOT LIKE 'BC %' AND storycode NOT LIKE 'GC %' AND storycode NOT LIKE 'RC %'"
                    )
                    t_matches = conn.execute(f"SELECT storycode FROM stories WHERE title = ? AND {cover_excl} LIMIT 2", (final_title,)).fetchall()
                    if len(t_matches) == 1:
                        resolved_storycode = t_matches[0][0]
                    elif not t_matches:
                        t_matches = conn.execute(f"SELECT storycode FROM stories WHERE title LIKE ? AND {cover_excl} LIMIT 2", (f"%{final_title}%",)).fetchall()
                        if len(t_matches) == 1:
                            resolved_storycode = t_matches[0][0]

                    # Recherche d'un titre original anglais dans les dialogues / sous-titres (éditions bilingues)
                    if not resolved_storycode and cand_heroes:
                        for word in re.findall(r"\b[A-Za-z]{4,20}\b", " ".join(page_lines.get(start_p, [])[:15])):
                            w_matches = conn.execute("""
                                SELECT DISTINCT s.storycode, s.title FROM stories s 
                                JOIN storyversions sv ON sv.storycode = s.storycode 
                                WHERE LOWER(s.title) = LOWER(?) AND sv.appsummary LIKE ?
                                LIMIT 2
                            """, (word, f"%,{page_hero},%")).fetchall()
                            if len(w_matches) == 1:
                                resolved_storycode = w_matches[0][0]
                                break

            # Repli multi-critères : auteur + nombre de pages + publication d'origine + titre sans espaces
            if not resolved_storycode:
                meta_res = db.find_story_by_metadata(
                    title=final_title or "",
                    writ_code=splash_info.get("writ", ""),
                    art_code=splash_info.get("art", ""),
                    target_pages=item_pages,
                    page_text=" ".join(page_lines.get(start_p, [])),
                    heroes=cand_heroes,
                )
                if meta_res:
                    resolved_storycode, canon_title = meta_res
                    if canon_title:
                        final_title = canon_title

            # Reclassement automatique Histoire vs Article si aucun code/auteur BD n'est trouvé
            from .toc_detector import ARTICLE_TITLE_RE
            if (
                not resolved_storycode
                and not pc
                and not has_comic_credits
                and (
                    layout_code in ("", "1", "a")
                    or ARTICLE_TITLE_RE.search(final_title or "")
                    or _NON_DISNEY_ARTICLE_KW.search(final_title or "")
                )
            ):
                is_comic_story = False

        if is_comic_story:

            # Rapprochement avec la référence officielle Inducks si elle contient cette histoire
            matched_by_ref = False
            if ref_issue:
                top_text_head = " ".join(page_lines.get(start_p, [])[:15]).lower()
                for ref_e in ref_issue.entries:
                    if not ref_e.story_code:
                        continue
                    # 1. Correspondance exacte du code d'histoire (ex: "I TL 3704-1" == "I TL 3704-1")
                    if resolved_storycode and ref_e.story_code == resolved_storycode:
                        if ref_e.title:
                            final_title = ref_e.title
                        matched_by_ref = True
                        break
                    # 2. Séries à épisodes / multi-parties (ex: "I TL 3701-1P" pour Terravento)
                    if (resolved_storycode and resolved_storycode.endswith("P") and ref_e.story_code.endswith("P")
                            and ref_e.story_code.split("-")[0].strip() == resolved_storycode.split("-")[0].strip()):
                        resolved_storycode = ref_e.story_code
                        if ref_e.title:
                            final_title = ref_e.title
                        matched_by_ref = True
                        break
                    # 3. Correspondance par titre exact
                    if ref_e.title and final_title:
                        ref_t_plain = plain(ref_e.title).strip().lower()
                        fin_t_plain = plain(final_title).strip().lower()
                        if ref_t_plain and (ref_t_plain == fin_t_plain or ref_t_plain in fin_t_plain or fin_t_plain in ref_t_plain):
                            if not resolved_storycode or is_reprint:
                                resolved_storycode = ref_e.story_code
                            final_title = ref_e.title
                            matched_by_ref = True
                            break

            # printedcode (xe22) : seulement s'il diffère du code Inducks (ex: IP- au lieu de I TL, espace en moins)
            # ou si l'histoire n'a pas pu être résolue sur Inducks.
            if splash_info.get("printed_code"):
                entry_tags["printedcode"] = splash_info["printed_code"]
            if resolved_storycode and entry_tags.get("printedcode"):
                if entry_tags["printedcode"].strip() == " ".join(resolved_storycode.split()):
                    entry_tags.pop("printedcode", None)

            if not matched_by_ref:
                sommario_title = (it.title or "").strip()
                if sommario_title and len(sommario_title) >= 3 and not is_technical:
                    clean_s_title = restore_title(sommario_title, lang) or sommario_title
                    from .series_detector import split_series_and_title
                    ser_name, rest_title = split_series_and_title(clean_s_title, country=pub_code.split("/")[0])
                    if ser_name:
                        entry_tags["ser"] = ser_name
                        final_title = rest_title
                    elif clean_s_title.upper().startswith("TERRAVENTO"):
                        final_title = "Terravento seconda stagione" if ("SECONDA" in clean_s_title.upper() or "STAGIONE" in clean_s_title.upper() or start_p >= 120) else "Terravento"
                    else:
                        final_title = clean_s_title
                elif splash_info.get("title"):
                    final_title = splash_info["title"]
                else:
                    final_title = known_title(page_lines.get(start_p, []), pub_titles) or final_title

            # Réconcilier avec les graphies officielles et restaurer les diacritiques complets
            final_title = reconcile_title(final_title, pub_titles, cand_album_title if start_p in (2, 3) else "")

            if final_title:
                ct = final_title.strip()
                if len(ct) > 60 or len(ct.split()) > 8 or any(len(w) > 25 for w in ct.split()):
                    final_title = ""

            p_plot = splash_info.get("plot", "")
            p_writ = splash_info.get("writ", "")
            p_art  = splash_info.get("art", "")
            for tk, tv in splash_info.get("tags", {}).items():
                if tk in ("art", "writ", "plot") and re.search(r"\b(?:via|thatguy|scan)\b", str(tv), re.I):
                    continue
                entry_tags[tk] = tv

            # Histoire non identifiée : code laissé vide (xe11 : « the storycode field can be
            # entirely empty »), jamais inventé (« I JM 3880-81-4 » désignerait une histoire
            # italienne qui n'existe pas).
            resolved_storycode = resolved_storycode or ""
            story_seq_idx += 1

            # Si le titre est vide alors que le code Inducks est connu (ex: H 90016 détecté par code imprimé),
            # retrouver le titre exact imprimé sur la splash via entry_titles Inducks
            if resolved_storycode and not final_title:
                conn = db._get_conn()
                et_rows = conn.execute("SELECT DISTINCT title FROM entry_titles WHERE storycode = ?", (resolved_storycode,)).fetchall()
                splash_spaceless = re.sub(r"[^a-z0-9]", "", plain(" ".join(page_lines.get(start_p, [])[:15])).lower())
                best_et = ""
                for (et_cand,) in et_rows:
                    if not et_cand:
                        continue
                    et_sl = re.sub(r"[^a-z0-9]", "", plain(et_cand).lower())
                    if len(et_sl) >= 5 and et_sl in splash_spaceless:
                        if len(et_cand) > len(best_et):
                            best_et = et_cand
                if best_et:
                    final_title = best_et
                elif splash_info.get("title"):
                    final_title = splash_info["title"]
                else:
                    row_st = conn.execute("SELECT title FROM stories WHERE storycode = ?", (resolved_storycode,)).fetchone()
                    if row_st and row_st[0]:
                        final_title = row_st[0]

            # Crédits imprimés en petit, souvent à la verticale le long d'une case ou en pied de page :
            # on inspecte d'abord le texte déjà lu, puis des crops haute résolution des 4 marges
            # (gauche/droite tournés -90°/+90°, haut/bas droits), sur start_p, puis end_p, puis start_p + 1.
            def _extract_credits_on_page(img_pil: Image.Image, lines_list: list[str]) -> dict:
                c = parse_credits(lines_list)
                if c:
                    return c
                w_px, h_px = img_pil.size
                if w_px < 100 or h_px < 100:
                    return {}
                crops = [
                    img_pil.crop((0, int(h_px * 0.82), w_px, h_px)),                          # bas (pied de page)
                    img_pil.crop((0, 0, int(w_px * 0.20), h_px)).rotate(-90, expand=True),    # marge gauche (-90)
                    img_pil.crop((0, 0, int(w_px * 0.20), h_px)).rotate(90, expand=True),     # marge gauche (+90)
                    img_pil.crop((int(w_px * 0.80), 0, w_px, h_px)).rotate(-90, expand=True), # marge droite (-90)
                    img_pil.crop((int(w_px * 0.80), 0, w_px, h_px)).rotate(90, expand=True),  # marge droite (+90)
                    img_pil.crop((0, 0, w_px, int(h_px * 0.14))),                             # haut (en-tête)
                ]
                for crop_img in crops:
                    c = parse_credits(run_ocr_on_pil(crop_img, max_dim=2400, lang=c_lang, silent=True))
                    if c:
                        return c
                return {}

            c_lang = pub_code.split("/")[0].lower()
            story_end_p = min(total_pages, start_p + item_pages - 1)
            start_img = Image.open(io.BytesIO(start_img_bytes))
            credits = _extract_credits_on_page(start_img, page_lines.get(start_p, []))
            if not credits and story_end_p > start_p:
                end_img = Image.open(io.BytesIO(archive.get_page_bytes(story_end_p - 1)))
                credits = _extract_credits_on_page(end_img, page_lines.get(story_end_p, []))
            if not credits and start_p + 1 < story_end_p:
                next_img = Image.open(io.BytesIO(archive.get_page_bytes(start_p)))
                credits = _extract_credits_on_page(next_img, page_lines.get(start_p + 1, []))
            credited_issue = credited_issue or bool(credits)
            for name in credits.get("trans", [])[:1]:
                cleaned_tr = re.sub(r"^(?:uct[il]on|duct[il]on|tion)\s*[:\-]?\s*", "", name, flags=re.I).strip(" -–:,.")
                if not cleaned_tr:
                    continue
                person = db.resolve_person(cleaned_tr)
                if not entry_tags.get("trans"):
                    entry_tags["trans"] = person[0] if person else cleaned_tr
            if entry_tags.get("trans"):
                cleaned_tr = re.sub(r"^(?:uct[il]on|duct[il]on|tion)\s*[:\-]?\s*", "", str(entry_tags["trans"]), flags=re.I).strip(" -–:,.")
                entry_tags["trans"] = cleaned_tr
                p_tr = db.resolve_person(cleaned_tr)
                if p_tr:
                    entry_tags["trans"] = p_tr[0]
            elif colophon_translator and pub_code.startswith("fr/"):
                entry_tags["trans"] = colophon_translator

            details = db.get_story_details(resolved_storycode, target_pages=item_pages, title=final_title) if resolved_storycode else {
                "hero": "", "xapp": "", "pages": 0, "rowsperpage": 0, "brokpg": "", "storycode": ""}
            if resolved_storycode and details.get("storycode") and details["storycode"] != resolved_storycode:
                resolved_storycode = details["storycode"]

            # Détection automatique d'une histoire coupée en plusieurs parties dans le même numéro
            # (ex: "PARTIE 1" / "PARTIE 2" ou item_pages > story_total_pages avec pages intermédiaires)
            m_sp = _PART_RE.search(" ".join(page_lines.get(start_p, [])))
            detected_part_num = it.part or (int(m_sp.group(1) or m_sp.group(2)) if m_sp else None)
            story_total_pages = (details.get("original_pages") or details.get("pages", 0)) if resolved_storycode else 0
            if item_pages > 1 and ((detected_part_num is not None) or (story_total_pages > 0 and item_pages > story_total_pages)):
                orig_end_p = start_p + item_pages
                existing_starts = {x.start_page for x in sommario_items}
                for p_chk in range(start_p + 1, orig_end_p):
                    chk_txt = " ".join(page_lines.get(p_chk, []))
                    m_np = _PART_RE.search(chk_txt)
                    np_num = int(m_np.group(1) or m_np.group(2)) if m_np else None
                    if np_num and np_num > (detected_part_num or 1):
                        item_pages = p_chk - start_p
                        if p_chk not in existing_starts:
                            sommario_items.insert(i + 1, ParsedSommarioItem(
                                start_page=p_chk,
                                title=final_title or it.title,
                                item_type="story",
                                part=np_num,
                            ))
                            if resolved_storycode:
                                coded.setdefault(p_chk, {"story_code": resolved_storycode, "title": final_title or it.title})
                        break
                    # Ne jamais couper une histoire connue au milieu de son nombre officiel de pages
                    # juste parce qu'une planche intérieure contient une grande case ('1' / '').
                    if detected_part_num is None and story_total_pages > 0 and (p_chk - start_p) < story_total_pages:
                        continue
                    chk_layout, _ = analyze_page_layout(archive.get_page_bytes(p_chk - 1))
                    if chk_layout in ("", "1", "a", "g") and not (
                        story_total_pages and (p_chk - start_p) < min(2, story_total_pages)
                    ):
                        item_pages = p_chk - start_p
                        inserted: list[ParsedSommarioItem] = []
                        p_res = p_chk
                        while p_res < orig_end_p:
                            if p_res in existing_starts:
                                break
                            r_txt = " ".join(page_lines.get(p_res, []))
                            r_mp = _PART_RE.search(r_txt)
                            r_layout, _ = analyze_page_layout(archive.get_page_bytes(p_res - 1))
                            if r_mp or r_layout in ("2", "3", "4", "5", "s"):
                                next_part = int(r_mp.group(1) or r_mp.group(2)) if r_mp else ((detected_part_num or 1) + 1)
                                inserted.append(ParsedSommarioItem(
                                    start_page=p_res,
                                    title=final_title or it.title,
                                    item_type="story",
                                    part=next_part if story_total_pages != 1 else None,
                                ))
                                if resolved_storycode and story_total_pages != 1:
                                    coded.setdefault(p_res, {"story_code": resolved_storycode, "title": final_title or it.title})
                                break
                            if not EXCLUDED_PAGE_PATTERNS.search(r_txt):
                                is_game_pg = bool(re.search(r"\b(?:jeux?|quiz|[eé]nigme|giochi|r[äa]tsel)\b", r_txt, re.I))
                                inserted.append(ParsedSommarioItem(
                                    start_page=p_res,
                                    title="",
                                    item_type="game" if is_game_pg else "article",
                                ))
                            p_res += 1
                        for off, new_it in enumerate(inserted):
                            sommario_items.insert(i + 1 + off, new_it)
                        break

            # Détection des réimpressions déjà répertoriées dans Inducks (ex: XPW TAE 5, D 2010-115)
            is_reprint = False
            if resolved_storycode:
                conn = db._get_conn()
                story_in_db = conn.execute("SELECT 1 FROM stories WHERE storycode = ?", (resolved_storycode,)).fetchone()
                issue_prefix_tl = f"I TL {issue_num}"
                is_this_issue_story = resolved_storycode.startswith(f"I {short_pub} {issue_num}") or resolved_storycode.startswith(issue_prefix_tl) or resolved_storycode.startswith(f"IC {short_pub} {issue_num}")
                if story_in_db and not is_this_issue_story:
                    is_reprint = True

            if not resolved_storycode:
                for role in ("plot", "writ", "art", "ink"):
                    raw_names = credits.get(role, [])
                    if not raw_names:
                        continue
                    codes: list[str] = []
                    fulls: list[str] = []
                    for nm in raw_names:
                        p_res = db.resolve_person(nm)
                        if p_res and len(p_res[0]) <= 4 and p_res[0] != p_res[1] and not p_res[0].isdigit():
                            codes.append(p_res[0])
                        else:
                            fulls.append(p_res[1] if p_res else nm)
                    if codes and not fulls:
                        if role == "plot" and not p_plot:
                            p_plot = ",".join(codes)
                        elif role == "writ" and not p_writ:
                            p_writ = ",".join(codes)
                        elif role == "art" and not p_art:
                            p_art = ",".join(codes)
                        elif role == "ink" and not p_ink:
                            p_ink = ",".join(codes)
                    elif codes or fulls:
                        val = ",".join(codes + fulls)
                        if role == "plot" and not p_plot:
                            p_plot = "->"
                            entry_tags.setdefault("plot", val)
                        elif role == "writ" and not p_writ:
                            p_writ = "->"
                            entry_tags.setdefault("writ", val)
                        elif role == "art" and not p_art:
                            p_art = "->"
                            entry_tags.setdefault("art", val)
                        elif role == "ink" and not p_ink:
                            p_ink = "->"
                            entry_tags.setdefault("ink", val)

            if is_reprint:
                # Réimpression déjà indexée dans Inducks : pas besoin de répéter auteurs ni xapp
                p_plot, p_writ, p_art, p_ink = "", "", "", ""
                entry_tags.pop("writ", None)
                entry_tags.pop("art", None)
                entry_tags.pop("ink", None)
                entry_tags.pop("plot", None)
                entry_tags.pop("xapp", None)
            else:
                # Enrichir avec les crédits du sommaire (scénariste, dessinateur, coloriste, épisode)
                if it.writer:
                    w_col, w_tag = resolve_creators(it.writer, db)
                    p_writ = w_col
                    if w_tag:
                        entry_tags["writ"] = w_tag
                    else:
                        entry_tags.pop("writ", None)
                if it.artist:
                    a_col, a_tag = resolve_creators(it.artist, db)
                    p_art = a_col
                    if a_tag:
                        entry_tags["art"] = a_tag
                    else:
                        entry_tags.pop("art", None)
                if it.color and not entry_tags.get("col"):
                    c_clean = re.sub(r"\s*\([^)]*(?:comics|studio|color|gfb|arancia)[^)]*\)?", "", it.color, flags=re.I).strip()
                    c_res = db.resolve_person(c_clean)
                    entry_tags["col"] = c_res[1] if c_res else c_clean
            if it.part and "part" not in entry_tags:
                entry_tags["part"] = str(it.part)

            # Auto-generate story description only when explicitly enabled (--auto-desc)
            if auto_desc and not entry_tags.get("desc") and is_comic_story and final_title:
                from .story_describer import generate_story_description
                end_p = min(total_pages, start_p + item_pages - 1)
                d_en, d_it = generate_story_description(
                    title=final_title,
                    hero=entry_hero if 'entry_hero' in locals() else "",
                    characters=sorted(cand_heroes or []),
                    page_lines=page_lines,
                    start_page=start_p,
                    end_page=end_p,
                    lang=lang,
                )
                if d_en:
                    entry_tags["desc"] = d_en
                if d_it and pub_code.startswith("it/"):
                    entry_tags["desc-it"] = d_it

            # Ne pas émettre [plot:...] redondant quand identique au scénariste
            if entry_tags.get("plot") and entry_tags.get("plot") == entry_tags.get("writ"):
                del entry_tags["plot"]
                p_plot = ""

            # Nettoyer les reliquats OCR éventuels dans le titre
            if final_title:
                final_title = re.sub(r"\b(?:UBRICHE|lino|ione!|es|NA|rade\.)\b", "", final_title, flags=re.I)
                final_title = re.sub(r"\bI(['’])(?=[aeiouyàâäéèêëîïôöùûüœh])", r"l\1", final_title)
                final_title = re.sub(r"\bil\s+(lumin|lustr)", r"il\1", final_title, flags=re.I)
                final_title = re.sub(r"^(?:PICSOU|LE\s+JOURNAL\s+DE\s+MICKEY|TOPOLINO)\s+(?=[A-ZÀ-Ÿ])", "", final_title, flags=re.I)
                if lang == "it" and final_title.isupper():
                    final_title = re.sub(r"\b(PAPERINO|TOPOLINO|PIPPO|PLUTO|ZIO\s+PAPERONE|CICCIO|GAMBADILEGNO)(E|ED)\b", r"\1 \2", final_title)
                    final_title = re.sub(r"\b(E|ED)\s*(L'|L’)", r"\1 \2", final_title)
                    final_title = re.sub(r"\b(LA|IL|LO|I|GLI|LE|DEL|DELLA|DELLO|DEGLI|DELLE|UN|UNA|UNO)(?=[A-ZÀ-Ÿ]{3,})", r"\1 ", final_title)
                    final_title = re.sub(r"\bil\s+(lumin|lustr)", r"il\1", final_title, flags=re.I)
                final_title = re.sub(r"(UTENSILE)(TRADITORE)", r"\1 \2", final_title, flags=re.I)
                final_title = re.sub(r"(MISSIONE)(BRITANNICA)", r"\1 \2", final_title, flags=re.I)
                final_title = re.sub(r"\s+\b(?:da|di|per|in|con|su|tra|fra|e|ed|a)\b\s*$", "", final_title, flags=re.I)
                final_title = re.sub(r"\s+", " ", final_title).strip()
                if final_title.isupper():
                    final_title = final_title.title()
                    final_title = re.sub(r"\b(E|Ed|Di|Del|Della|Dello|Degli|Delle|Il|La|Lo|I|Gli|Le|Un|Una|Uno|In|Con|Per|Su|Tra|Fra)\b",
                                         lambda m: m.group(1).lower() if m.start() > 0 else m.group(1), final_title)

            sample_measure = lambda: story_tiers([archive.get_page_bytes(p - 1) for p in range(start_p, min(total_pages, start_p + min(item_pages, 5)))])

            # Histoire courte en 2 planches coupée avec conclusion en dernière page (ex: 'Xem tiếp bìa sau')
            is_split_back = False
            if details and details.get("pages") == 2 and item_pages == 1:
                if re.search(r"(?:xem\s+ti[eéê]p\s+b[iì]a\s+sau|xem\s*tiep|contin|suite)", " ".join(page_lines.get(start_p, [])), re.I):
                    is_split_back = True

            last_p_bytes = archive.get_page_bytes(min(total_pages - 1, start_p + item_pages - 2)) if item_pages >= 1 else start_img_bytes
            final_layout, final_pages, broken = determine_story_layout(
                details if resolved_storycode else None,
                2 if is_split_back else item_pages,
                sample_measure,
                last_page_bytes=last_p_bytes,
                shared_page=same_page_next,
            )
            if not final_layout and page_cls.kind == "gag" and page_cls.pagel:
                final_layout = page_cls.pagel
            elif not final_layout and layout_code in ("2", "3", "4", "5"):
                final_layout = layout_code
            elif not final_layout and item_pages >= 2:
                # Repli : mesurer les planches intérieures (en évitant la page de splash)
                interior_bytes = [archive.get_page_bytes(p - 1) for p in range(start_p + 1, min(total_pages + 1, start_p + 5))]
                interior_tiers = story_tiers(interior_bytes)
                if interior_tiers in ("2", "3", "4", "5", "s"):
                    final_layout = interior_tiers
            if not resolved_storycode and not final_layout:
                if re.search(r"\b(?:[eé]nigme|jeu|quiz|devinette|mots|grille)\b", final_title or "", re.I):
                    final_layout = "g"
                elif has_comic_credits or pc:
                    final_layout = "4" if item_pages > 1 else "1"

            # Si aucune histoire BD identifiée (pas de code, pas de crédit BD) et mise en page article/jeu -> filtrer non-Disney
            if not resolved_storycode and not pc and not has_comic_credits and final_layout in ("", "1", "a", "g"):
                if not is_disney_article(final_title, page_lines.get(start_p, []), entry_tags, start_p, final_pages, sommario_items):
                    log_progress(f"  [i] Article non-Disney ignoré : p.{start_p:03d} « {final_title} »")
                    continue
                letter = chr(ord('A') + article_letter_idx)
                resolved_storycode = f"Q{pub_code.split('/')[0]}/{issue_code}{letter}"
                article_letter_idx += 1
                final_layout = "g" if final_layout == "g" else "a"
                hero_code = ""
                p_plot = p_writ = p_art = p_ink = ""
                entry_tags = {}
            if resolved_storycode and not final_pages and details["brokpg"]:
                # Strip ou gag de moins d'une page : la page appartient à une autre rubrique
                # (« Prochain numéro ») dont le titre n'est pas le sien.
                final_title = ""

            # Détection des épisodes / parties de serials (Bolderbast xe16 [part:k])
            story_total_pages = details.get("original_pages") or details.get("pages", 0)
            end_page_lines = page_lines.get(start_p + item_pages - 1, [])
            has_continuation = bool(re.search(
                r"(?:xem\s+ti[eéê]p|to\s+be\s+continued|forts[æa]ttes|suite\s+au|continua)",
                " ".join(end_page_lines),
                re.I
            ))
            # Histoires en plusieurs parties dans le même numéro (ex: Part 1 p.2 et Part 2 p.10)
            prev_same_entries = [e for e in issue.entries if e.story_code == resolved_storycode and e.story_code]
            if prev_same_entries and story_total_pages != 1:
                part_num = len(prev_same_entries) + 1
                if "part" not in prev_same_entries[0].tags:
                    prev_same_entries[0].tags["part"] = "1"
                entry_tags["part"] = str(part_num)
            elif not is_split_back and resolved_storycode and (story_total_pages > final_pages or has_continuation or detected_part_num is not None):
                part_num = detected_part_num
                # 1. Détection explicite par OCR sur la page de début (ex: "PARTIE 1", "Parte 3", "Part 2", "Tập 4")
                if not part_num:
                    m_part = _PART_RE.search(" ".join(page_lines.get(start_p, [])))
                    if m_part:
                        part_num = int(m_part.group(1) or m_part.group(2))

                # 2. Résolution intelligente via inducks-dbi (remonte l'historique officiel des numéros de la publication)
                if not part_num and db:
                    part_num = db.resolve_serial_part(pub_code, issue_num, resolved_storycode)

                # 3. Repli si suite textuelle explicite sans numéro retrouvé
                if not part_num and has_continuation:
                    part_num = 1

                if part_num:
                    entry_tags["part"] = str(part_num)

            # Verrouiller les pages de cette histoire pour éviter les fausses coupures internes (ex: p.28, p.30)
            if final_pages > 1 and item_pages > 1:
                locked_until_page = start_p + item_pages

            # Héros (xe12) : celui de la fiche si identifiée, sinon le personnage imprimé en en-tête ou titre.
            page_hero = hero_from_header(page_lines.get(start_p, []), db, lang)
            if not matched_by_ref and resolved_storycode and details.get("hero") and page_hero and details["hero"] != page_hero:
                # Incohérence de héros (ex: code OCR erroné donnant Mike the monster alors que la page a SCAMP)
                resolved_storycode = ""
                hero_code = page_hero
            else:
                hero_code = details["hero"] or page_hero

            if is_reprint:
                hero_code = details["hero"] or page_hero
                p_plot, p_writ, p_art, p_ink = "", "", "", ""
                entry_tags.pop("writ", None)
                entry_tags.pop("art", None)
                entry_tags.pop("ink", None)
                entry_tags.pop("plot", None)
                entry_tags.pop("xapp", None)
            else:
                title_up = f"{final_title or ''} {it.title or ''} {entry_tags.get('ser', '')}".upper()
                if any(k in title_up for k in ["P.D.P.", "P. D. P.", "PAPERON", "ZIO PAPERONE"]):
                    hero_code = "US"
                elif "CICCIO" in title_up:
                    hero_code = "GU"
                elif any(k in title_up for k in ["GAMBADILEGNO", "CAMBADILEGNO"]):
                    hero_code = "PE"
                elif any(k in title_up for k in ["PAPERINO", "PAPERINIK"]):
                    hero_code = "DD"
                elif "PAPEROGA" in title_up:
                    hero_code = "FE"
                elif "PIPPO" in title_up:
                    hero_code = "GO"
                elif "TERRAVENTO" in title_up:
                    hero_code = "--"

                # Détection automatique des apparitions de personnages (xapp) et héros par l'OCR des dialogues
                from .character_detector import detect_characters_for_story
                det_hero, det_xapp = detect_characters_for_story(
                    page_lines, start_p, final_pages,
                    lang=pub_code.split("/")[0],
                    current_hero=hero_code,
                    db=db
                )
                if not hero_code and det_hero:
                    hero_code = det_hero
                if det_xapp and "xapp" not in entry_tags:
                    entry_tags["xapp"] = ",".join(det_xapp)

                # Repli visuel IA (transcript/pipeline/vision DINOv2) si héros ou xapp absents
                if (not hero_code or hero_code == "--" or "xapp" not in entry_tags) and archive:
                    try:
                        vision_root = Path(__file__).resolve().parents[3] / "vision"
                        if not vision_root.exists():
                            vision_root = Path(__file__).resolve().parents[3] / "transcript"
                        if vision_root.exists() and str(vision_root) not in sys.path:
                            sys.path.insert(0, str(vision_root))
                        try:
                            from pipeline.vision.bridge import detect_characters_from_archive_story
                        except ImportError:
                            vision_dir = Path(__file__).resolve().parents[3] / "vision"
                            if vision_dir.exists() and str(vision_dir) not in sys.path:
                                sys.path.append(str(vision_dir))
                            from bridge import detect_characters_from_archive_story
                        v_hero, v_xapp, _ = detect_characters_from_archive_story(
                            archive, start_p, final_pages, current_hero=hero_code if hero_code != "--" else ""
                        )
                        if (not hero_code or hero_code == "--") and v_hero and v_hero != "--":
                            hero_code = v_hero
                        if v_xapp and "xapp" not in entry_tags:
                            entry_tags["xapp"] = ",".join(sorted(v_xapp))
                    except Exception:
                        pass

                # Règle Bolderbast / Dizni #210 : si un héros de titre est défini, il DOIT être listé dans xapp
                if hero_code and hero_code != "--" and "xapp" in entry_tags:
                    curr = [x.strip() for x in entry_tags["xapp"].split(",") if x.strip()]
                    if hero_code not in curr:
                        curr.append(hero_code)
                        curr.sort()
                        entry_tags["xapp"] = ",".join(curr)

        elif it.item_type == "game":
            c_key = pub_code.split("/")[0].lower()
            default_game_title = {
                "fr": "Jeux", "be": "Jeux", "ch": "Jeux", "ca": "Games",
                "it": "Giochi",
                "en": "Games", "us": "Games", "uk": "Games", "au": "Games", "nz": "Games", "ie": "Games", "in": "Games",
                "de": "Rätsel", "at": "Rätsel",
                "es": "Juegos", "ar": "Juegos", "mx": "Juegos", "cl": "Juegos", "co": "Juegos", "pe": "Juegos", "uy": "Juegos", "ve": "Juegos",
                "pt": "Jogos", "br": "Jogos",
                "nl": "Spelletjes",
                "dk": "Opgaver", "se": "Pyssel", "no": "Oppgaver", "fi": "Tehtävät",
                "pl": "Zagadki", "cz": "Hádanky", "hu": "Rejtvények", "ro": "Jocuri",
                "gr": "Παιχνίδια", "ru": "Игры", "id": "Permainan", "vn": "Trò chơi",
            }.get(c_key, "Games")
            generic_game_headers = {"jeu", "jeux", "les jeux", "giochi", "games", "rätsel", "juegos", "jogos", "spelletjes", "quiz"}
            game_title = colophon_game_titles.get(start_p, "")
            if not game_title and it.title and it.title.strip().lower() not in generic_game_headers:
                cand_it = it.title.strip(" -–:,.")
                if 4 <= len(cand_it) <= 70:
                    game_title = cand_it
            if not game_title:
                for gl in page_lines.get(start_p, [])[:8]:
                    gl_clean = gl.strip(" '\"-–:,.")
                    gl_low = gl_clean.lower()
                    if not gl_clean or gl_low in generic_game_headers:
                        continue
                    if re.match(r"^(?:p(?:age)?\.?\s*)?\d{1,3}$", gl_low):
                        continue
                    if any(kw in gl_low for kw in ("©", "disney", "solution", "soluzioni", "journal de mickey", "topolino")):
                        continue
                    if 6 <= len(gl_clean) <= 70 and 2 <= len(gl_clean.split()) <= 12 and not re.search(r"[;]|^\d+[.)]", gl_clean):
                        game_title = restore_title(gl_clean, lang) or gl_clean
                        break
            if not game_title:
                game_title = default_game_title
            if not is_disney_article(game_title, page_lines.get(start_p, []), entry_tags, start_p, 1, sommario_items):
                log_progress(f"  [i] Page jeu/rubrique non-Disney ignorée : p.{start_p:03d} « {game_title} »")
                continue
            prev_e = issue.entries[-1] if issue.entries else None
            prev_p = entry_pages[-1] if entry_pages else None
            if (
                prev_e is not None
                and prev_e.layout == "g"
                and prev_p is not None
                and prev_p + prev_e.pages == start_p
                and prev_e.title == game_title
                and start_p not in colophon_game_titles
            ):
                prev_e.pages += 1
                continue
            final_layout = "g"
            letter = chr(ord('A') + article_letter_idx)
            resolved_storycode = f"Q{pub_code.split('/')[0]}/{issue_code}{letter}"
            article_letter_idx += 1
            hero_code = ""
            final_pages = 1
            final_title = game_title
        else:
            letter = chr(ord('A') + article_letter_idx)
            resolved_storycode = f"Q{pub_code.split('/')[0]}/{issue_code}{letter}"
            article_letter_idx += 1
            if it.item_type == "illustration" or (page_cls.kind == "illustration" and page_cls.confidence >= 0.80):
                final_layout = "i"
            elif it.item_type == "text" or page_cls.kind == "text":
                final_layout = "t"
            else:
                final_layout = "a"
            hero_code = ""
            final_pages = item_pages

            # Trouver le rédacteur de l'article (haut de page ou sommaire)
            art_top_lines = page_lines.get(start_p, [])[:10]
            art_text = " ".join(art_top_lines)
            m_awrit = re.search(r"\bdi\s+([A-Z][a-zà-ÿ]+(?:\s+[A-Z][a-zà-ÿ]+)+)", art_text)
            writer_cand = it.writer or (m_awrit.group(1).strip() if m_awrit else "")
            if writer_cand:
                w_col, w_tag = resolve_creators(writer_cand, db)
                p_writ = w_col
                if w_tag:
                    entry_tags["writ"] = w_tag

            ed_kind = "illustration" if final_layout == "i" else ("text" if final_layout == "t" else "article")
            ok_disney, _ = is_disney_content(
                kind=ed_kind,
                title=final_title,
                page_lines=page_lines.get(start_p, []),
                entry_tags=entry_tags,
            )
            if not ok_disney:
                article_letter_idx = max(0, article_letter_idx - 1)
                log_progress(f"  [i] Contenu éditorial non-Disney ignoré : p.{start_p:03d} « {final_title} »")
                continue

        entry_code = f"{issue_code}p{start_p:03d}"
        entry = DbiEntry(
            entry_code=entry_code,
            story_code=resolved_storycode,
            pages=final_pages,
            layout=final_layout,
            plot=p_plot,
            writ=p_writ,
            art=p_art,
            ink=p_ink,
            hero=hero_code,
            title=final_title,
            tags=entry_tags
        )
        is_comic_story = (it.item_type == "story") or (start_p in coded)
        if is_comic_story:
            entry.broken_pages = broken
            if not resolved_storycode and not credits and not hero_code:
                skipped.append(f"p.{start_p} {final_title or ''}".strip())
                entry.tags["_nodisney"] = "1"
        add_entry(entry, start_p)
        tiers_label = f"[{final_layout} b.]" if final_layout else "[4 b.]"
        title_str = f"« {final_title} »" if final_title else ""
        print("\r" + " " * 50 + "\r", end="")
        status_tag = "[OK]" if resolved_storycode else "[!]"
        st_desc = f"  {status_tag} [{i+1}/{total_items}] p.{start_p:03d} : {resolved_storycode or '?':<14} {final_pages:>2} p. {tiers_label:<7} {title_str}"
        log_progress(st_desc, kind="ok" if resolved_storycode else "warn")

    print(flush=True)

    # 7b. Recherche visuelle d'illustrations réutilisées (< 1 page) sur les pages d'articles et de jeux
    if archive:
        try:
            from .subpage_matcher import match_subpage_in_page
            for entry, page in list(zip(issue.entries, entry_pages)):
                if entry.layout in ("a", "g") or entry.pages == 1:
                    p_txt = " ".join(page_lines.get(page, []))
                    p_img = archive.get_page_image(page) if hasattr(archive, "get_page_image") else None
                    if p_img:
                        sub_matches = match_subpage_in_page(p_img, p_txt, db)
                        for sm in sub_matches:
                            if any(e.story_code == sm["story_code"] for e in issue.entries):
                                continue
                            sub_entry = DbiEntry(
                                entry_code=f"{issue_code}p{page:03d}a",
                                story_code=sm["story_code"],
                                pages=0,
                                layout="i",
                                broken_pages="+",
                                title="",
                                tags={"includedin": f"p{page:03d}"}
                            )
                            add_entry(sub_entry, page)
                            log_progress(f"[*] Illustration réutilisée détectée p.{page} : {sm['story_code']} (score: {sm['score']:.2f})")
        except Exception:
            pass

    # Histoire sans code imprimé (reprise dans un poche, code absent du sommaire) : retrouvée par
    # l'image de sa première page parmi les histoires des numéros qui publient les autres
    # (inducks-dbi), avant d'écarter les BD sans code ni crédit Disney.
    for entry, page in zip(issue.entries, entry_pages):
        if entry.story_code or entry.layout in ("a", "c", "i", "t", "g") or entry.pages < 2:
            continue
        code = image_story_code(db, "page", archive.get_page_bytes(page - 1),
                                [e.story_code for e in issue.entries], f"{pub_code.split('/')[0]}/{issue_code}")
        if code:
            details = db.get_story_details(code, target_pages=entry.pages)
            entry.story_code = code
            entry.layout, entry.pages, entry.broken_pages = determine_story_layout(details, entry.pages, lambda: entry.layout)
            entry.hero = entry.hero or details["hero"]
            entry.tags.pop("_nodisney", None)
            log_progress(f"[*] p.{page} : histoire {code} retrouvée par l'image de sa première page")

    # Filtrage global Disney vs non-Disney (disney_filter.is_disney_content) sur toutes les entrées
    filtered_out: list[str] = []
    kept_global: list[tuple] = []
    for e, p in zip(issue.entries, entry_pages):
        e_kind = (
            "cover" if e.layout == "c"
            else "game" if e.layout == "g"
            else "article" if e.layout in ("a", "t")
            else "illustration" if e.layout in ("i", "f", "L", "P")
            else "gag" if (e.pages <= 1 and e.layout == "1a")
            else "story"
        )
        has_cred = bool(e.plot or e.writ or e.art or e.ink or e.tags.get("plot") or e.tags.get("writ") or e.tags.get("art") or e.tags.get("ink"))
        ok_disney, reason = is_disney_content(
            kind=e_kind,
            title=e.title or "",
            page_lines=page_lines.get(p, []),
            story_code=e.story_code or "",
            printed_code=e.tags.get("printedcode", ""),
            hero=e.hero or "",
            xapp=e.tags.get("xapp", ""),
            has_comic_credits=has_cred,
            entry_tags=e.tags,
            is_credited_issue=credited_issue,
        )
        if not ok_disney and (e.tags.get("_nodisney") or reason in ("known_non_disney_comic", "advertisement_or_promo", "uncredited_comic_in_credited_issue")):
            filtered_out.append(f"p.{p} {e.title or reason}".strip())
        else:
            e.tags.pop("_nodisney", None)
            kept_global.append((e, p))
    if filtered_out:
        issue.entries[:] = [e for e, _ in kept_global]
        entry_pages[:] = [p for _, p in kept_global]
        log_progress(f"[i] Non indexées (filtre global hors Disney) : {', '.join(filtered_out)}")

    # 6b. Détection des articles intercalés dans les pages non couvertes (gap scanner)
    # Articles récurrents (Topoten, curiosités, éditoriaux, vocabulaire) et articles
    # ponctuels détectés par leur crédit auteur et leur mise en page textuelle.
    gap_articles = detect_gap_articles(
        page_lines, issue.entries, entry_pages, total_pages, db,
        pub_code, issue_code, short_pub, article_letter_idx
    )
    for gap_entry, gap_page, gap_letter_idx in gap_articles:
        add_entry(gap_entry, gap_page)
        article_letter_idx = gap_letter_idx
        log_progress(f"  [+] p.{gap_page:03d} : article intercalé détecté — « {gap_entry.title} » ({gap_entry.pages} p.)")

    # 7. Check for Last Page Gag (Topolino 162)
    if short_pub == "TL" and total_pages >= 162:
        last_gag_p = 162
        last_gag_bytes = archive.get_page_bytes(last_gag_p - 1)
        last_splash = extract_splash_info(last_gag_bytes, last_gag_p, db)
        if last_splash.get("story_code") or last_splash.get("printed_code"):
            sc = last_splash.get("story_code") or f"I {short_pub} {issue_num}-01"
            det = db.get_story_details(sc)
            xapp_g = det["xapp"]
            if not xapp_g:
                chars_g = detect_gag_characters(page_lines.get(last_gag_p, []))
                if chars_g:
                    xapp_g = ",".join(chars_g)

            # Détection automatique de la série et du titre du gag
            from .series_detector import detect_series_in_lines, split_series_and_title
            ser_found, ep_cand = detect_series_in_lines(page_lines.get(last_gag_p, []), country="it")
            if not ser_found and last_splash.get("title"):
                ser_found, ep_cand = split_series_and_title(last_splash["title"], country="it")

            gag_title = ep_cand or last_splash.get("title") or ""
            if gag_title and ser_found:
                gag_title = re.sub(re.escape(ser_found) + r"\s*[:\-\s]\s*", "", gag_title, flags=re.I).strip()

            # Si l'entrée existe déjà dans issue.entries (créée par sommaire), la rectifier
            existing_gag = next((e for e in issue.entries if e.entry_code.endswith(f"p{last_gag_p:03d}")), None)
            if existing_gag:
                existing_gag.pages = 1
                if not existing_gag.story_code or existing_gag.story_code.endswith("-?"):
                    existing_gag.story_code = sc
                if not existing_gag.hero or existing_gag.hero == "MM":
                    existing_gag.hero = det["hero"] or ("US" if "deposito" in (ser_found or "").lower() else "")
                if xapp_g and not existing_gag.tags.get("xapp"):
                    existing_gag.tags["xapp"] = xapp_g
                if ser_found and "ser" not in existing_gag.tags:
                    existing_gag.tags["ser"] = ser_found
                if gag_title and (not existing_gag.title or existing_gag.title.lower() == (ser_found or "").lower()):
                    existing_gag.title = gag_title
            else:
                gag_tags = {"xapp": xapp_g} if xapp_g else {}
                if ser_found:
                    gag_tags["ser"] = ser_found
                gag_entry = DbiEntry(
                    entry_code=f"{short_pub} {issue_num}p{last_gag_p:03d}",
                    story_code=sc,
                    pages=1,
                    layout="3",
                    plot=det["plot"] or last_splash.get("plot", ""),
                    writ=det["writ"] or last_splash.get("writ", ""),
                    art=det["art"] or last_splash.get("art", ""),
                    hero=det["hero"] or ("US" if "deposito" in (ser_found or "").lower() else "DD"),
                    title=gag_title,
                    tags=gag_tags
                )
                add_entry(gag_entry, last_gag_p)

    # Titre de la couverture (xe10 : le texte marquant d'une couverture est son titre) : celui de
    # l'histoire qu'elle annonce, retrouvé en logo sur la page de début de l'histoire. Il sert
    # aussi de titre à cette histoire quand seul le sommaire en donnait un (« Mickey »).
    cover_text = " ".join(run_ocr_on_pil(Image.open(io.BytesIO(cover_bytes)), max_dim=1875, lang=issue_ocr_lang))
    best_entry, best_title = None, ""
    for entry, page in zip(issue.entries[1:], entry_pages[1:]):
        found = logo_title(page_lines.get(page, []), cover_text)
        if len(found) > len(best_title):
            best_entry, best_title = entry, found
    if best_entry and not (ref_issue and any(e.layout == "c" and e.title for e in ref_issue.entries)):
        best_title = restore_title(best_title, pub_code.split("/")[0])
        cover_entry.title = best_title
        if len(best_title) > len(best_entry.title):
            best_entry.title = best_title
        log_progress(f"[*] Titre de la couverture : {best_title}")

    # Couverture reprise d'un autre numéro (fréquent en poche : LTB 610a = D 28817) : retrouvée
    # par l'image parmi les couvertures des numéros qui publient les mêmes histoires (inducks-dbi).
    reprint = image_story_code(db, "cover", cover_bytes, [e.story_code for e in issue.entries[1:]],
                               f"{pub_code.split('/')[0]}/{issue_code}")
    if reprint:
        cover_entry.story_code = reprint
        details = db.get_story_details(reprint)
        cover_entry.art, cover_entry.hero = details["art"] or cover_entry.art, details["hero"] or cover_entry.hero

    # Liaison xref automatique Couverture <-> Histoire (Bolderbast xe21 / Inducks) :
    # Si la couverture n'a pas son propre code d'illustration dans Inducks et que son titre correspond à une histoire intérieure
    if cover_entry and not cover_entry.story_code and cover_entry.title:
        c_title_norm = plain(cover_entry.title).strip().lower()
        for e in issue.entries[1:]:
            if e.story_code and e.title:
                e_title_norm = plain(e.title).strip().lower()
                if c_title_norm and (c_title_norm == e_title_norm or c_title_norm in e_title_norm or e_title_norm in c_title_norm):
                    cover_entry.tags["xref"] = f"{e.story_code}(cover)"
                    break

    # Enrichir et compléter avec les données de l'index pré-indexé ou officiel Inducks
    if ref_issue and ref_issue.entries:
        enrich_entries_from_reference(issue, ref_issue, db, entry_pages, pub_code)

    # 8. Codes d'entrée selon le style d'index, entrées dans l'ordre des pages (pour les deux
    # styles, c'est aussi l'ordre ASCII des codes exigé par Bolderbast).
    inducks_pages = inducks_page_count(db, pub_code, issue_num, ref_issue)
    chosen_style = resolve_index_style(index_style, inducks_pages, total_pages)
    if index_style == "auto":
        known = f"{inducks_pages} pages selon Inducks" if inducks_pages else "nombre de pages inconnu d'Inducks"
        log_progress(f"[*] Index des entrées : {'pagination' if chosen_style == 'pagination' else 'lettres'} "
                     f"(archive {total_pages} pages, {known})")
    assign_entry_codes(issue.entries, entry_pages, issue_code, total_pages, chosen_style)

    dim_bar = (STYLES["dim"] + "=" * 55 + RESET) if color_enabled() else "=" * 55
    sub_bar = (STYLES["dim"] + "-" * 55 + RESET) if color_enabled() else "-" * 55
    print(f"\n{dim_bar}", flush=True)
    print(paint_line("  [*] 📄 APERÇU DE L'INDEX .DBI GÉNÉRÉ"), flush=True)
    print(f"{dim_bar}", flush=True)
    print(colorize_dbi(issue.format_dbi().strip()), flush=True)
    print(f"{dim_bar}\n", flush=True)

    # 9. Audit Comparison against Inducks reference if --audit is active
    if mode_audit and ref_issue:
        print(f"\n{dim_bar}", flush=True)
        print(paint_line("  [*] 🔍 AUDIT COMPARATIF vs INDUCKS OFFICIEL"), flush=True)
        print(f"{dim_bar}", flush=True)
        print(paint_line(f"  [i] Publication : {pub_code} #{issue_num}"), flush=True)
        print(paint_line(f"  [i] Pages Scan : {total_pages} | Pages Inducks : {ref_issue.pages}"), flush=True)
        print(paint_line(f"  [i] Entrées Détectées : {len(issue.entries)} | Entrées Officielles : {len(ref_issue.entries)}"), flush=True)
        print(sub_bar, flush=True)
        
        ref_by_code = {e.entry_code: e for e in ref_issue.entries}
        matched = 0
        for e in issue.entries:
            ref_e = ref_by_code.get(e.entry_code)
            if ref_e:
                sc_match = "✓" if ref_e.story_code == e.story_code else "≠"
                log_progress(f"  [{sc_match}] {e.entry_code}: scan={e.story_code} ({e.pages}p) | ref={ref_e.story_code} ({ref_e.pages}p)",
                             kind="ok" if sc_match == "✓" else "warn")
                if sc_match == "✓":
                    matched += 1
            else:
                log_progress(f"  [+] {e.entry_code}: scan={e.story_code} ({e.pages}p) (absent de la référence)", kind="warn")
        score = (matched / max(1, len(issue.entries))) * 100
        print(sub_bar, flush=True)
        match_tag = "[CERTIFIÉ]" if score >= 90 else "[!]"
        log_progress(f"  {match_tag} Taux de concordance des codes d'histoires : {score:.1f}%")
        print(f"{dim_bar}\n", flush=True)

    # 10. Render Outputs
    log_progress("[5/5] ⚙️ Formatage Bolderbast 52 colonnes & DuMILi JSON...")
    dbi_text = issue.format_dbi()
    dumili_json = issue.to_dumili_json()

    if not output_dir:
        output_dir = os.path.dirname(archive_path)

    os.makedirs(output_dir, exist_ok=True)
    clean_pub = pub_code.replace("/", "_")
    base_name = f"{clean_pub}_{issue_num}"
    dbi_path = os.path.join(output_dir, f"{base_name}.dbi")
    json_path = os.path.join(output_dir, f"{base_name}.json")

    with open(dbi_path, "w", encoding="utf-8") as f:
        f.write(dbi_text)

    with open(json_path, "w", encoding="utf-8") as f:
        f.write(dumili_json)

    log_progress(f"\n[SUCCÈS] Fichier Inducks .dbi généré -> {dbi_path}")
    log_progress(f"[SUCCÈS] Payload DuMILi JSON généré -> {json_path}")

    # 11. Export Inédit Stories (.fsb / .dbs)
    from .story_exporter import export_inedits_for_issue
    exported_inedits = export_inedits_for_issue(
        issue=issue,
        pub_code=pub_code,
        issue_num=issue_num,
        db=db,
        output_dir=output_dir,
        issue_date=issue.issue_date or "",
    )
    for exp_path, target_loc in exported_inedits.items():
        log_progress(f"[SUCCÈS] Inédits exportés -> {exp_path} (destination Inducks : {target_loc})")

    archive.close()
    db.close()
    if check:
        run_dizni_check(dbi_path, pub_code.split("/")[0], full_audit=mode_audit)
    return issue, dbi_path, json_path


def image_story_code(db: InducksDb, kind: str, image: bytes, story_codes: List[str], issue: str) -> Optional[str]:
    """Code retrouvé par l'image (inducks-dbi) : ``kind`` « cover » = couverture reprise d'un autre
    numéro, « page » = histoire d'après sa première page. None sans correspondance nette, ou si le
    cache n'a pas les tables d'entrées (relancer build_cache.py)."""
    try:
        from inducks_dbi.covers import find_cover_code, find_story_code
        conn = db.get_official_conn() or db._get_conn()
        query = lambda sql, params=(): conn.execute(sql, params).fetchall()  # noqa: E731
        if not query("SELECT 1 FROM sqlite_master WHERE name = 'inducks_entryurl'"):
            return None
        session = requests.Session()
        session.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        fail_count = 0

        def fetch(url: str) -> Optional[bytes]:
            nonlocal fail_count
            if fail_count >= 2:
                return None
            try:
                r = session.get(url, timeout=3)
                if r.ok and r.headers.get("content-type", "").startswith("image/"):
                    return r.content
                fail_count += 1
                return None
            except Exception:
                fail_count += 1
                return None

        find = find_cover_code if kind == "cover" else find_story_code
        code = find(query, image, [c for c in story_codes if c and c != "?"], fetch,
                    own_issue=issue, log=lambda message: log_progress(message.strip()))
        if code and kind == "cover":
            log_progress(f"[*] Couverture reprise : {code}")
        return code
    except Exception as err:  # réseau, Pillow : rien de trouvé
        log_progress(f"[!] Recherche par l'image impossible : {err}")
        return None


def run_dizni_check(dbi_path: str, country: str, full_audit: bool = False) -> None:
    """Contrôle de l'index par Dizni (SVN Inducks local).
    Par défaut : validation instantanée (< 1s via `dizni -xuc`).
    Si full_audit=True (--audit) : benchmark différentiel sur tout le SVN (~4 min)."""
    import dizni_check
    if full_audit:
        log_progress("\n[*] Audit comparatif complet Dizni (SVN complet, ~4 min)…")
        try:
            dizni_check.report(dizni_check.check_dbi(dbi_path, country), country)
        except (RuntimeError, ValueError, OSError) as err:
            log_progress(f"[!] Contrôle Dizni impossible : {err}")
    else:
        log_progress("\n[*] Contrôle de conformité Dizni (instantané)…")
        try:
            dizni_check.check_single_dbi_fast(dbi_path, country)
        except (RuntimeError, ValueError, OSError) as err:
            log_progress(f"[!] Contrôle Dizni impossible : {err}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate official Inducks .dbi and DuMILi JSON from comic archive.")
    parser.add_argument("archive", help="Path to .cbz, .cbr, or .pdf comic file")
    parser.add_argument("--indexer", default="-", help="Indexer initials (default: -)")
    parser.add_argument("--outdir", default=None, help="Output directory for generated files")
    parser.add_argument("--audit", action="store_true", help="Audit & compare scan extraction against official Inducks reference")
    parser.add_argument("--reference", action="store_true", help="Apply official Inducks reference validated with scan")
    parser.add_argument("--suggest-index", action="store_true",
                        help="Print the entry index the archive calls for (pagination or letters) and exit")
    parser.add_argument("--index", choices=INDEX_STYLES, default="auto",
                        help="Entry index: auto (default: pagination when Inducks gives the archive's page "
                             "count, letters otherwise), pagination (p02/p002) or letters (a, b, c...)")
    parser.add_argument("--no-check", action="store_true",
                        help="Skip the Dizni check of the generated index (local Inducks SVN, ~6 min)")
    parser.add_argument("--auto-desc", action="store_true", default=False,
                        help="Automatically generate Bolderbast story descriptions for unprecedented stories (default: False)")
    args = parser.parse_args()

    if args.suggest_index:
        # Choix par défaut proposé par le menu : nom du fichier et dump seulement (rapide).
        try:
            db = InducksDb()
            archive = LazyArchive(args.archive)
            pub, num, _, _ = parse_cover_metadata(b"", args.archive, db=db, use_ocr=False)
            ref = parse_reference_issue(pub, num)
            print(resolve_index_style("auto", inducks_page_count(db, pub, num, ref), len(archive)))
        except Exception:
            # Numéro non identifié : Inducks ne peut pas confirmer le nombre de pages.
            print("letters")
        sys.exit(0)

    try:
        generate_issue_dbi(
            args.archive,
            indexer_code=args.indexer,
            output_dir=args.outdir,
            mode_audit=args.audit,
            mode_reference=args.reference,
            index_style=args.index,
            check=not args.no_check,
            auto_desc=args.auto_desc
        )
    except (ValueError, FileNotFoundError) as err:
        # Fichier non identifiable ou illisible : un message, pas une trace Python.
        log_progress(f"\n[!] {err}")
        sys.exit(1)
