import re
from typing import Dict, Optional, Tuple, List
from PIL import Image
import numpy as np

from .ocr_engine import run_ocr_on_pil
from ..db.inducks_db import InducksDb
from ..accents import packed, plain


def extract_splash_info(image_bytes: bytes, page_num: int, db: InducksDb,
                        lines: Optional[List[str]] = None) -> Dict[str, any]:
    """
    Directly extracts title, printed code, and author signatures from the first page of a story.
    Avoids multi-column contamination from the table of contents.
    """
    import io
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size

    # 1. OCR page at full resolution: printed codes in margins ('D2024-125', 'IP-3626-4')
    # are very small; downscaling to 900px often misses them.
    # ('lines': pre-scanned text passed from the initial pass to avoid re-reading).
    if lines is None:
        lines = run_ocr_on_pil(img, max_dim=max(w, h))
    full_text = " ".join(lines)

    result = {
        "page_num": page_num,
        "title": "",
        "printed_code": "",
        "story_code": "",
        "plot": "",
        "writ": "",
        "art": "",
        "ink": "",
        "hero": "",
        "tags": {}
    }

    # 2. Extract printed code across all international conventions:
    # A) Explicit "Code de l'histoire: D 91249", "Story code:", etc.
    m_exp = re.search(r"(?:code(?:\s+de\s+l'histoire|\s+histoire)?|story\s*code)\s*[:=\-]\s*([A-Za-z0-9\- /]+)", full_text, re.IGNORECASE)
    if m_exp:
        c_cand = m_exp.group(1).strip().split()[0]
        if len(c_cand) >= 3:
            result["printed_code"] = c_cand

    # B) Italian Topolino code: IP-3407-1, 1P-3407-01
    if not result["printed_code"]:
        m_code = re.search(r"\b([I1]P[-_ ]\d{3,4}[-_ ][0-9A-Za-z]+)\b", full_text, re.IGNORECASE)
        if m_code:
            p_code = m_code.group(1).upper().replace("_", "-").replace(" ", "-")
            if p_code.startswith("1P"):
                p_code = "IP" + p_code[2:]
            # Normalize common OCR confusions on Italian code suffixes (digits read as letters)
            m_suf = re.match(r"^(IP-\d+-)(.+)$", p_code)
            if m_suf:
                prefix_c, suffix_c = m_suf.group(1), m_suf.group(2)
                if suffix_c == "Y":
                    suffix_c = "4"
                elif suffix_c == "I":
                    suffix_c = "1"
                elif suffix_c == "O":
                    suffix_c = "0"
                p_code = prefix_c + suffix_c
            result["printed_code"] = p_code

    # C) Egmont / Sanoma yearly codes: D2024-125, D 2024-125, H 2025-073
    if not result["printed_code"]:
        m_y = re.search(r"\b([A-Z]{1,2})[-_ ]?((?:19|20)\d{2})[-_ ](\d{2,3})\b", full_text)
        if m_y:
            result["printed_code"] = f"{m_y.group(1)} {m_y.group(2)}-{m_y.group(3)}"

    # C1b) Egmont sub-agency codes: D/SAN 2016-003, D/SAN2016-003, D/G 2015-001
    if not result["printed_code"]:
        m_ds = re.search(r"\b(D/[A-Z]{1,5})\s*(\d{4}-\d{2,4})\b", full_text, re.IGNORECASE)
        if m_ds:
            cand_ds = f"{m_ds.group(1).upper()} {m_ds.group(2)}"
            result["printed_code"] = cand_ds
            if db and db.find_story_by_printed_code(cand_ds):
                result["story_code"] = db.find_story_by_printed_code(cand_ds)

    # C1c) Short Italian Topolino reprint code: I-536-B -> I TL  536-B
    if not result["printed_code"]:
        m_it_short = re.search(r"\bI[- ](\d{2,4})[- ]([A-Z0-9]{1,3})\b", full_text)
        if m_it_short:
            cand_it = f"I TL {m_it_short.group(1).rjust(4)}-{m_it_short.group(2)}"
            if db and db._get_conn().execute("SELECT 1 FROM stories WHERE storycode = ?", (cand_it,)).fetchone():
                result["story_code"] = cand_it
                result["printed_code"] = m_it_short.group(0)

    # C2) Egmont code: D 2010-115, D 91249, D-11221, D 91308, D96413
    if not result["printed_code"]:
        m_d = re.search(r"\b(D[-_ ]?\d{4,5}(?:[-_/ ]\d+)?)\b", full_text, re.IGNORECASE)
        if m_d:
            val = re.sub(r"^D[-_ ]?", "D ", m_d.group(1).upper().replace("_", "-").replace("/", "-"))
            result["printed_code"] = val
        else:
            # Only consider 0/O if there is a clear dash/space separator and Inducks DB validation
            m_d0 = re.search(r"\b([0O][-_ ]\d{4,5}(?:[-_/ ]\d+)?)\b", full_text)
            if m_d0:
                cand_val = "D " + m_d0.group(1)[1:].strip("-_ ")
                if db and db.find_story_by_printed_code(cand_val):
                    result["printed_code"] = cand_val

    # D) American / Western code: W US 292, W WDC 100, W OS 386
    if not result["printed_code"]:
        m_us = re.search(r"\b(W\s+[A-Z]{2,4}\s+\d+[\-A-Za-z0-9]*)\b", full_text)
        if m_us:
            result["printed_code"] = m_us.group(1)
        else:
            # Western codes with dash or slash: W-BB24, W-MM110, W-WDC 409
            m_w = re.search(r"\b(W[-_ /][A-Za-z0-9]{1,5}(?:[-_/ ]\d+)?)\b", full_text)
            if m_w:
                cand = m_w.group(1).strip()
                if any(c.isdigit() for c in cand) or any(k in cand.upper() for k in ["MM", "BB", "ARIS", "ARH", "BH", "US", "WDC", "DD", "OS", "IIO"]):
                    result["printed_code"] = cand

    # E) Dutch code: H 91234, H96138
    if not result["printed_code"]:
        m_h = re.search(r"\b(H[-_ ]?\d{4,5})\b", full_text)
        if m_h:
            result["printed_code"] = re.sub(r"^H[-_ ]?", "H ", m_h.group(1))

    # F) House production codes ('FJM16022D', 'FJM-2005-D', 'F PM 1234'):
    # Known French Disney house prefixes (FJM/FPM/FMM/FSP/FDM) are kept even if not yet in Inducks.
    if not result["printed_code"]:
        m_f_known = re.search(r"\b(F)[-_ ]?(JM|PM|MM|SP|DM)[-_ ]?(\d{4,5}[A-Z]?)\b", full_text)
        if m_f_known:
            result["printed_code"] = m_f_known.group(0)
            cand_f = f"{m_f_known.group(1)} {m_f_known.group(2)} {m_f_known.group(3)}"
            sc_f = db.find_story_by_printed_code(cand_f) or db.find_story_by_printed_code(m_f_known.group(0))
            if sc_f:
                result["story_code"] = sc_f
        if not result["printed_code"]:
            for m_f in re.finditer(r"\b([A-Z])[-_ ]?([A-Z]{2,4})[-_ ](\d{3,5})(?:[-_ ]?[A-Z])?\b", full_text):
                if db.find_story_by_printed_code(m_f.group(0)):
                    result["printed_code"] = m_f.group(0)
                    break

    # G) Vertical printed codes in margins (e.g. Egmont codes along spine gutter)
    # Vérifié prioritairement sur les débuts potentiels d'histoires
    if not result["printed_code"] and (page_num <= 5 or any(kw in full_text for kw in ["dich", "Ngui", "SCROOGE", "DONALD", "MICKEY", "MIM", "WALT", "DISNEY"])):
        for box, rot in [
            ((0, int(h * 0.15), int(w * 0.09), int(h * 0.60)), -90),
            ((int(w * 0.91), int(h * 0.15), w, int(h * 0.60)), 90)
        ]:
            margin_crop = img.crop(box).rotate(rot, expand=True)
            margin_lines = run_ocr_on_pil(margin_crop, max_dim=max(margin_crop.size))
            for ml in margin_lines:
                m_vert = re.search(r"\b([D0OHI1][-_ ]?\d{4,5}(?:[-_/ ]\d+)?)\b", ml, re.IGNORECASE)
                if m_vert:
                    val = m_vert.group(1).upper().replace("_", "-").replace("/", "-")
                    if val.startswith("0") or val.startswith("O"):
                        val = "D " + val[1:].strip()
                    else:
                        val = re.sub(r"^([DHI])[-_ ]?", r"\1 ", val)
                    result["printed_code"] = val
                    break
            if result["printed_code"]:
                break

    # Resolve storycode from printed code via Inducks
    if result["printed_code"]:
        # Si le code imprimé est incomplet/tronqué (ex: 'D 9341' au lieu de 'D 93414'),
        # ne pas figer une mauvaise version courte à l'aveugle : laisser generator.py le départager avec le nombre de pages réel
        is_truncated = bool(re.match(r"^[d0o]\s*\d{4}$", result["printed_code"], re.I))
        if not is_truncated:
            # Héros annoncés en tête de page (« MICKEY », « DAISY ») : départagent un code mal lu.
            heroes = set()
            for line in lines[:4]:
                if len(line.split()) <= 2 and line.isupper():
                    found = db.resolve_character(line)
                    if found:
                        heroes.add(found[0])
            sc = db.find_story_by_printed_code(result["printed_code"], heroes)
            if sc:
                # Code reconnu : pas de [printedcode:] (xe22, réservé aux codes qui aident à identifier).
                result["story_code"] = sc

    # 3. Extract authors across languages (Italian, French, English, German)
    def clean_author_field(raw_text: str) -> str:
        if not raw_text:
            return ""
        # Cut at next role keyword (even if glued after '-' like 'Pelosi-DessinMattia')
        stop_pattern = re.compile(
            r"(?:\b|[-–—]\s*)(?:"
            r"disegn[io]|dessins?|art|pencils?|zeichnungen|tegning|"
            r"chine|inchiostr\w*|encrage|inks?|"
            r"supervisione(?:\s+colori)?|"
            r"color[ei]?|colours?|colors?|farben|farve|"
            r"lettering|lettere|"
            r"traduzione|traduction|translation|"
            r"soggetto|sceneggiatura|(?:testi|sc[ée]nario|story|text)\s*(?:di|de|by|:)"
            r")",
            re.IGNORECASE
        )
        m = stop_pattern.search(raw_text)
        if m:
            raw_text = raw_text[:m.start()]
        # Cut at magazine provenance / country origin suffixes (Picsou Magazine / French style: '- Italie: Topolino...')
        prov_pattern = re.compile(
            r"\s*[-–—:,]?\s*(?:"
            r"[Il1]talie|[EÉ]tats[- ]Unis|Danemark|Pays[- ]Bas|France|Allemagne|Br[eé]sil|Su[eè]de|Norv[eè]ge|Finlande|Espagne|USA|"
            r"Topolino|Uncle\s+Scrooge|Donald\s+Duck|Walt\s+Disney|©"
            r")\b",
            re.IGNORECASE
        )
        m_prov = prov_pattern.search(raw_text)
        if m_prov:
            raw_text = raw_text[:m_prov.start()]
        # Éliminer les studios et mentions parasites
        raw_text = re.sub(r"\s*\(?(?:arancia\s*studio|gfb\s*comics|sotocolor|studio\s+\w+)\)?", "", raw_text, flags=re.I)
        raw_text = re.sub(r"\s*\([^)]*$", "", raw_text)
        raw_text = re.sub(r"\b(?:contatti|contacts?)\b", "", raw_text, flags=re.I)
        raw_text = re.sub(r"^(?:di|de|by|:)\s*", "", raw_text.strip(), flags=re.I)
        return raw_text.strip(" -–:,.")

    # Writer / Plotter
    m_writ = re.search(
        # Mots entiers suivis de « di / de / by / : » : sans cela « story » ou « art » au milieu
        # d'un mot (« départ », « portraits ») prenait le reste de la bulle pour un auteur.
        r"\b(?:soggetto\s+e\s+sceneggiatura|testi(?:\s+e\s+disegni)?|sceneggiatura|sc[ée]nario(?:\s+(?:et|&)\s+dessins?)?|scenario|texte(?:\s+(?:et|&)\s+dessins?)?|text|story)\s*(?:di|de|by|:)\s*([^\n]{3,65})",
        full_text,
        re.IGNORECASE
    )
    if m_writ:
        w_raw = clean_author_field(m_writ.group(1))
        w_names = [x.strip() for x in re.split(r"\s+(?:et|e|and|und|en|og|&)\s+|,", w_raw) if x.strip()]
        w_codes: List[str] = []
        w_fulls: List[str] = []
        for wn in w_names:
            p_res = db.resolve_person(wn)
            if p_res and len(p_res[0]) <= 4 and p_res[0] != p_res[1] and not p_res[0].isdigit():
                w_codes.append(p_res[0])
            else:
                w_fulls.append(p_res[1] if p_res else wn)
        if w_codes and not w_fulls:
            result["writ"] = ",".join(w_codes)
            result["tags"].pop("writ", None)
        elif w_codes or w_fulls:
            result["writ"] = "->"
            result["tags"]["writ"] = ",".join(w_codes + w_fulls)
        if re.search(r"\bsoggetto\b", m_writ.group(0), re.IGNORECASE):
            if w_codes and not w_fulls:
                result["plot"] = ",".join(w_codes)
                result["tags"].pop("plot", None)
            elif w_codes or w_fulls:
                result["plot"] = "->"
                result["tags"]["plot"] = ",".join(w_codes + w_fulls)
        if re.search(r"(?:dessins?|disegni)\b", m_writ.group(0), re.IGNORECASE):
            if w_codes and not w_fulls:
                result["art"] = ",".join(w_codes)
                result["tags"].pop("art", None)
            elif w_codes or w_fulls:
                result["art"] = "->"
                result["tags"]["art"] = ",".join(w_codes + w_fulls)

    # Artist / Ink
    m_art = re.search(
        r"\b(?:disegni(?:\s+e\s+(?:supervisione\s+colori|chine?|inchiostr\w*|matite))?|chine|dessins?(?:\s+et\s+encrage)?|art|pencils|zeichnungen)\s*(?:di|de|by|:)\s*([^\n]{3,65})",
        full_text,
        re.IGNORECASE
    )
    if m_art:
        a_raw = clean_author_field(m_art.group(1))
        # Ignore online fan-scanlator signatures (e.g. "Ito via ThatGuyWill", "scanlations", etc.)
        if a_raw and not re.search(r"\b(?:via|scan|scans|rip|thatguy|http|\.com|forum)\b", a_raw, re.I):
            a_names = [x.strip() for x in re.split(r"\s+(?:et|e|and|und|en|og|&)\s+|,", a_raw) if x.strip()]
            a_codes: List[str] = []
            a_fulls: List[str] = []
            for an in a_names:
                a_res = db.resolve_person(an)
                if a_res and len(a_res[0]) <= 4 and a_res[0] != a_res[1] and not a_res[0].isdigit():
                    a_codes.append(a_res[0])
                else:
                    a_fulls.append(a_res[1] if a_res else an)
            if a_codes and not a_fulls:
                result["art"] = ",".join(a_codes)
                result["tags"].pop("art", None)
            elif a_codes or a_fulls:
                result["art"] = "->"
                result["tags"]["art"] = ",".join(a_codes + a_fulls)

    # Colorist
    m_col = re.search(
        r"(?<!supervisione\s)\b(?:color[ei]|colours?|colors?)\s*(?:di|de|by|:)\s*([^\n]{3,65})",
        full_text,
        re.IGNORECASE
    )
    if m_col:
        c_name = clean_author_field(m_col.group(1))
        if c_name and not re.search(r"\b(?:via|scan|scans|rip|thatguy|http|\.com|forum)\b", c_name, re.I):
            c_res = db.resolve_person(c_name)
            result["tags"]["col"] = c_res[1] if c_res else c_name

    # 4. Titre imprimé :
    printed_title = ""

    # A) Si traducteur sur la page (ex: Nguoi dich DONG QUYNH, Nguidich VIETDUNG) : la ligne précédente est le titre
    for idx, line in enumerate(lines[:12]):
        if re.search(r"(?:ngu[oò]i\s*d[ií]ch|nguidich|traduction|trad|penerjemah|vertaling)", line, re.I):
            for prev_idx in range(idx - 1, -1, -1):
                prev_line = lines[prev_idx].strip()
                if prev_line and not re.search(r"^\d+\.", prev_line) and len(prev_line) >= 3:
                    cand = prev_line.strip(" '\"-:,.")
                    if 3 <= len(cand) <= 45 and not any(ch in cand for ch in ["!", "?", ";"]):
                        printed_title = cand
                        break
            if printed_title:
                break

    # B) Motif « HÉROS in TITRE » ou « Part Two of TITRE »
    if not printed_title:
        for idx, line in enumerate(lines[:8]):
            m_in = re.match(r"^.+?\s+(?:in|dans|dalam|nel|in\s+der)\s+(.+)$", line.strip(), re.I)
            if m_in:
                t_cand = m_in.group(1).strip(" '\"-:,")
                m_part = re.match(r"^(?:part|partie|teil|parte)\s+(?:one|two|three|four|five|un|deux|trois|\d+)\s+of\s*(.*)$", t_cand, re.I)
                if m_part:
                    rest = m_part.group(1).strip(" '\"-:,")
                    if rest and len(rest) >= 3:
                        printed_title = rest.title()
                    elif idx + 1 < len(lines):
                        nxt_lines = [lines[j].strip() for j in range(idx + 1, min(idx + 4, len(lines)))]
                        nxt_cand = " ".join(l for l in nxt_lines if not re.search(r"^\d+\.|FOR NEW READERS", l, re.I) and len(l) <= 30)
                        if nxt_cand and len(nxt_cand) >= 3:
                            printed_title = nxt_cand.title()
                    break
                elif 3 <= len(t_cand) <= 40 and not any(ch in t_cand for ch in ["!", "?", ";"]):
                    printed_title = t_cand.title()
                    break

    if not printed_title:
        title_parts = []
        in_title = False
        for line in lines[:15]:
            line_clean = line.strip()
            is_candidate = (
                re.search(r"[a-zà-ÿ]{2,}", line_clean)
                and 1 <= len(line_clean.split()) <= 8
                and not re.search(r"\d", line_clean)
                and not re.search(r"\b(?:soggetto|testi|disegni|dessins|scénario|scenario|story|art|tamat|selesai|akhir|tolong|solusi|solution)\b", line_clean, re.I)
            )
            if is_candidate:
                title_parts.append(line_clean)
                in_title = True
            elif in_title:
                # Si petite bulle ou bruit en majuscules entre deux lignes de titre (ex: SALAHVYA DESI!),
                # on continue sur la ligne d'après si elle reprend le titre
                if len(line_clean.split()) <= 3 and not re.search(r"[a-zà-ÿ]", line_clean):
                    continue
                break
        printed_title = " ".join(title_parts).strip()
    # Titre BD réel : max ~42 caractères, max ~6 mots, pas de mots géants issus de bulles collées
    if (len(printed_title) > 42 or len(printed_title.split()) > 6 
        or any(len(w) > 20 for w in printed_title.split())
        or any(ch in printed_title for ch in ["!", "?", ":", ";", "\"", "."])):
        printed_title = ""

    if not printed_title:
        for line in lines[:8]:
            lc = line.strip()
            if (re.search(r"[a-zà-ÿ]{3}", lc) and 2 <= len(lc.split()) <= 6
                and len(lc) <= 40 and not re.search(r"\d", lc)
                and not any(ch in lc for ch in ["!", "?", ":", ";", "\"", "."])
                and not any(len(w) > 20 for w in lc.split())
                and not re.search(r"\b(?:soggetto|testi|disegni|dessins|scénario|scenario|story|art)\b", lc, re.I)):
                printed_title = lc
                break

    # 4b. Titre en majuscules / splash panel (ex: BERBURU MONYETPERIANG / ROBIN HOOD and the BARON of BOTTOMLY)
    if not printed_title:
        # Chercher avant le code imprimé ou parmi les 10 premières lignes
        code_idx = 10
        for idx, l in enumerate(lines[:12]):
            if re.search(r"\b[DH][-_ ]?\d{4,5}\b", l) or re.search(r"\b[A-Z]{1,4}[-_ ]?\d{3,5}\b", l):
                code_idx = idx
                break
        uc_cands = []
        for l in lines[:code_idx]:
            lc = l.strip()
            # Exclure bruits avec ponctuation (?, !, :, ;) et lignes trop courtes ou contenant des chiffres
            if any(ch in lc for ch in ["!", "?", ":", ";", "\"", "."]) or re.search(r"\d", lc):
                continue
            if re.search(r"\b(?:disney|walt|presents?|part\s+two|starts?|today)\b", lc, re.I):
                continue
            if re.match(r"^[A-Za-z\s\'\-]{3,35}$", lc):
                # Corriger collages fréquents OCR (ex: MONYETPERIANG -> MONYET PERIANG)
                lc_clean = re.sub(r"(MONYET)(PERIANG)", r"\1 \2", lc, flags=re.I)
                uc_cands.append(lc_clean)
        if uc_cands:
            cand = " ".join(uc_cands).strip()
            # Titre BD réel : concis, pas des bulles de dialogue ou phrases empilées
            if len(cand) <= 35 and len(cand.split()) <= 5 and not any(len(w) > 18 for w in cand.split()):
                printed_title = cand.title()

    # If story_code is resolved, fetch official title from Inducks
    if result["story_code"]:
        det = db.get_story_details(result["story_code"])
        # Query title from stories table
        conn = db._get_conn()
        cur = conn.cursor()
        cur.execute("SELECT title FROM stories WHERE storycode = ?", (result["story_code"],))
        t_row = cur.fetchone()
        if t_row and t_row[0]:
            # Titre de l'entrée : celui imprimé, dans la langue du numéro (xe10). Jamais le titre
            # d'origine d'Inducks (italien pour I TL 3626-4) ; les apparitions (xapp) viennent de
            # la fiche de l'histoire, inutile de les recopier dans l'index du numéro.
            # Le titre Inducks ne vaut que s'il est imprimé sur la page (même texte, accents et
            # casse mis à part : logo « AIDE MICKEY A RESOUDRE L'ENIGME ») ; sinon il est d'une
            # autre langue ou d'une autre édition.
            page_text = packed(" ".join(lines))
            # (10 lettres au moins : « Énigme » se lit dans n'importe quelle page d'énigme.)
            if not printed_title and len(packed(t_row[0])) >= 10 and packed(t_row[0]) in page_text:
                printed_title = t_row[0]
            result["title"] = printed_title
            result["hero"] = det["hero"]
            trans_name = extract_translator(lines)
            if trans_name:
                result["tags"]["trans"] = trans_name
            return result

    # Pas de code d'histoire deviné d'après quelques mots de la page : « SELECT … WHERE title
    # LIKE '%deux mots%' LIMIT 1 » prenait la première histoire venue (FC JM 2022A pour un gag
    # de Ducobu). Sans code imprimé reconnu, l'entrée garde un code provisoire à vérifier.

    # Pas de titre recomposé des premières lignes de la page : c'étaient des bulles (« L'ÉLÈVE
    # DUCOBU QU'EST-CE QUE… »). Sans titre imprimé lisible, celui du sommaire est gardé.
    result["title"] = printed_title

    # 5. Extract translator if present on splash page
    trans_name = extract_translator(lines)
    if trans_name:
        result["tags"]["trans"] = trans_name

    return result


def extract_translator(lines: List[str]) -> Optional[str]:
    """
    Extracts translator credit across international conventions:
    Vietnamese: 'Ngui dichVAN THANG', 'Nguoi dich DONG QUYNH', 'Nguidich VIETDUNG'
    Indonesian: 'Penerjemah: Bambang', 'Alih Bahasa: ...'
    European: 'Traduction : ...', 'Traduzione: ...', 'Translation: ...', 'Übersetzung: ...'
    """
    for line in lines:
        l_clean = line.strip()

        # Vietnamese: 'Nguoi dich', 'Ngui dich', 'Nguidich', 'Nguoidich'
        m_vn = re.search(r"\b(?:ngu[oò]i\s*d[iì]ch|ngui\s*dich|nguidich|nguoidich|d[iì]ch)\s*[:\-]?\s*([A-Za-zÀ-ỹ\s]+)", l_clean, re.I)
        if m_vn:
            raw = m_vn.group(1).strip()
            # Stop before English speech bubble noise or punctuation
            raw = re.split(r"[.?!:;,\(\)]|\b(?:huh|can't|look|folks)\b", raw, flags=re.I)[0].strip()
            if 2 <= len(raw) <= 30 and not any(ch in raw for ch in ["©", "@"]):
                clean_name = raw.title()
                norm_vn_plain = plain(clean_name).replace(" ", "")
                vn_map = {
                    "dongquynh": "Đông Quỳnh",
                    "vanthang": "Văn Thắng",
                    "vietdung": "Việt Dũng",
                    "trunghai": "Trung Hải",
                    "trunghal": "Trung Hải",
                    "thanhvan": "Thanh Vân",
                    "ngocbich": "Ngọc Bích",
                    "minhtri": "Minh Trí",
                }
                if norm_vn_plain in vn_map:
                    return vn_map[norm_vn_plain]
                return clean_name

        # Indonesian: 'Penerjemah', 'Alih Bahasa'
        m_id = re.search(r"\b(?:penerjemah|alih\s+bahasa|terjemahan)\s*[:\-]?\s*([A-Za-z\s]+)", l_clean, re.I)
        if m_id:
            raw = m_id.group(1).strip()
            raw = re.split(r"[.?!:;,]", raw)[0].strip()
            if 2 <= len(raw) <= 30:
                return raw.title()

        # European: 'Traduction', 'Trad.', 'Traducteur', 'Traduzione', 'Translation', 'Übersetzung'
        m_eu = re.search(
            r"\b(?:traduct[il]on|traduct(?:eur|rice)|trad\.?|traduzione|traducci[oó]n|tradu[cç][aã]o|translation|[uü]bersetzung|vertaling)\s*[:\-]\s*([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'.\-\s]{1,45})",
            l_clean,
            re.I,
        )
        if m_eu:
            raw = m_eu.group(1).strip()
            raw = re.sub(r"^(?:uct[il]on|duct[il]on|tion)\s*[:\-]?\s*", "", raw, flags=re.I)
            raw = re.split(r"[?!;,\n]|(?:\s+[-–—]\s+)|\s+(?:©|disney|sc[ée]nario|dessins?)\b", raw, flags=re.I)[0].strip(" -–:,.")
            if 2 <= len(raw) <= 40 and "disney" not in raw.lower():
                return raw

    return None


# Crédits imprimés en petit le long d'une case ou en marge, souvent à la verticale :
# « © Disney - Scénario : J. Seppälä - Dessin : C. Campanario Pineda - Traduction : M. Pirus ».
CREDIT_ROLES = {
    "writ": r"sc[ée]nar[il]o|sceneggiatura|scenariusz|sc[eé]n[aá][rř]|testi|script|story|text|tekst|manus|forfatter|k[aä]sikirjoitus|yazan|сценарий",
    "plot": r"soggetto|plot|id[ée]e|fabuła",
    "art": r"dessins?|disegni|art|tegning(?:er)?|tegnere?|zeichnungen|piirros|rysunki|kresba|rajz|desen|çizen|рисунок",
    "ink": r"encrage|chine|inchiostr\w*|inks?|tusj|tusch|tusz",
    "col": r"colore?|colori|colours?|colors?|farben|farve|farge|v[äa]ri|kolor",
    "trans": r"traduct[il]on|traduct(?:eur|rice)|trad\.?|traduzione|traducci[oó]n|tradu[cç][aã]o|traducere|translation|[üu]bersetzung|vertaling|overs[æa]ttelse|oversettelse|[öo]vers[äa]ttning|suomennos|tłumaczenie|p[řr]eklad|ford[ií]t[aá]s|çeviri|перевод|ngu[oò]i\s*d[iì]ch|penerjemah",
}
_ROLE = re.compile(
    r"\b(" + "|".join(f"(?P<{k}>{v})" for k, v in CREDIT_ROLES.items()) + r")(?:\b|(?=[A-ZÀ-Ÿ]))\s*(?::|\b(?:di|de|by)\b)?\s*",
    re.I,
)
_EXPLICIT_CREDIT_SEP = re.compile(
    r"\b(?:" + "|".join(CREDIT_ROLES.values()) + r")\b\s*(?::|\b(?:di|de|by)\b)",
    re.I,
)


def parse_credits(lines: List[str]) -> Dict[str, List[str]]:
    """Crédits d'une ligne « © Disney - Scénario … - Dessin … - Traduction … » : noms par rôle
    (writ, plot, art, ink, col, trans), tels qu'imprimés."""
    found: Dict[str, List[str]] = {}
    for idx, line in enumerate(lines):
        if not _ROLE.search(line):
            continue
        marks = list(_ROLE.finditer(line))
        # Éviter les faux positifs dans les bulles de dialogue (« bonne idée ! », « quel art ») :
        # exiger un séparateur explicite (« : », « di/de/by »), ou >= 2 rôles sur la ligne, ou « © / disney ».
        has_context = (
            len(marks) >= 2
            or bool(_EXPLICIT_CREDIT_SEP.search(line))
            or bool(re.search(r"©|disney", line, re.I))
        )
        if not has_context:
            continue
        for n, m in enumerate(marks):
            role = next(k for k, v in m.groupdict().items() if v)
            end = marks[n + 1].start() if n + 1 < len(marks) else len(line)
            names = line[m.end():end].strip(" -–:,.")
            if role == "trans":
                names = re.sub(r"^(?:uct[il]on|duct[il]on|tion)\s*[:\-]?\s*", "", names, flags=re.I).strip(" -–:,.")
            if not names and n == len(marks) - 1 and idx + 1 < len(lines):
                nxt = lines[idx + 1].strip(" -–:,.")
                if nxt and not _ROLE.search(nxt) and len(nxt.split()) <= 5 and not re.search(r"[?!]", nxt):
                    names = nxt
            cleaned_names = [
                x.strip() for x in re.split(r"\s+(?:et|e|and|und|en|og|&)\s+|,", names)
                if x.strip()
                and len(x.strip()) >= 3
                and len(x.strip().split()) <= 5
                and not re.search(r"[?!]|\b(?:via|scan|thatguy|forum|\.com|http|sotocolor|gfb\s*comics)\b", x, re.I)
            ]
            if cleaned_names:
                found.setdefault(role, []).extend(cleaned_names)
    trans = extract_translator(lines)
    if trans and "trans" not in found:
        found["trans"] = [trans]
    return found


def hero_from_header(lines: List[str], db: InducksDb, lang: str) -> str:
    """Héros imprimé avec le titre (xe12) : nom de personnage en tête de page,
    parmi les premières lignes courtes."""
    vn_hero_aliases = {
        "PHUTHUY MIM": "MIM",
        "PHÙ THỦY MIM": "MIM",
        "MIM": "MIM",
        "BAC SCROOGE": "US",
        "BÁC SCROOGE": "US",
        "DONALD": "DD",
        "MICKEY": "MM",
        "SCAMP": "SC",
    }
    for line in lines[:12]:
        cand = line.strip(" '\"-:,")
        if not cand or re.search(r"[?!]", cand):
            continue
        if re.search(r"\b(?:walt\s*disney|disney|panini)\b", cand, re.I):
            continue
        c_upper = cand.upper()
        if lang in ("vi", "vn") and c_upper in vn_hero_aliases:
            return vn_hero_aliases[c_upper]
        if c_upper == "SCAMP":
            return "SC"
        if re.search(r"\b(?:wizards\s+of\s+mickey)\b", cand, re.I):
            return "MM"
        if re.search(r"\b(?:paperenea|paperino|paperinik)\b", cand, re.I):
            return "DD"
        if re.search(r"\b(?:paperoga)\b", cand, re.I):
            return "FE"
        if re.search(r"\b(?:zio\s+paperone|p\.?\s*d\.?\s*p\.?|paperon\s+de'?\s*paperoni)\b", cand, re.I):
            return "US"
        if re.search(r"\b(?:ciccio)\b", cand, re.I):
            return "GU"
        if re.search(r"\b(?:[gc]ambadilegno)\b", cand, re.I):
            return "PE"
        if 1 <= len(cand.split()) <= 6:
            # Check for pattern "HERO in TITLE" e.g. "The Aristokittens in Surprise Party"
            m_in = re.match(r"^(.+?)\s+(?:in|dans|dalam|nel|in\s+der)\s+(.+)$", cand, re.I)
            if m_in:
                code = db.resolve_hero(m_in.group(1).strip(" '\"-"), lang)
                if code:
                    return code
            code = db.resolve_hero(cand, lang)
            if code:
                # Si c'est "TOPOLINO" mais qu'une ligne suivante mentionne un autre personnage comme PAPEROGA, PAPERINO, etc.
                if code == "MM" and any(re.search(r"\b(?:paperoga|paperino|paperon|p\.?\s*d\.?\s*p\.?|ciccio|[gc]ambadilegno|pippo|paperinik)\b", l, re.I) for l in lines[:8]):
                    continue
                return code
    return ""


def known_title(lines: List[str], titles: List[str], head: int = 12) -> str:
    """Titre en logo d'une rubrique récurrente (« AIDE MICKEYARESOUDRE / LENiGME ») : suite de
    lignes du haut de la page qui forme exactement un titre déjà indexé dans la publication,
    rendu avec sa graphie Inducks (« Aide Mickey à résoudre l'énigme »)."""
    by_text = {}
    for t in titles:
        by_text.setdefault(packed(t), t)
    top = lines[:head]
    for i in range(len(top)):
        for j in range(i + 1, min(len(top), i + 6) + 1):
            text = packed(" ".join(top[i:j]))
            if len(text) >= 8 and text in by_text:
                return by_text[text]
    return ""


BRAND_WORDS = ("disney", "walt", "waltdisney", "presente", "presents")


def logo_title(lines: List[str], reference_text: str, head: int = 15) -> str:
    """Titre en logo d'une page de début d'histoire, retrouvé sur un autre texte du numéro
    (la couverture annonce souvent l'histoire principale) : la plus longue suite de lignes
    courtes du haut de la page, marques mises à part (« DiSNEy », « WALT » lu « QALT »),
    dont le texte figure tel quel dans `reference_text`. Vide sinon."""
    import difflib
    ref = packed(reference_text)
    words = [l for l in lines[:head]
             if not any(difflib.SequenceMatcher(None, packed(l), b).ratio() >= 0.7 for b in BRAND_WORDS)
             and len(l.split()) <= 4 and not re.search(r"[?!.,…]$", l.strip())]
    best = ""
    for i in range(len(words)):
        for j in range(i + 2, min(len(words), i + 8) + 1):
            text = " ".join(words[i:j])
            if len(packed(text)) >= 10 and packed(text) in ref and len(packed(text)) > len(packed(best)):
                best = text
    return best

