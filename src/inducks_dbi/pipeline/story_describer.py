"""Story description generator for Inducks index and story databases per Bolderbast rules.

Bolderbast specifications (xh7111 / xh7121 / logdata.txt):
- Default language: English in '[desc:...]' (or localized '[desc-fr:...]', '[desc-it:...]' in DBI).
- FSB format: Italian description in line 4 between 1st and 2nd '/' (<pages>/<desc_it>/<hero>;<chars>).
- Style: Concise premise/plot summary (1-2 sentences), no spoilers, uses Inducks character codes
  (DD, US, MM, HDL, GO, PE...) in English.
- Dizni rule #3481: 'desc:... ignored because the story already has it as a title'
  The description MUST NOT be identical to the story title.
"""
import os
import re
from typing import Dict, List, Optional, Tuple


def _clean_page_lines(lines: List[str]) -> str:
    """Filter out noise, running magazine headers, sound effects, and page numbers."""
    clean = []
    for line in lines:
        l = line.strip()
        if len(l) < 3:
            continue
        # Skip pure page numbers
        if l.isdigit() and len(l) <= 3:
            continue
        # Skip running magazine headers (e.g. TOPOLINO 3704, 3704 TOPOLINO)
        if re.search(r"\b(?:topolino|journal\s+de\s+mickey|mickey\s+parade|picsou\s+magazine)\s*\d{2,5}\b", l, re.I):
            continue
        if re.search(r"\b\d{2,5}\s+(?:topolino|journal\s+de\s+mickey|mickey\s+parade|picsou\s+magazine)\b", l, re.I):
            continue
        clean.append(l)
    return " ".join(clean)


def _call_llm_for_description(
    title: str,
    hero: str,
    characters: List[str],
    story_text: str,
    total_pages: int,
    lang: str = "it",
) -> Optional[Tuple[str, str]]:
    """Query an LLM (OpenAI, Gemini, Ollama, OpenRouter, etc.) if configured in environment."""
    api_key = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("LLM_API_KEY")
    )
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL")

    # If Gemini key is provided without custom base_url, route to Gemini's OpenAI-compatible endpoint
    if api_key and api_key.startswith("AIza") and not base_url:
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"

    if not api_key and not base_url:
        return None

    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=api_key or "no-key",
            base_url=base_url if base_url else None,
            timeout=15.0,
        )

        char_str = ", ".join(characters) if characters else hero
        lang_short = (lang or "en").lower().split("-")[0]
        local_req = (
            f"\n2. In language '{lang_short}' for the '[desc-{lang_short}:...]' tag:\n"
            f"   - Max 15 words describing the core plot.\n"
            if lang_short != "en"
            else ""
        )
        local_fmt = f"\nLOCAL: <{lang_short} description>" if lang_short != "en" else ""
        prompt = f"""You are an expert cataloguer for the Inducks Disney comic bibliography following Bolderbast rules.
Story Title: {title}
Main Characters: {char_str}
Total Pages: {total_pages}
Language: {lang}

Full transcription of the story dialogue and captions across its pages:
{story_text[:6000]}

Generate a concise 1-sentence plot premise description following strict Bolderbast rules:
1. In English for the '[desc:...]' tag:
   - Identify the actual core conflict, mission, invention, or heist taking place in the story.
   - Use standard Inducks character codes (e.g. DD for Donald, US for Scrooge, MM for Mickey, PE for Pete, GU for Gus Goose, GD for Grandma Duck, GO for Goofy, GY for Gyro, RKD for Rockerduck, BRI for Brigitta).
   - Summarize the main premise or inciting incident clearly (do NOT reveal the surprise ending / no spoilers).
   - Never repeat the story title.
   - Max 20 words.{local_req}
Format your response exactly as:
EN: <english description>{local_fmt}"""

        model_name = os.getenv("LLM_MODEL", "gpt-4o-mini" if "openai.com" in (base_url or "") or api_key.startswith("sk-") else "gemini-1.5-flash")
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=150,
        )
        content = resp.choices[0].message.content.strip()

        m_en = re.search(r"EN:\s*(.+)", content)
        m_local = re.search(r"(?:LOCAL|IT):\s*(.+)", content)
        en_desc = m_en.group(1).strip() if m_en else ""
        local_desc = m_local.group(1).strip() if m_local else ""

        # Remove quotes or trailing periods
        en_desc = re.sub(r"^[\"']|[\"'\.]+$", "", en_desc).strip()
        local_desc = re.sub(r"^[\"']|[\"'\.]+$", "", local_desc).strip()

        if en_desc:
            return en_desc, (local_desc if lang_short != "en" else "")
    except Exception:
        pass

    return None


_HEURISTIC_THEMES = (
    (
        (re.compile(r"\b(?:trattore|tractor)\b"), re.compile(r"\b(?:intellettuale|cervello|robot|intellig)\b")),
        "A new intellectual tractor creates chaos on the farm for {hero}",
        "trattore intellettuale alla fattoria",
    ),
    (
        (re.compile(r"\b(?:trattore|fattoria|farm|tractor|campagna|mucca|capra)\b"),),
        "{hero} tests a new machine on the farm",
        "avventura alla fattoria",
    ),
    (
        (re.compile(r"\b(?:utensile|trapano|drill)\b"), re.compile(r"\b(?:furto|rapina|gioiell|polizia|commissario)\b")),
        "A jewellery robbery plan by {hero} is compromised by an abandoned tool",
        "rapina compromessa da un utensile",
    ),
    (
        (re.compile(r"\b(?:ladro|rapina|furto|gioielli|polizia|commissario|scassin)\b"),),
        "A robbery plan involving {hero} runs into unexpected trouble",
        "tentativo di rapina con imprevisto",
    ),
    (
        (re.compile(r"\b(?:sharks|battello|fiume|corsa|gara|nave|barca|river)\b"),),
        "{hero} and competitors take part in a riverboat race",
        "sfida tra battelli fluviali",
    ),
    (
        (re.compile(r"\b(?:macchina\s+del\s+tempo|tempo|medioevo|viaggio|antico|passato)\b"),),
        "{hero} travels back in time",
        "viaggio nel tempo",
    ),
    (
        (re.compile(r"\b(?:fantasma|castello|streg|mostro|haunted|spettro)\b"),),
        "{hero} investigates a mysterious occurrence in a castle",
        "mistero in un castello",
    ),
    (
        (re.compile(r"\b(?:deposito|soldi|monete|bassotti|affari|dollari)\b"),),
        "{hero} protects the money bin against threats",
        "difesa del deposito",
    ),
)


def _heuristic_description(
    title: str,
    hero: str,
    characters: List[str],
    story_text: str,
    lang: str = "it",
) -> Tuple[str, str]:
    """Autonomous offline premise extractor analyzing full story dialogue when no external LLM is available."""
    hero_code = hero.strip().upper() if hero else ""
    if not hero_code and characters:
        from .character_detector import match_character
        langs = tuple(dict.fromkeys([lang.lower().split("-")[0], "en", "it", "fr"]))
        for c in characters:
            _, code = match_character(c, langs)
            if code:
                hero_code = code
                break
    hero_code = hero_code or "DD"

    t_lower = (title + " " + story_text).lower()
    action_en = ""
    action_it = ""
    for patterns, tpl_en, tpl_it in _HEURISTIC_THEMES:
        if all(p.search(t_lower) for p in patterns):
            action_en = tpl_en.format(hero=hero_code)
            action_it = tpl_it
            break

    if not action_en:
        other_chars = [c for c in characters[:2] if c.upper() != hero_code]
        if other_chars:
            action_en = f"{hero_code} in an adventure involving {', '.join(other_chars)}"
            action_it = f"avventura con {', '.join(other_chars)}"
        else:
            action_en = f"Adventure starring {hero_code}"
            action_it = f"avventura di {hero_code}"

    # Ensure description is not identical to title
    if action_en.lower() == title.strip().lower():
        action_en = f"{action_en} adventure"

    lang_short = (lang or "en").lower().split("-")[0]
    return action_en, (action_it if lang_short == "it" else "")


def generate_story_description(
    title: str,
    hero: str,
    characters: List[str],
    page_lines: Dict[int, List[str]],
    start_page: int,
    end_page: int,
    lang: str = "it",
) -> Tuple[str, str]:
    """Generate a Bolderbast-compliant story description (English and localized)
    by analyzing the FULL dialogue and narrative progression across all pages of the story.

    Returns:
        (desc_en, desc_it)
    """
    total_pages = max(1, end_page - start_page + 1)

    # Collect dialogue and captions across ALL pages of the story
    full_story_pages: List[str] = []
    for p in range(start_page, end_page + 1):
        lines = page_lines.get(p, [])
        clean = _clean_page_lines(lines)
        if clean:
            page_rel = p - start_page + 1
            full_story_pages.append(f"[p.{page_rel}] {clean}")

    full_story_text = "\n".join(full_story_pages)

    # 1. Try LLM if configured
    llm_res = _call_llm_for_description(title, hero, characters, full_story_text, total_pages, lang)
    if llm_res:
        return llm_res

    # 2. Heuristic analysis of the full story
    return _heuristic_description(title, hero, characters, full_story_text, lang)
