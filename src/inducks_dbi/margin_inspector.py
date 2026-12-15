import re
from typing import Dict, List, Optional
from .ocr_engine import ocr_bottom_margin


def extract_margin_metadata(image_bytes: bytes) -> Dict[str, any]:
    """
    Extracts printed storycode, author credits, and end markers from bottom margin.
    """
    texts = ocr_bottom_margin(image_bytes)
    result = {
        "printed_code": None,
        "plot": None,
        "writ": None,
        "art": None,
        "is_end": False,
        "raw_texts": texts
    }

    full_text = " ".join(texts)

    # 1. Printed storycode regex patterns
    # IP-3407-1, IP-3407-1P, 1P-3407-1
    code_match = re.search(r"\b([I1]P[-_ ]\d{3,4}[-_ ][0-9A-Za-z]+)\b", full_text, re.IGNORECASE)
    if code_match:
        raw_code = code_match.group(1).upper().replace("_", "-").replace(" ", "-")
        # Normalize leading 1P -> IP
        if raw_code.startswith("1P"):
            raw_code = "IP" + raw_code[2:]
        result["printed_code"] = raw_code

    # Egmont code: D 2010-115, D 2010/115, D-2010-115
    if not result["printed_code"]:
        d_match = re.search(r"\b(D[-_ ]\d{4}[-_/ ]\d+)\b", full_text)
        if d_match:
            d_code = d_match.group(1).replace("_", "-").replace("/", "-")
            if d_code.startswith("D-"):
                d_code = "D " + d_code[2:]
            result["printed_code"] = d_code

    # Italian standard code: I TL 3407-1, I-TL-3407-1
    if not result["printed_code"]:
        itl_match = re.search(r"\b(I[-_ ]TL[-_ ]\d{3,4}[-_ ][0-9A-Za-z]+)\b", full_text, re.IGNORECASE)
        if itl_match:
            result["printed_code"] = itl_match.group(1).upper()

    # 2. Author credits in margin:
    # "Soggetto e sceneggiatura di ... / Disegni di ..."
    writ_match = re.search(r"(?:soggetto\s+e\s+sceneggiatura|testi|sceneggiatura)\s+di\s+([^,.\n]+)", full_text, re.IGNORECASE)
    if writ_match:
        result["writ"] = writ_match.group(1).strip()
        result["plot"] = result["writ"]

    art_match = re.search(r"(?:disegni|chine)\s+di\s+([^,.\n]+)", full_text, re.IGNORECASE)
    if art_match:
        result["art"] = art_match.group(1).strip()

    # 3. End markers: "FINE", "FINE PRIMO EPISODIO"
    if re.search(r"\bFINE\b", full_text, re.IGNORECASE):
        result["is_end"] = True

    return result
