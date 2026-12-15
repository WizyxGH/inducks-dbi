#!/usr/bin/env python3
"""
Worker persistant (JSONL stdin/stdout) pour le mode Caméra temps réel d'Archiving Helper.
Charge PaddleOCR + InducksDB une seule fois, analyse chaque page capturée à la volée,
sauvegarde les frames JPEG dans un dossier temporaire et renvoie les hitboxes,
le transcript OCR et la ligne d'index .dbi en direct.
"""
import base64
import io
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from .ocr_engine import get_ocr  # noqa: E402
from ..db.inducks_db import InducksDb  # noqa: E402
from .toc_detector import score_toc_page  # noqa: E402
from .character_detector import get_patterns_for_lang  # noqa: E402


STORY_CODE_RE = re.compile(
    r"\b([A-Z]{1,3}\s+(?:TL|TG|PM|JM|SPG|AT|XP|MM|DD|W|D|H|F|S|G|B|Q|ZM|XU|ARC|CP)\s*[A-Z0-9-]{2,14})\b",
    re.IGNORECASE,
)


def _emit(obj: Dict[str, Any]):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _ocr_with_boxes(img: Image.Image, max_dim: int = 1400, lang: str = "it") -> List[Dict[str, Any]]:
    img_rgb = img.convert("RGB")
    w, h = img_rgb.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img_rgb = img_rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    rw, rh = img_rgb.size
    arr = np.array(img_rgb)
    ocr = get_ocr(lang=lang, silent=True)

    items: List[Dict[str, Any]] = []
    if hasattr(ocr, "predict"):
        for pred in ocr.predict(arr):
            if not hasattr(pred, "get"):
                continue
            texts = pred.get("rec_texts", []) or []
            polys = pred.get("dt_polys")
            boxes = pred.get("rec_boxes")
            for idx, raw_txt in enumerate(texts):
                txt = str(raw_txt or "").strip()
                if not txt:
                    continue
                x0 = y0 = x1 = y1 = 0.0
                if boxes is not None and idx < len(boxes):
                    b = boxes[idx]
                    x0, y0, x1, y1 = float(b[0]) / rw, float(b[1]) / rh, float(b[2]) / rw, float(b[3]) / rh
                elif polys is not None and idx < len(polys):
                    pts = polys[idx]
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    x0, y0, x1, y1 = min(xs) / rw, min(ys) / rh, max(xs) / rw, max(ys) / rh
                items.append({
                    "text": txt,
                    "x0": max(0.0, min(1.0, x0)),
                    "y0": max(0.0, min(1.0, y0)),
                    "x1": max(0.0, min(1.0, x1)),
                    "y1": max(0.0, min(1.0, y1)),
                })
    elif hasattr(ocr, "ocr"):
        res = ocr.ocr(arr, cls=False)
        for line in (res[0] if res and res[0] else []):
            if not (isinstance(line, (list, tuple)) and len(line) >= 2 and isinstance(line[1], (list, tuple))):
                continue
            txt = str(line[1][0] or "").strip()
            if not txt:
                continue
            pts = line[0]
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            items.append({
                "text": txt,
                "x0": max(0.0, min(1.0, min(xs) / rw)),
                "y0": max(0.0, min(1.0, min(ys) / rh)),
                "x1": max(0.0, min(1.0, max(xs) / rw)),
                "y1": max(0.0, min(1.0, max(ys) / rh)),
            })
    return items


def _analyze_single_pil(
    img: Image.Image,
    page_num: int,
    lang: str,
    db: Optional[InducksDb],
    session_dir: str,
    x_offset: float = 0.0,
    x_scale: float = 1.0,
    save_page: bool = True,
) -> Dict[str, Any]:
    if save_page:
        out_file = os.path.join(session_dir, f"page_{page_num:04d}.jpg")
        img.convert("RGB").save(out_file, "JPEG", quality=93)

    ocr_items = _ocr_with_boxes(img, max_dim=1400 if save_page else 960, lang=lang)
    lines = [it["text"] for it in ocr_items]
    full_text = " ".join(lines)

    role = "story"
    code = ""
    printedcode = ""
    title = ""
    matched_code_raw = ""
    creators = ""
    pages_count = 0
    rows_per_page = 0
    xapp_chars = ""
    characters: List[str] = []

    if lines:
        try:
            patterns = get_patterns_for_lang(lang, db)
            seen_chars = set()
            for pat, char_code in patterns:
                if pat.search(full_text) and char_code not in seen_chars:
                    seen_chars.add(char_code)
                    characters.append(char_code)
        except Exception:
            pass

    if save_page:
        if page_num == 1:
            role = "cover"
        elif score_toc_page(lines, page_num, max(page_num, 50)) >= 2.0:
            role = "toc"

    if db and lines:
        for m in STORY_CODE_RE.finditer(full_text):
            raw_code = re.sub(r"\s+", " ", m.group(1).upper()).strip()
            resolved = db.find_story_by_printed_code(raw_code, page_text=full_text)
            if resolved:
                code = resolved
                matched_code_raw = raw_code
                compact = raw_code.replace(" ", "")
                if compact != resolved.replace(" ", ""):
                    printedcode = compact
                break

        if save_page and not code and role != "toc":
            for ln in lines[:8]:
                clean_ln = ln.strip()
                if len(clean_ln) < 4 or len(clean_ln) > 65:
                    continue
                found = db.find_story_by_title(clean_ln)
                if found:
                    code, title = found[0], found[1]
                    break

        if code:
            details = db.get_story_details(code)
            if details:
                if not title:
                    title = details.get("title") or ""
                pages_count = details.get("pages") or 0
                rows_per_page = details.get("rowsperpage") or 0
                xapp_chars = details.get("xapp") or ""
                if xapp_chars:
                    for c in xapp_chars.split(","):
                        c = c.strip()
                        if c and c not in characters:
                            characters.append(c)
                c_parts = []
                if details.get("writ"):
                    c_parts.append(f"scénario: {details['writ']}")
                if details.get("art"):
                    c_parts.append(f"dessin: {details['art']}")
                if details.get("ink") and details.get("ink") != details.get("art"):
                    c_parts.append(f"encrage: {details['ink']}")
                creators = " · ".join(c_parts)

    boxes = []
    title_low = title.lower() if title else ""
    for it in ocr_items:
        txt = it["text"]
        kind = "ocr"
        if STORY_CODE_RE.search(txt) or (matched_code_raw and matched_code_raw in txt.upper()):
            kind = "xapp"
        elif role == "toc" or (title_low and (title_low in txt.lower() or txt.lower() in title_low) and len(txt) > 4):
            kind = "title"
        boxes.append({
            "x0": round(x_offset + it["x0"] * x_scale, 4),
            "y0": round(it["y0"], 4),
            "x1": round(x_offset + it["x1"] * x_scale, 4),
            "y1": round(it["y1"], 4),
            "text": txt,
            "kind": kind,
        })

    p_label = f"p{page_num:03d}"
    dbi_parts = [p_label, role]
    if code:
        dbi_parts.append(code)
    if printedcode:
        dbi_parts.append(f"printedcode:{printedcode}")
    if xapp_chars:
        dbi_parts.append(f"xapp:{xapp_chars}")
    elif characters:
        dbi_parts.append(f"persos:{','.join(characters[:6])}")
    if creators:
        dbi_parts.append(creators)
    if title:
        dbi_parts.append(title)
    dbi_line = " ; ".join(dbi_parts)

    snippet = " · ".join(l.strip() for l in lines[:3] if l.strip())[:110]
    return {
        "page": page_num,
        "role": role,
        "code": code,
        "printedcode": printedcode,
        "xapp": xapp_chars,
        "characters": characters[:10],
        "creators": creators,
        "pagesCount": pages_count,
        "rowsPerPage": rows_per_page,
        "title": title,
        "snippet": snippet,
        "transcript": lines,
        "boxes": boxes,
        "dbiLine": dbi_line,
    }


def main():
    lang = "fr"
    db: Optional[InducksDb] = None
    session_dir = tempfile.mkdtemp(prefix="live_cam_dbi_")
    next_page = 1

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as err:
                _emit({"type": "error", "error": f"JSON invalide: {err}"})
                continue

            cmd = req.get("cmd")
            if cmd == "init":
                lang = str(req.get("lang") or "fr").lower()
                try:
                    get_ocr(lang=lang, silent=True)
                    if db is None:
                        db = InducksDb()
                    _emit({"type": "ready", "sessionDir": session_dir, "lang": lang})
                except Exception as err:
                    _emit({"type": "error", "error": str(err)})

            elif cmd == "reset":
                shutil.rmtree(session_dir, ignore_errors=True)
                session_dir = tempfile.mkdtemp(prefix="live_cam_dbi_")
                next_page = 1
                _emit({"type": "reset", "sessionDir": session_dir})

            elif cmd == "analyze":
                b64 = req.get("imageBase64", "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                spread = bool(req.get("spread", False))
                save_page = bool(req.get("save", True))
                try:
                    raw_bytes = base64.b64decode(b64)
                    img = Image.open(io.BytesIO(raw_bytes))
                    results = []
                    if spread:
                        w, h = img.size
                        mid = w // 2
                        halves = [
                            (img.crop((0, 0, mid, h)), 0.0, 0.5),
                            (img.crop((mid, 0, w, h)), 0.5, 0.5),
                        ]
                        for idx_h, (half, x_off, x_sc) in enumerate(halves):
                            p_num = next_page if save_page else (next_page + idx_h)
                            results.append(_analyze_single_pil(half, p_num, lang, db, session_dir, x_off, x_sc, save_page=save_page))
                            if save_page:
                                next_page += 1
                    else:
                        results.append(_analyze_single_pil(img, next_page, lang, db, session_dir, save_page=save_page))
                        if save_page:
                            next_page += 1
                    _emit({
                        "type": "pages" if save_page else "live_boxes",
                        "id": req.get("id"),
                        "pages": results,
                        "sessionDir": session_dir,
                    })
                except Exception as err:
                    _emit({"type": "error", "id": req.get("id"), "error": str(err)})

            elif cmd == "quit":
                break
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass
        shutil.rmtree(session_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
