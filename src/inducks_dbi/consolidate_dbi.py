#!/usr/bin/env python3
"""Consolidation de plusieurs fichiers .dbi d'une même publication en un fichier unique (standard Inducks SVN).

Usage :
    python consolidate_dbi.py <fichier1.dbi> <fichier2.dbi> ... [--outdir <dossier>] [--name <nom.dbi>]
    python consolidate_dbi.py <dossier> [--outdir <dossier>]
"""
import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from inducks_dbi import lines as L  # noqa: E402
except ImportError:
    # Fallback autonome sans dépendance externe (compatible CI GitHub Actions)
    import dataclasses

    @dataclasses.dataclass
    class _FallbackBlock:
        code: str
        lines: List[str] = dataclasses.field(default_factory=list)

        @property
        def header(self) -> str:
            return self.lines[0] if self.code and self.lines else ""

    class _FallbackLines:
        Block = _FallbackBlock

        @staticmethod
        def is_header(line: str) -> bool:
            return len(line) >= 15 and line[13] == "h" and line[14] in "123"

        @staticmethod
        def is_comment(line: str) -> bool:
            return not line.strip() or line.startswith(" ") or "^^" in line

        @staticmethod
        def split_blocks(lines: List[str], strip_trailing_blanks: bool = True) -> List[_FallbackBlock]:
            blocks = []
            curr_block = None
            for line in lines:
                if len(line) >= 15 and line[13] == "h" and line[14] in "123":
                    if curr_block:
                        blocks.append(curr_block)
                    code = re.sub(r"\s+", " ", line[:12].strip()).strip()
                    curr_block = _FallbackBlock(code=code, lines=[line])
                elif curr_block:
                    curr_block.lines.append(line)
            if curr_block:
                blocks.append(curr_block)
            return blocks

    L = _FallbackLines


def extract_pub_and_issue(code: str) -> Tuple[str, int, str]:
    """Extrait le code de publication et le numéro ordinal (ex: 'DNO 1' -> ('DNO', 1, '1'))."""
    clean = code.strip()
    match = re.match(r"^([A-Z0-9/_-]+)\s+([A-Za-z0-9/_-]+)", clean)
    if match:
        pub, iss = match.group(1), match.group(2)
        digits = re.findall(r"\d+", iss)
        num = int(digits[0]) if digits else 0
        return pub, num, iss
    return clean, 0, clean


def consolidate_dbis(
    dbi_paths: List[Path],
    output_dir: Optional[Path] = None,
    custom_name: Optional[str] = None
) -> Dict[str, Path]:
    """Regroupe les blocs .dbi par publication, les ordonne numériquement et écrit les fichiers consolidés."""
    by_pub: Dict[str, List[L.Block]] = {}

    for path in dbi_paths:
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="latin-1").splitlines()
        except UnicodeDecodeError:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()

        blocks = L.split_blocks(content, strip_trailing_blanks=True)
        for b in blocks:
            if not b.code:
                continue
            pub, num, iss = extract_pub_and_issue(b.code)
            by_pub.setdefault(pub, []).append(b)

    results: Dict[str, Path] = {}
    target_dir = output_dir or (dbi_paths[0].parent if dbi_paths else Path.cwd())
    target_dir.mkdir(parents=True, exist_ok=True)

    for pub, blocks in by_pub.items():
        # Dédoublonnage éventuel par code de numéro (on conserve le bloc le plus complet)
        seen_codes: Dict[str, L.Block] = {}
        for b in blocks:
            if b.code not in seen_codes or len(b.lines) > len(seen_codes[b.code].lines):
                seen_codes[b.code] = b

        sorted_blocks = list(seen_codes.values())
        sorted_blocks.sort(key=lambda b: extract_pub_and_issue(b.code)[1])

        combined_lines: List[str] = []
        for b in sorted_blocks:
            lines = list(b.lines)
            if lines:
                hdr = lines[0]
                first_entry = next((l for l in lines[1:] if not L.is_comment(l) and not L.is_header(l) and len(l) >= 26), None)
                if first_entry:
                    m_ent = re.match(r"^([A-Z0-9/_-]+\s+\d+)[a-z0-9]", first_entry)
                    if m_ent:
                        base_code = m_ent.group(1)
                        m_h = re.search(r"\bh[123]\b", hdr)
                        if m_h:
                            hcode = base_code[:12].ljust(12)
                            rest = hdr[m_h.start():]
                            lines[0] = f"{hcode} {rest}"
            combined_lines.extend(lines)
            combined_lines.append("")  # Séparateur standard entre numéros Inducks

        safe_pub = re.sub(r"[^A-Za-z0-9_-]", "_", pub)
        out_filename = custom_name if (custom_name and len(by_pub) == 1) else f"{safe_pub}.dbi"
        out_file = target_dir / out_filename

        text_to_write = "\n".join(combined_lines).strip() + "\n"
        out_file.write_text(text_to_write, encoding="latin-1")
        results[pub] = out_file

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Fusionne les fichiers .dbi d'une publication en un seul fichier.")
    parser.add_argument("targets", nargs="+", help="Fichiers .dbi ou dossiers contenant des .dbi")
    parser.add_argument("--outdir", "-o", help="Dossier de destination")
    parser.add_argument("--name", "-n", help="Nom personnalisé du fichier de sortie")

    args = parser.parse_args()
    files: List[Path] = []
    for t in args.targets:
        p = Path(t)
        if p.is_dir():
            files.extend(sorted(p.glob("*.dbi")))
        elif p.is_file():
            files.append(p)

    if not files:
        print("[!] Aucun fichier .dbi trouvé.")
        return 1

    out_dir = Path(args.outdir) if args.outdir else None
    consolidated = consolidate_dbis(files, output_dir=out_dir, custom_name=args.name)

    for pub, path in consolidated.items():
        print(f"[✓] Publication {pub} consolidée -> {path} ({path.stat().st_size} octets)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
