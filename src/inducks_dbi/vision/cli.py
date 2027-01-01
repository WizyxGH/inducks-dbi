"""Unified CLI for building DINOv2 cover and story embedding indexes."""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def find_default_db() -> Optional[Path]:
    env_db = os.environ.get("INDUCKS_SQLITE_PATH") or os.environ.get("LOCAL_INDUCKS_SQLITE")
    if env_db and Path(env_db).exists():
        return Path(env_db)
    here = Path(__file__).resolve()
    for base in (Path.cwd(), *here.parents):
        for rel in (
            Path("data/inducks-db/inducks.sqlite"),
            Path("data/inducks.sqlite"),
            Path("apps/vision/data/inducks-db/inducks.sqlite"),
        ):
            cand = base / rel
            if cand.exists():
                return cand
    return None


def default_models_dir() -> Path:
    here = Path(__file__).resolve()
    for base in (Path.cwd(), *here.parents):
        cand = base / "apps" / "vision" / "pipeline" / "models"
        if cand.exists():
            return cand
        cand2 = base / "pipeline" / "models"
        if cand2.exists():
            return cand2
    return Path.home() / ".cache" / "inducks-dbi" / "models"


def run_embedding_builder(
    description: str,
    default_out: Path,
    user_agent: str,
    builder_fn: Callable,
    *,
    with_max_per_story: bool = False,
    argv: Optional[list[str]] = None,
) -> int:
    """Shared CLI, SQLite connection, and keep-alive HTTP fetcher with retries for DINOv2 index builders."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--db", type=Path, default=find_default_db(), help="Chemin vers inducks.sqlite / inducks_cache.db")
    parser.add_argument("--out", type=Path, default=default_out, help="Fichier .npz de sortie")
    parser.add_argument("--limit", type=int, default=0, help="Nombre max de scans (0 = tous, défaut: 0)")
    if with_max_per_story:
        parser.add_argument("--max-per-story", type=int, default=0, help="Scans max par storycode (0 = tous, défaut: 0)")
    parser.add_argument("--workers", type=int, default=12, help="Threads de téléchargement (défaut: 12)")
    parser.add_argument("--batch-size", type=int, default=64, help="Taille des batchs DINOv2 (défaut: 64)")
    parser.add_argument("--no-resume", action="store_true", help="Ignorer un éventuel checkpoint et repartir de zéro")
    args = parser.parse_args(argv)

    if not args.db or not args.db.exists():
        print(f"Erreur : base Inducks introuvable ({args.db}).", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(str(args.db))
    tls = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(tls, "sess", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": user_agent})
            retry = Retry(
                total=3,
                backoff_factor=0.5,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=["GET"],
            )
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=retry)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            tls.sess = sess
        return sess

    def _query(sql: str, params=()):
        return conn.execute(sql, params).fetchall()

    def _fetch(url: str) -> bytes:
        resp = _get_session().get(url, timeout=12.0)
        resp.raise_for_status()
        if not resp.headers.get("content-type", "").startswith("image/"):
            return b""
        return resp.content

    kwargs = {
        "limit": args.limit,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "resume": not args.no_resume,
    }
    if with_max_per_story:
        kwargs["max_per_story"] = args.max_per_story

    try:
        n = builder_fn(_query, _fetch, args.out, **kwargs)
        print(f"Terminé : {n} entrées indexées dans {args.out}")
        return n
    finally:
        conn.close()


def main(argv: Optional[list[str]] = None) -> int:
    from .vision import build_cover_index, build_story_index

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--kind", choices=["cover", "story"], default="cover")
    known, rest = pre.parse_known_args(argv)
    models_dir = default_models_dir()

    if known.kind == "story":
        return run_embedding_builder(
            "Construit story_embeddings.npz en streaming RAM.",
            models_dir / "story_embeddings.npz",
            "DisneyComicsHub-StoryIndex/1.0",
            build_story_index,
            with_max_per_story=True,
            argv=rest,
        )
    return run_embedding_builder(
        "Construit cover_embeddings.npz en streaming RAM.",
        models_dir / "cover_embeddings.npz",
        "DisneyComicsHub-CoverIndex/1.0",
        build_cover_index,
        argv=rest,
    )


if __name__ == "__main__":
    main()
