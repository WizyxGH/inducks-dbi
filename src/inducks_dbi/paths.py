"""Chemins des données Inducks du générateur, lus dans la config commune (.env) ou l'environnement."""
import os
import sys
from pathlib import Path

try:
    sys.path.insert(0, str(Path.cwd()))
    from src.core.config import config as _app_config  # noqa: E402
except Exception:
    _app_config = None

_DEFAULT_ISSUES_DIR = Path.home() / "Documents" / "Projets" / "BD" / "Inducks" / "issues"


def _config(key: str) -> str:
    if _app_config:
        val = _app_config(key)
        if val:
            return str(val)
    return os.environ.get(key, "").strip()


def inducks_data_dir() -> str:
    return _config("INDUCKS_DATA_DIR")


def inducks_issues_dir() -> str:
    return _config("INDUCKS_ISSUES_DIR") or str(_DEFAULT_ISSUES_DIR)


def inducks_cache_dir() -> Path:
    env_dir = _config("INDUCKS_CACHE_DIR")
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    local_tools = Path.cwd() / "tools" / "dbi-generator"
    if (local_tools / "inducks_cache.db").exists():
        return local_tools
    fallback = Path.home() / ".cache" / "inducks-dbi"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback
