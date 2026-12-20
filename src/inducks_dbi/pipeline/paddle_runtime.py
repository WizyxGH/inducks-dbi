"""Shared Windows runtime setup for Paddle's CUDA wheel dependencies."""

import os
import sys
import threading
import types
import importlib.metadata
from pathlib import Path
from typing import List, Set

_DLL_DIRECTORY_HANDLES: List[object] = []
_DLL_DIRECTORY_PATHS: Set[str] = set()
_LOCK = threading.Lock()
_MODELSCOPE_STUB = None


def _installed_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def _cuda_torch_loaded() -> bool:
    torch = sys.modules.get("torch")
    return bool(torch and getattr(getattr(torch, "version", None), "cuda", None))


def _cuda_torch_installed() -> bool:
    return _cuda_torch_loaded() or "+cu" in _installed_version("torch")


def _gpu_paddle_installed() -> bool:
    return bool(_installed_version("paddlepaddle-gpu"))


def _modelscope_unavailable(*args, **kwargs):
    raise RuntimeError(
        "ModelScope downloads are disabled to avoid loading its incompatible CUDA Torch DLLs "
        "alongside Paddle GPU. Use the cached model or an available PaddleX model source."
    )


def _install_modelscope_stub() -> None:
    global _MODELSCOPE_STUB
    if "modelscope" in sys.modules:
        return
    module = types.ModuleType("modelscope")
    module.__path__ = []
    module.snapshot_download = _modelscope_unavailable
    _MODELSCOPE_STUB = module
    sys.modules["modelscope"] = module


def prepare_paddle_runtime() -> None:
    """Prepare Windows DLL lookup and avoid incompatible Paddle/Torch CUDA DLL loading."""
    if sys.platform != "win32":
        return

    with _LOCK:
        cuda_torch_loaded = _cuda_torch_loaded()
        gpu_stack_conflict = _gpu_paddle_installed() and _cuda_torch_installed()
        if gpu_stack_conflict and cuda_torch_loaded:
            raise RuntimeError(
                "Paddle GPU and CUDA Torch use incompatible cuDNN DLL versions in this process. "
                "Load Paddle before Torch; PaddleX ModelScope loading is disabled for this OCR runtime."
            )

        for entry in sys.path:
            if not entry:
                continue
            nvidia_root = Path(entry) / "nvidia"
            if not nvidia_root.is_dir():
                continue
            for directory in nvidia_root.glob("*/bin"):
                if not directory.is_dir():
                    continue
                resolved = os.path.normcase(str(directory.resolve()))
                if resolved in _DLL_DIRECTORY_PATHS:
                    continue
                _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(directory)))
                _DLL_DIRECTORY_PATHS.add(resolved)

        if gpu_stack_conflict:
            if "modelscope" in sys.modules and sys.modules["modelscope"] is not _MODELSCOPE_STUB:
                raise RuntimeError(
                    "ModelScope was imported before Paddle GPU; restart the process so Paddle loads "
                    "before CUDA Torch."
                )
            _install_modelscope_stub()
