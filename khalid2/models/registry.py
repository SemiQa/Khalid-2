from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _candidate_directories(base_path: Path) -> List[Path]:
    candidates: List[Path] = []
    seen: set[Path] = set()
    for candidate in (base_path, base_path / "weights"):
        if candidate.is_dir():
            resolved = candidate.resolve()
            if resolved not in seen:
                candidates.append(candidate)
                seen.add(resolved)
    if not candidates:
        candidates.append(base_path)
    return candidates


def _iter_model_files(directories: Iterable[Path]):
    for directory in directories:
        for pattern in ("*.pt", "*.engine"):
            yield from directory.glob(pattern)


def get_available_models(search_path: Path | None = None) -> List[Dict[str, Any]]:
    """Scan for available model files (.pt and .engine)."""
    root = search_path or _default_root()
    models: List[Dict[str, Any]] = []

    for model_path in _iter_model_files(_candidate_directories(root)):
        if not model_path.is_file():
            continue
        file_size_mb = model_path.stat().st_size / (1024 * 1024)
        models.append(
            {
                "name": model_path.name,
                "path": str(model_path),
                "size_mb": round(file_size_mb, 2),
                "type": "TensorRT Engine" if model_path.suffix == ".engine" else "PyTorch Model",
                "extension": model_path.suffix,
            }
        )

    models.sort(key=lambda m: (m["extension"] != ".engine", m["name"]))
    return models


def get_default_model_path(search_path: Path | None = None) -> str:
    """Choose default model path, preferring TensorRT engines."""
    root = search_path or _default_root()
    available_models = get_available_models(root)
    engine_models = [m for m in available_models if m["extension"] == ".engine"]
    if engine_models:
        return engine_models[0]["path"]

    pt_models = [m for m in available_models if m["extension"] == ".pt"]
    if pt_models:
        return pt_models[0]["path"]

    fallback = root / "weights" / "yolo11s.pt"
    return str(fallback)

