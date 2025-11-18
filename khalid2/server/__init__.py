from __future__ import annotations

from pathlib import Path
from typing import Optional

from flask import Flask

from khalid2.models.registry import get_default_model_path
from khalid2.video.processor import ModelSettings, OptimizedVideoProcessor

from .routes import bp


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _template_folder() -> Path:
    return _project_root() / "templates"


def create_app(*, model_path: Optional[str] = None, settings: Optional[ModelSettings] = None) -> Flask:
    app = Flask(__name__, template_folder=str(_template_folder()))

    resolved_model_path = model_path or get_default_model_path(_project_root())
    processor = OptimizedVideoProcessor(model_path=resolved_model_path, settings=settings)
    app.extensions["processor"] = processor

    app.register_blueprint(bp)
    return app

