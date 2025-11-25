from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from flask import Blueprint, Response, current_app, jsonify, make_response, render_template, request

from khalid2.hardware.cameras import V4L2_AVAILABLE, detect_v4l2_cameras
from khalid2.models.registry import get_available_models
from khalid2.system.stats import get_system_info
from khalid2.video.processor import OptimizedVideoProcessor

bp = Blueprint("khalid2", __name__)


def get_processor() -> OptimizedVideoProcessor:
    processor: OptimizedVideoProcessor = current_app.extensions["processor"]
    return processor


@bp.route("/")
def index() -> Response:
    return make_response(render_template("index.html"))


@bp.route("/start", methods=["POST"])
def start() -> Response:
    payload = request.get_json(silent=True) or {}
    src = payload.get("source", 0)
    if isinstance(src, str) and src.isdigit():
        src = int(src)

    processor = get_processor()

    settings_update = {
        k: v
        for k, v in payload.items()
        if k
        in {
            "source",
            "frame_skip",
            "resolution_width",
            "resolution_height",
            "target_fps",
            "confidence_threshold",
            "iou_threshold",
            "max_detections",
            "buffer_size",
            "adaptive_quality",
            "use_tensorrt",
            "half_precision",
            "tensorrt_workspace",
            "device",
            "enable_laser",
        }
    }
    settings_update["source"] = src

    try:
        processor.update_settings(settings_update)
        model_path = Path(processor.model_path)
        if not model_path.exists():
            return jsonify({"ok": False, "error": f"Model not found: {model_path}"}), 400
        processor.start()
        return jsonify({"ok": True, "running": processor.is_running(), "settings": asdict(processor.get_settings())})
    except Exception as exc:  # pragma: no cover - runtime safeguard
        return jsonify({"ok": False, "error": str(exc)}), 500


@bp.route("/stop", methods=["POST"])
def stop() -> Response:
    processor = get_processor()
    try:
        processor.stop()
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@bp.route("/settings", methods=["POST", "GET"])
def settings() -> Response:
    processor = get_processor()

    if request.method == "GET":
        return jsonify(asdict(processor.get_settings()))

    payload = request.get_json(silent=True) or {}
    normalized: Dict[str, Any] = {}

    for k, v in payload.items():
        if k in {"frame_skip", "resolution_width", "resolution_height", "max_detections", "buffer_size", "tensorrt_workspace"}:
            try:
                normalized[k] = int(v)
            except Exception:
                continue
        elif k in {"target_fps", "confidence_threshold", "iou_threshold"}:
            try:
                normalized[k] = float(v)
            except Exception:
                continue
        elif k in {"adaptive_quality", "use_tensorrt", "half_precision", "enable_laser"}:
            normalized[k] = bool(v)
        elif k == "device":
            normalized[k] = str(v)
        elif k == "source":
            if isinstance(v, str) and v.isdigit():
                normalized[k] = int(v)
            else:
                normalized[k] = v

    try:
        processor.update_settings(normalized)
        return jsonify({"ok": True, "settings": asdict(processor.get_settings())})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@bp.route("/stats")
def stats() -> Response:
    processor = get_processor()
    return jsonify(processor.get_stats())


@bp.route("/system_info")
def system_info() -> Response:
    return jsonify(get_system_info())


@bp.route("/cameras")
def cameras() -> Response:
    try:
        cameras = detect_v4l2_cameras()
        return jsonify(
            {
                "v4l2_available": V4L2_AVAILABLE,
                "cameras": cameras,
                "camera_count": len(cameras),
                "arducam_count": len([cam for cam in cameras if cam.get("is_arducam", False)]),
            }
        )
    except Exception as exc:
        return jsonify({"v4l2_available": V4L2_AVAILABLE, "error": str(exc), "cameras": []})


@bp.route("/models")
def models() -> Response:
    try:
        available_models = get_available_models()
        current_model = get_processor().model_path
        return jsonify({"ok": True, "models": available_models, "current_model": current_model, "model_count": len(available_models)})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc), "models": []})


@bp.route("/models/select", methods=["POST"])
def select_model() -> Response:
    try:
        payload = request.get_json(silent=True) or {}
        model_path = payload.get("model_path")
        if not model_path:
            return jsonify({"ok": False, "error": "model_path is required"}), 400

        if not Path(model_path).exists():
            return jsonify({"ok": False, "error": f"Model file not found: {model_path}"}), 400

        processor = get_processor()
        was_running = processor.is_running()
        if was_running:
            processor.stop()

        processor.model_path = model_path
        processor._model = None  # Force reload

        if was_running:
            processor.start()

        return jsonify(
            {
                "ok": True,
                "message": f"Model changed to {Path(model_path).name}",
                "model_path": model_path,
                "was_running": was_running,
                "restarted": was_running,
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@bp.route("/video_feed")
def video_feed() -> Response:
    processor = get_processor()
    return Response(
        processor.get_mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )

