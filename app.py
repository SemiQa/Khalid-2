from __future__ import annotations

import argparse
import os
from typing import Optional

from khalid2 import create_app
from khalid2.models.registry import get_default_model_path
from khalid2.runtime import configure_processor


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


DEFAULT_HOST = os.getenv("APP_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.getenv("APP_PORT", "8080"))
DEFAULT_MODEL = os.getenv("APP_MODEL") or get_default_model_path()
DEFAULT_SOURCE = os.getenv("APP_SOURCE", "0")
DEFAULT_FRAME_SKIP = int(os.getenv("APP_FRAME_SKIP", "2"))
DEFAULT_WIDTH = int(os.getenv("APP_WIDTH", "640"))
DEFAULT_HEIGHT = int(os.getenv("APP_HEIGHT", "640"))
DEFAULT_FPS = float(os.getenv("APP_FPS", "30.0"))
DEFAULT_CONF = float(os.getenv("APP_CONF", "0.4"))
DEFAULT_IOU = float(os.getenv("APP_IOU", "0.45"))
DEFAULT_MAX_DET = int(os.getenv("APP_MAX_DETECTIONS", "50"))
DEFAULT_TENSORRT = _env_bool("APP_TENSORRT", False)
DEFAULT_HALF = _env_bool("APP_FP16", True)
DEFAULT_WORKSPACE = int(os.getenv("APP_TENSORRT_WORKSPACE", "1"))
DEFAULT_DEVICE = os.getenv("APP_DEVICE", "auto")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Khalid-2 real-time detection server")
    parser.add_argument("--host", type=str, default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE)
    parser.add_argument("--frame-skip", type=int, default=DEFAULT_FRAME_SKIP)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--max-det", type=int, default=DEFAULT_MAX_DET)
    parser.add_argument("--workspace", type=int, default=DEFAULT_WORKSPACE, help="TensorRT workspace size in GB")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Device to use (auto, cuda:0, cpu)")

    parser.add_argument("--tensorrt", dest="tensorrt", action="store_true", help="Enable TensorRT optimization")
    parser.add_argument("--no-tensorrt", dest="tensorrt", action="store_false", help="Disable TensorRT optimization")
    parser.add_argument("--half", dest="half", action="store_true", help="Use FP16 precision for inference")
    parser.add_argument("--no-half", dest="half", action="store_false", help="Disable FP16 precision")

    parser.set_defaults(tensorrt=DEFAULT_TENSORRT, half=DEFAULT_HALF)
    return parser


def run_server(args: argparse.Namespace) -> None:
    app = create_app(model_path=args.model)
    processor = configure_processor(app, args)

    try:
        processor.start()
    except Exception as exc:
        print(f"[ERROR] Failed to auto-start processor: {exc}")

    app.run(host=args.host, port=args.port, debug=False, threaded=True)


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_server(args)


if __name__ == "__main__":
    main()