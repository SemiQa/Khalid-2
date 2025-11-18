from __future__ import annotations

import argparse
from khalid2 import create_app
from khalid2.models.registry import get_default_model_path
from khalid2.runtime import configure_processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Khalid-2 real-time detection server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", type=str, default=get_default_model_path())
    parser.add_argument("--source", type=str, default="0")
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=50)
    parser.add_argument("--tensorrt", action="store_true", help="Enable TensorRT optimization")
    parser.add_argument("--half", action="store_true", default=True, help="Use FP16 precision")
    parser.add_argument("--workspace", type=int, default=1, help="TensorRT workspace size in GB")
    parser.add_argument("--device", type=str, default="auto", help="Device to use (auto, cuda:0, cpu)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(model_path=args.model)
    processor = configure_processor(app, args)

    try:
        processor.start()
    except Exception as exc:
        print(f"[ERROR] Failed to auto-start processor: {exc}")

    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()

