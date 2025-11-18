from __future__ import annotations

from typing import Union

from flask import Flask

from khalid2.video.processor import OptimizedVideoProcessor


def configure_processor(app: Flask, args) -> OptimizedVideoProcessor:
    """Apply CLI/configuration options to the global processor instance."""
    processor: OptimizedVideoProcessor = app.extensions["processor"]

    src: Union[int, str] = args.source
    if isinstance(src, str) and src.isdigit():
        src = int(src)

    processor.model_path = args.model
    processor.update_settings(
        {
            "source": src,
            "frame_skip": args.frame_skip,
            "resolution_width": args.width,
            "resolution_height": args.height,
            "target_fps": args.fps,
            "confidence_threshold": args.conf,
            "iou_threshold": args.iou,
            "max_detections": args.max_det,
            "use_tensorrt": args.tensorrt,
            "half_precision": args.half,
            "tensorrt_workspace": args.workspace,
            "device": args.device,
        }
    )

    return processor

