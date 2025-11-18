from __future__ import annotations

import torch


def detect_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0) if device_count > 0 else "Unknown"
        print(f"[INFO] CUDA available: {device_count} device(s), using: {device_name}")

        if any(name in device_name.lower() for name in ["jetson", "tegra", "xavier", "nano", "orin", "agx"]):
            print("[INFO] Jetson device detected - enabling GPU acceleration")
        else:
            print(f"[INFO] GPU device detected: {device_name}")
        return "cuda:0"

    print("[WARNING] CUDA not available, falling back to CPU")
    return "cpu"


def optimize_jetson_performance() -> bool:
    """Placeholder for Jetson-specific optimizations."""
    return True

