from __future__ import annotations

from typing import Any, Dict

import psutil
import torch


def get_system_info() -> Dict[str, Any]:
    """Return current CPU, memory, and GPU information."""
    info: Dict[str, Any] = {
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "memory_percent": psutil.virtual_memory().percent,
        "available_memory_gb": psutil.virtual_memory().available / (1024**3),
    }

    if torch.cuda.is_available():
        try:
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            gpu_memory_allocated = torch.cuda.memory_allocated(0) / (1024**3)
            gpu_memory_cached = torch.cuda.memory_reserved(0) / (1024**3)

            info.update(
                {
                    "gpu_available": True,
                    "gpu_name": torch.cuda.get_device_name(0),
                    "gpu_memory_total_gb": gpu_memory,
                    "gpu_memory_allocated_gb": gpu_memory_allocated,
                    "gpu_memory_cached_gb": gpu_memory_cached,
                    "gpu_utilization_percent": 0.0,
                }
            )
        except Exception as exc:  # pragma: no cover - informational
            info["gpu_error"] = str(exc)
    else:
        info["gpu_available"] = False

    return info

