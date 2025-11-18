from __future__ import annotations

from typing import Any, Dict, List, Tuple, Union

try:
    import v4l2  # type: ignore
    import fcntl  # type: ignore

    V4L2_AVAILABLE = True
except ImportError:
    V4L2_AVAILABLE = False
    v4l2 = None  # type: ignore
    fcntl = None  # type: ignore


def detect_v4l2_cameras() -> List[Dict[str, Any]]:
    """Detect available V4L2 cameras using v4l2-fix."""
    cameras: List[Dict[str, Any]] = []

    if not V4L2_AVAILABLE:
        return cameras

    for i in range(10):
        device_path = f"/dev/video{i}"
        try:
            with open(device_path, "r") as vd:
                cp = v4l2.v4l2_capability()  # type: ignore[attr-defined]
                fcntl.ioctl(vd, v4l2.VIDIOC_QUERYCAP, cp)  # type: ignore[attr-defined]

                driver = cp.driver.decode("utf-8").rstrip("\x00")
                card = cp.card.decode("utf-8").rstrip("\x00")
                bus_info = cp.bus_info.decode("utf-8").rstrip("\x00")

                if cp.capabilities & v4l2.V4L2_CAP_VIDEO_CAPTURE:  # type: ignore[attr-defined]
                    cameras.append(
                        {
                            "device_path": device_path,
                            "index": i,
                            "driver": driver,
                            "card": card,
                            "bus_info": bus_info,
                            "is_arducam": "arducam" in driver.lower() or "arducam" in card.lower(),
                            "capabilities": cp.capabilities,
                        }
                    )
        except (OSError, IOError, Exception):
            continue

    return cameras


def get_best_camera_source() -> Tuple[Union[int, str], Dict[str, Any]]:
    """Get the best camera source, prioritizing Arducam devices."""
    cameras = detect_v4l2_cameras()

    if not cameras:
        return 0, {}

    arducam_cameras = [cam for cam in cameras if cam["is_arducam"]]
    if arducam_cameras:
        best_camera = arducam_cameras[0]
        return best_camera["index"], best_camera

    best_camera = cameras[0]
    return best_camera["index"], best_camera


def configure_v4l2_camera(device_path: str, width: int = 640, height: int = 480) -> bool:
    """Configure V4L2 camera settings for optimal performance."""
    if not V4L2_AVAILABLE:
        return True

    try:
        with open(device_path, "r+b") as vd:
            fmt = v4l2.v4l2_format()  # type: ignore[attr-defined]
            fmt.type = v4l2.V4L2_BUF_TYPE_VIDEO_CAPTURE  # type: ignore[attr-defined]
            fcntl.ioctl(vd, v4l2.VIDIOC_G_FMT, fmt)  # type: ignore[attr-defined]

            fmtdesc = v4l2.v4l2_fmtdesc()  # type: ignore[attr-defined]
            fmtdesc.type = v4l2.V4L2_BUF_TYPE_VIDEO_CAPTURE  # type: ignore[attr-defined]
            supported_formats = []

            for i in range(10):
                fmtdesc.index = i
                try:
                    fcntl.ioctl(vd, v4l2.VIDIOC_ENUM_FMT, fmtdesc)  # type: ignore[attr-defined]
                    supported_formats.append(fmtdesc.pixelformat)
                except OSError:
                    break

            preferred_formats = [
                (v4l2.V4L2_PIX_FMT_MJPEG, "MJPEG"),  # type: ignore[attr-defined]
                (v4l2.V4L2_PIX_FMT_YUYV, "YUYV"),  # type: ignore[attr-defined]
                (v4l2.V4L2_PIX_FMT_RGB24, "RGB24"),  # type: ignore[attr-defined]
                (v4l2.V4L2_PIX_FMT_BGR24, "BGR24"),  # type: ignore[attr-defined]
            ]

            for pixelformat, _ in preferred_formats:
                if pixelformat in supported_formats:
                    fmt.fmt.pix.width = width
                    fmt.fmt.pix.height = height
                    fmt.fmt.pix.pixelformat = pixelformat

                    try:
                        fcntl.ioctl(vd, v4l2.VIDIOC_S_FMT, fmt)  # type: ignore[attr-defined]
                        return True
                    except OSError:
                        continue

            return False

    except Exception:
        return False

