from __future__ import annotations

import gc
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import psutil
import torch

from khalid2.hardware.cameras import V4L2_AVAILABLE, configure_v4l2_camera, get_best_camera_source
from khalid2.hardware.laser_controller import LaserController
from khalid2.system.devices import detect_device, optimize_jetson_performance


@dataclass
class ModelSettings:
    source: Union[int, str] = 0
    frame_skip: int = 0
    resolution_width: int = 640
    resolution_height: int = 640
    target_fps: float = 30.0
    confidence_threshold: float = 0.4
    iou_threshold: float = 0.45
    max_detections: int = 50
    buffer_size: int = 3
    adaptive_quality: bool = True
    use_tensorrt: bool = True
    tensorrt_workspace: int = 1
    half_precision: bool = True
    device: str = "auto"
    enable_laser: bool = False


@dataclass
class RuntimeStats:
    is_running: bool = False
    started_at_unix: float = 0.0
    frames_captured: int = 0
    frames_processed: int = 0
    frames_skipped: int = 0
    frames_dropped: int = 0
    frames_buffer_dropped: int = 0
    total_objects_detected: int = 0
    last_frame_objects: int = 0
    capture_fps: float = 0.0
    output_fps: float = 0.0
    last_inference_ms: float = 0.0
    avg_inference_ms: float = 0.0
    last_frame_total_ms: float = 0.0
    resolution: Tuple[int, int] = (0, 0)
    memory_usage_mb: float = 0.0
    cpu_usage_percent: float = 0.0
    laser_connected: bool = False
    laser_enabled: bool = False


class PerformanceMonitor:
    """Monitor performance and suggest optimizations."""

    def __init__(self):
        self.recent_inference_times = deque(maxlen=30)
        self.recent_detection_counts = deque(maxlen=30)

    def update(self, inference_ms: float, detection_count: int) -> None:
        self.recent_inference_times.append(inference_ms)
        self.recent_detection_counts.append(detection_count)

    def get_recommendations(self) -> List[str]:
        recommendations: List[str] = []
        if self.recent_inference_times:
            avg_inference = np.mean(self.recent_inference_times)
            if avg_inference > 100:
                recommendations.append("Consider reducing resolution or increasing frame_skip")
            if avg_inference > 200:
                recommendations.append("Model inference is very slow - check GPU availability")
        return recommendations


class OptimizedVideoProcessor:
    def __init__(
        self,
        model_path: Union[str, Path],
        settings: Optional[ModelSettings] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.settings = settings or ModelSettings()
        self.device = device or (detect_device() if self.settings.device == "auto" else self.settings.device)

        print(f"[INFO] Using device: {self.device}")
        if "jetson" in self.device or torch.cuda.is_available():
            optimize_jetson_performance()

        self.laser = LaserController.auto_detect()
        if self.laser:
            print(f"[INFO] Laser controller detected on {self.laser._cfg.port}")
        else:
            print("[WARNING] No laser controller detected")

        self._settings_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._inference_thread: Optional[threading.Thread] = None

        self._frame_queue = queue.Queue(maxsize=self.settings.buffer_size)
        self._result_queue = queue.Queue(maxsize=2)

        self._capture: Optional[cv2.VideoCapture] = None
        self._model: Optional[Any] = None

        self._latest_frame_lock = threading.Lock()
        self._latest_annotated_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._last_detections: List[Dict[str, Any]] = []

        self._stats = RuntimeStats()
        self._stats_lock = threading.Lock()

        self._capture_times = deque(maxlen=100)
        self._output_times = deque(maxlen=100)
        self._inference_times = deque(maxlen=60)

        self._performance_monitor = PerformanceMonitor()

    # Public API -----------------------------------------------------
    def start(self) -> None:
        if self.is_running():
            return
        
        # Ensure laser is enabled if settings say so
        if self.laser:
            if self.settings.enable_laser:
                 try:
                     self.laser.enable()
                 except Exception as e:
                     print(f"[ERROR] Could not enable laser: {e}")
            else:
                self.laser.disable()

        self._stop_event.clear()
        self._capture_thread = threading.Thread(target=self._capture_loop, name="CaptureThread", daemon=True)
        self._inference_thread = threading.Thread(target=self._inference_loop, name="InferenceThread", daemon=True)
        self._capture_thread.start()
        self._inference_thread.start()

    def stop(self) -> None:
        self._stop_event.set()

        try:
            while not self._frame_queue.empty():
                self._frame_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            while not self._result_queue.empty():
                self._result_queue.get_nowait()
        except queue.Empty:
            pass

        if self._capture_thread:
            self._capture_thread.join(timeout=1.0)
        if self._inference_thread:
            self._inference_thread.join(timeout=1.0)
        
        if self.laser:
            self.laser.disable()

        self._capture_thread = None
        self._inference_thread = None

        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None

        self._model = None

        with self._latest_frame_lock:
            self._latest_annotated_frame = None
            self._latest_jpeg = None

        gc.collect()

    def is_running(self) -> bool:
        return (
            self._capture_thread is not None
            and self._capture_thread.is_alive()
            and self._inference_thread is not None
            and self._inference_thread.is_alive()
        )

    def update_settings(self, partial: Dict[str, Any]) -> None:
        with self._settings_lock:
            for key, value in partial.items():
                if hasattr(self.settings, key):
                    setattr(self.settings, key, value)
            
            # Handle laser state change on the fly
            if "enable_laser" in partial and self.laser:
                if self.settings.enable_laser:
                    try:
                        self.laser.enable()
                    except Exception as e:
                        print(f"[ERROR] Could not enable laser: {e}")
                else:
                    self.laser.disable()

    def get_settings(self) -> ModelSettings:
        with self._settings_lock:
            return ModelSettings(**asdict(self.settings))

    def get_stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            stats = asdict(self._stats)
            if self.laser:
                stats["laser_connected"] = True
                stats["laser_enabled"] = self.laser.enabled
            else:
                stats["laser_connected"] = False
                stats["laser_enabled"] = False

        with self._settings_lock:
            stats.update(
                {
                    "frame_skip": self.settings.frame_skip,
                    "target_fps": self.settings.target_fps,
                    "confidence_threshold": self.settings.confidence_threshold,
                    "iou_threshold": self.settings.iou_threshold,
                    "max_detections": self.settings.max_detections,
                    "buffer_size": self.settings.buffer_size,
                    "frame_queue_size": self._frame_queue.qsize(),
                    "result_queue_size": self._result_queue.qsize(),
                    "enable_laser": self.settings.enable_laser,
                }
            )
        return stats

    def get_mjpeg_generator(self):
        boundary = b"--frame"
        last_frame_time = 0.0
        frame_interval = 1.0 / 30.0

        while True:
            if self._stop_event.is_set():
                break

            current_time = time.time()
            if current_time - last_frame_time < frame_interval:
                time.sleep(0.01)
                continue

            with self._latest_frame_lock:
                jpeg = self._latest_jpeg

            if jpeg is None:
                time.sleep(0.02)
                continue

            last_frame_time = current_time
            yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

    # Internal helpers ----------------------------------------------
    def _initialize_capture(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None

        with self._settings_lock:
            src = self.settings.source
            width = self.settings.resolution_width
            height = self.settings.resolution_height

        camera_info: Dict[str, Any] = {}
        v4l2_detected = False
        if src == 0 and V4L2_AVAILABLE:
            try:
                best_source, camera_info = get_best_camera_source()
                if camera_info:
                    if camera_info.get("is_arducam", False):
                        device_path = camera_info.get("device_path", f"/dev/video{best_source}")
                        try:
                            configure_v4l2_camera(device_path, width, height)
                            time.sleep(0.5)
                        except Exception as exc:
                            print(f"[WARNING] V4L2 configuration failed: {exc}, proceeding with default settings")

                    src = best_source
                    v4l2_detected = True
            except Exception as exc:
                print(f"[WARNING] V4L2 camera detection failed: {exc}, using default source 0")

        self._capture = None
        max_retries = 3

        for attempt in range(max_retries):
            try:
                if isinstance(src, int):
                    if v4l2_detected:
                        self._capture = cv2.VideoCapture(src, cv2.CAP_V4L2)
                    elif self.device.startswith("cuda"):
                        try:
                            print(f"[INFO] Using NVARGUS camera pipeline for sensor {src}")
                        except Exception as exc:
                            print(f"[WARNING] NVARGUS pipeline failed: {exc}, falling back to standard VideoCapture")
                            self._capture = cv2.VideoCapture(src, cv2.CAP_V4L2)
                    else:
                        backend = self._get_default_capture_backend()
                        if backend is not None:
                            self._capture = cv2.VideoCapture(src, backend)
                        else:
                            self._capture = cv2.VideoCapture(src)
                else:
                    self._capture = cv2.VideoCapture(src)

                if self._capture is not None and self._capture.isOpened():
                    ret, test_frame = self._capture.read()
                    if ret and test_frame is not None:
                        break
                    self._capture.release()
                    self._capture = None
                else:
                    if self._capture is not None:
                        self._capture.release()
                    self._capture = None

                if attempt < max_retries - 1:
                    time.sleep(1.0)

            except Exception as exc:
                print(f"[ERROR] Exception during camera initialization attempt {attempt + 1}: {exc}")
                if self._capture is not None:
                    try:
                        self._capture.release()
                    except Exception:
                        pass
                    self._capture = None
                if attempt < max_retries - 1:
                    time.sleep(1.0)

        if self._capture is None or not self._capture.isOpened():
            error_msg = f"Unable to open video source: {src}"
            raise RuntimeError(error_msg)

        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._capture.set(cv2.CAP_PROP_FPS, 30)

        if isinstance(src, int):
            if v4l2_detected and camera_info.get("is_arducam", False):
                self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                try:
                    self._capture.set(cv2.CAP_PROP_EXPOSURE, -6)
                except Exception:
                    pass
                try:
                    self._capture.set(cv2.CAP_PROP_AUTO_WB, 0)
                except Exception:
                    pass
            else:
                self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))
                self._capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

        actual_w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        with self._stats_lock:
            self._stats.resolution = (actual_w, actual_h)

    def _get_default_capture_backend(self) -> Optional[int]:
        platform_name = sys.platform
        if platform_name.startswith("darwin"):
            return getattr(cv2, "CAP_AVFOUNDATION", None)
        if platform_name.startswith("win"):
            return getattr(cv2, "CAP_DSHOW", None)
        return getattr(cv2, "CAP_V4L2", None)

    def _initialize_model(self) -> None:
        print(f"[INFO] Loading model from: {self.model_path}")

        tensorrt_path = str(Path(self.model_path).with_suffix(".engine"))

        with self._settings_lock:
            use_tensorrt = self.settings.use_tensorrt and self.device.startswith("cuda")
            half_precision = self.settings.half_precision
            workspace = self.settings.tensorrt_workspace

        if use_tensorrt and Path(tensorrt_path).exists():
            from ultralytics import YOLO

            self._model = YOLO(tensorrt_path)
        else:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
            if use_tensorrt and self.device.startswith("cuda"):
                try:
                    export_kwargs = {
                        "format": "engine",
                        "half": half_precision,
                        "workspace": workspace,
                        "verbose": True,
                        "device": self.device,
                    }
                    self._model.export(**export_kwargs)
                    self._model = YOLO(tensorrt_path)
                except Exception as exc:
                    print(f"[WARNING] TensorRT conversion failed: {exc}")

        if hasattr(self._model.model, "eval"):
            self._model.model.eval()

        print(f"[INFO] Model loaded successfully on device: {self.device}")

    def _capture_loop(self) -> None:
        try:
            self._initialize_capture()
            with self._stats_lock:
                self._stats.is_running = True
                self._stats.started_at_unix = time.time()
                self._stats.total_objects_detected = 0
                self._stats.last_frame_objects = 0
        except Exception as exc:
            print(f"[ERROR] Failed to initialize capture: {exc}")
            with self._stats_lock:
                self._stats.is_running = False
            return

        frame_count = 0

        while not self._stop_event.is_set():
            cap = self._capture
            if cap is None:
                time.sleep(0.01)
                continue

            ok, frame = cap.read()
            if not ok:
                with self._stats_lock:
                    self._stats.frames_dropped += 1
                time.sleep(0.01)
                continue

            frame_count += 1

            with self._settings_lock:
                frame_skip = self.settings.frame_skip

            if frame_count % (frame_skip + 1) != 0:
                with self._stats_lock:
                    self._stats.frames_skipped += 1
                continue

            self._capture_times.append(time.time())

            with self._stats_lock:
                self._stats.frames_captured += 1

            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                with self._stats_lock:
                    self._stats.frames_buffer_dropped += 1
                try:
                    self._frame_queue.get_nowait()
                    self._frame_queue.put_nowait(frame)
                except queue.Empty:
                    pass

        with self._stats_lock:
            self._stats.is_running = False

    def _inference_loop(self) -> None:
        if self._model is None:
            self._initialize_model()

        while not self._stop_event.is_set():
            try:
                frame = self._frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            with self._settings_lock:
                target_width = self.settings.resolution_width
                target_height = self.settings.resolution_height
                conf = self.settings.confidence_threshold
                iou = self.settings.iou_threshold
                max_det = self.settings.max_detections

            if frame.shape[1] != target_width or frame.shape[0] != target_height:
                frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)

            infer_start = time.time()
            model = self._model
            assert model is not None

            results = model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                max_det=max_det,
                verbose=False,
                device=self.device,
            )

            infer_ms = (time.time() - infer_start) * 1000.0
            self._inference_times.append(infer_ms)

            with self._stats_lock:
                self._stats.frames_processed += 1
                self._stats.last_inference_ms = infer_ms
                if self._inference_times:
                    self._stats.avg_inference_ms = float(np.mean(self._inference_times))

            annotated_frame, detections = self._draw_results(frame, results)
            self._last_detections = detections

            detection_count = len(detections)

            if self.laser and self.settings.enable_laser and detections:
                best_det = max(detections, key=lambda d: d["conf"])
                cx, cy = best_det["center"]
                self.laser.aim(cx, cy, target_width, target_height)

            with self._stats_lock:
                self._stats.total_objects_detected += detection_count
                self._stats.last_frame_objects = detection_count

            quality = self._get_adaptive_jpeg_quality(infer_ms)
            encode_ok, jpeg_buf = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])

            if encode_ok:
                with self._latest_frame_lock:
                    self._latest_annotated_frame = annotated_frame
                    self._latest_jpeg = jpeg_buf.tobytes()

            self._output_times.append(time.time())
            self._update_fps_metrics()
            self._performance_monitor.update(infer_ms, len(detections))

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _get_adaptive_jpeg_quality(self, inference_ms: float) -> int:
        with self._settings_lock:
            if not self.settings.adaptive_quality:
                return 75

        if inference_ms > 100:
            return 60
        if inference_ms > 50:
            return 70

        return 80

    def _update_fps_metrics(self) -> None:
        current_time = time.time()
        fps_window = 2.0

        fps = 0.0
        if len(self._capture_times) >= 2:
            cutoff_time = current_time - fps_window
            recent_count = 0
            oldest_time = current_time

            for t in reversed(self._capture_times):
                if t >= cutoff_time:
                    recent_count += 1
                    oldest_time = t
                else:
                    break

            if recent_count >= 2:
                time_span = self._capture_times[-1] - oldest_time
                if time_span > 0:
                    fps = (recent_count - 1) / time_span

        out_fps = 0.0
        if len(self._output_times) >= 2:
            cutoff_time = current_time - fps_window
            recent_count = 0
            oldest_time = current_time

            for t in reversed(self._output_times):
                if t >= cutoff_time:
                    recent_count += 1
                    oldest_time = t
                else:
                    break

            if recent_count >= 2:
                time_span = self._output_times[-1] - oldest_time
                if time_span > 0:
                    out_fps = (recent_count - 1) / time_span

        try:
            cpu_percent = psutil.cpu_percent(interval=None)
            memory_info = psutil.virtual_memory()
        except Exception:
            cpu_percent = 0.0
            memory_info = None

        with self._stats_lock:
            self._stats.capture_fps = fps
            self._stats.output_fps = out_fps
            self._stats.cpu_usage_percent = cpu_percent
            if memory_info:
                self._stats.memory_usage_mb = (memory_info.total - memory_info.available) / (1024 * 1024)

    def _draw_results(self, frame: np.ndarray, results: Any) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        if not results:
            return self._draw_overlay(frame, []), []

        result = results[0]
        detections: List[Dict[str, Any]] = []
        names = result.names if hasattr(result, "names") else {}

        if hasattr(result, "boxes") and result.boxes is not None:
            for box in result.boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0]) if getattr(box, "conf", None) is not None else 0.0
                cls_id = int(box.cls[0]) if getattr(box, "cls", None) is not None else -1
                label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                try:
                    xywh = box.xywh[0].tolist()
                    cx, cy = float(xywh[0]), float(xywh[1])
                except Exception:
                    cx = (float(xyxy[0]) + float(xyxy[2])) / 2.0
                    cy = (float(xyxy[1]) + float(xyxy[3])) / 2.0
                detections.append(
                    {
                        "xyxy": xyxy,
                        "conf": conf,
                        "cls": cls_id,
                        "label": label,
                        "center": [cx, cy],
                    }
                )

        annotated = self._draw_detections_and_overlay(frame, detections)
        return annotated, detections

    def _draw_detections_and_overlay(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.get("xyxy", [0, 0, 0, 0])]
            conf = det.get("conf", 0.0)
            label = det.get("label", "?")
            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {conf:.1f}"
            cv2.putText(frame, text, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return self._draw_overlay(frame, detections)

    def _draw_overlay(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        with self._stats_lock:
            stats = self._stats

        hud_lines = [
            f"Inference: {stats.avg_inference_ms:.1f}ms",
            f"Objects: {len(detections)}",
        ]

        y = 20
        for line in hud_lines:
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y += 20

        return frame

