import os
import time
import threading
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any

try:
    import serial  # type: ignore
except Exception:
    serial = None  # pyserial missing; feature disabled

def _format_command(alpha: int, beta: int, channel: str = "primary") -> str:
    # The Arduino expects 'A X B' format (e.g., '135X10\n')
    # For secondary channel we prefix with 'S2:' so the sketch can route to A4/A5.
    prefix = "" if channel == "primary" else "S2:"
    return f"{prefix}{int(alpha)}X{int(beta)}\n"


@dataclass
class LaserConfig:
    port: str = "/dev/ttyACM0"
    baudrate: int = 9600
    # Follow only within these ranges per user spec
    alpha_min: int = 75
    alpha_max: int = 175
    beta_min: int = 1
    beta_max: int = 30
    # Center orientation: 135X1 looks forward
    alpha_center: int = 115
    beta_center: int = 1
    # Axis directions: higher alpha -> right, higher beta -> up
    invert_x: bool = True
    invert_y: bool = False  # Note: image Y grows down, mapping handles sign
    deadzone_px: int = 1 # pixels around center to ignore
    smooth: float = 1.0
    rate_limit_hz: float = 30.0
    gain: float = 1.0  # New: movement sensitivity (0-1)


class LaserController:
    def __init__(self, config: Optional[LaserConfig] = None) -> None:
        self._cfg = config or LaserConfig()
        self._lock = threading.RLock()
        # Use Any to avoid referencing serial types when pyserial isn't available
        self._ser = None  # type: Optional[Any]
        self.enabled = False
        self._last_send_ts = 0.0
        self._last_alpha = None  # type: Optional[float]
        self._last_beta = None   # type: Optional[float]
        # Separate state for secondary channel (API-driven)
        self._last_send_ts_secondary = 0.0
        self._last_alpha_secondary = None  # type: Optional[float]
        self._last_beta_secondary = None   # type: Optional[float]
        # Calibration offsets (in degrees) applied after mapping
        self._offset_alpha = 0.0
        self._offset_beta = 0.0
        # Last known frame size for px->deg conversions during calibration
        self._frame_w = 0
        self._frame_h = 0

    @classmethod
    def auto_detect(cls) -> Optional["LaserController"]:
        if serial is None:
            return None
        cfg = LaserConfig()
        # Try to find a likely port if default doesn't exist
        if not os.path.exists(cfg.port):
             # Basic auto-discovery for common Arduino ports
            import glob
            candidates = glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*") + glob.glob("/dev/cu.usbmodem*")
            if candidates:
                cfg.port = candidates[0]
            else:
                return None
        
        lc = cls(cfg)
        try:
            lc.enable()
            return lc
        except Exception as e:
            print(f"[WARNING] Failed to enable laser controller on {cfg.port}: {e}")
            if "Permission denied" in str(e):
                print("[TIP] Permission denied for serial port. Try adding your user to the 'dialout' group:")
                print("[TIP]   sudo usermod -a -G dialout $USER")
                print("[TIP] You will need to log out and log back in for this change to take effect.")
            return None

    def enable(self) -> None:
        if serial is None:
            raise RuntimeError("pyserial not installed")
        with self._lock:
            if self.enabled:
                return
            print(f"[INFO] Connecting to laser controller on {self._cfg.port}...")
            self._ser = serial.Serial(port=self._cfg.port, baudrate=self._cfg.baudrate, timeout=1.0, write_timeout=0)
            time.sleep(2.0)
            self.enabled = True

    def disable(self) -> None:
        with self._lock:
            self.enabled = False
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None

    def to_dict(self) -> Dict:
        d = asdict(self._cfg)
        d.update({
            "enabled": self.enabled,
            "last_alpha": self._last_alpha,
            "last_beta": self._last_beta,
            "offset_alpha": self._offset_alpha,
            "offset_beta": self._offset_beta,
        })
        return d

    def update_config(self, partial: Dict) -> None:
        with self._lock:
            for k, v in partial.items():
                if hasattr(self._cfg, k):
                    setattr(self._cfg, k, v)

    def set_angles(self, alpha: float, beta: float) -> None:
        with self._lock:
            if not self.enabled or self._ser is None:
                return
            # Apply calibration offsets before clamping
            alpha += self._offset_alpha
            beta += self._offset_beta
            a = int(max(self._cfg.alpha_min, min(self._cfg.alpha_max, round(alpha))))
            b = int(max(self._cfg.beta_min, min(self._cfg.beta_max, round(beta))))
            now = time.time()
            min_dt = 1.0 / max(1e-3, self._cfg.rate_limit_hz)
            if now - self._last_send_ts < min_dt:
                return
            if self._last_alpha is not None and self._last_beta is not None:
                a = int(self._last_alpha + self._cfg.smooth * (a - self._last_alpha))
                b = int(self._last_beta + self._cfg.smooth * (b - self._last_beta))
            cmd = _format_command(a, b, channel="primary")
            try:
                self._ser.write(cmd.encode("ascii"))
                self._last_send_ts = now
                self._last_alpha, self._last_beta = float(a), float(b)
            except Exception:
                self.disable()

    def set_angles_secondary(self, alpha: float, beta: float) -> None:
        """Directly set angles on the secondary servo pair (A4/A5) using the API channel.
        Applies the same clamping and smoothing logic but keeps independent state/rate limiting.
        """
        with self._lock:
            if not self.enabled or self._ser is None:
                return
            # Apply calibration offsets before clamping
            alpha += self._offset_alpha
            beta += self._offset_beta
            a = int(max(self._cfg.alpha_min, min(self._cfg.alpha_max, round(alpha))))
            b = int(max(self._cfg.beta_min, min(self._cfg.beta_max, round(beta))))
            now = time.time()
            min_dt = 1.0 / max(1e-3, self._cfg.rate_limit_hz)
            if now - self._last_send_ts_secondary < min_dt:
                return
            if self._last_alpha_secondary is not None and self._last_beta_secondary is not None:
                a = int(self._last_alpha_secondary + self._cfg.smooth * (a - self._last_alpha_secondary))
                b = int(self._last_beta_secondary + self._cfg.smooth * (b - self._last_beta_secondary))
            cmd = _format_command(a, b, channel="secondary")
            try:
                self._ser.write(cmd.encode("ascii"))
                self._last_send_ts_secondary = now
                self._last_alpha_secondary, self._last_beta_secondary = float(a), float(b)
            except Exception:
                self.disable()

    def aim(self, x: float, y: float, frame_w: int, frame_h: int) -> None:
        with self._lock:
            if not self.enabled:
                return
            if frame_w <= 0 or frame_h <= 0:
                return
            self._frame_w, self._frame_h = frame_w, frame_h
            cx = max(0.0, min(float(frame_w - 1), float(x)))
            cy = max(0.0, min(float(frame_h - 1), float(y)))
            dx = cx - (frame_w / 2.0)
            dy = cy - (frame_h / 2.0)

            # Apply inversion by flipping the pixel offsets.
            if self._cfg.invert_x:
                dx = -dx
            if self._cfg.invert_y:
                dy = -dy
            
            if abs(dx) < self._cfg.deadzone_px and abs(dy) < self._cfg.deadzone_px:
                return
            
            # Apply gain to reduce movement range
            gain = max(0.0, min(1.0, self._cfg.gain))

            # Determine direction multipliers
            x_direction = -1.0 if self._cfg.invert_x else 1.0
            y_direction = -1.0 if self._cfg.invert_y else 1.0

            # Asymmetric mapping around declared center (alpha_center, beta_center)
            # X: higher alpha -> right
            if dx >= 0:
                right_deg = (self._cfg.alpha_max - self._cfg.alpha_center) * gain
                alpha = self._cfg.alpha_center + (dx / (frame_w / 2.0)) * right_deg
            else:
                left_deg = (self._cfg.alpha_center - self._cfg.alpha_min) * gain
                alpha = self._cfg.alpha_center + (dx / (frame_w / 2.0)) * left_deg
            # Y: higher beta -> up; image y grows down, so use -dy for up
            if dy <= 0:
                up_deg = (self._cfg.beta_max - self._cfg.beta_center) * gain
                beta = self._cfg.beta_center + (-dy / (frame_h / 2.0)) * up_deg
            else:
                down_deg = (self._cfg.beta_center - self._cfg.beta_min) * gain
                beta = self._cfg.beta_center - (dy / (frame_h / 2.0)) * down_deg
            
            # Re-center correction logic if needed, but the above mapping should be absolute from center
            # The previous logic in the snippet was a bit redundant with alpha_offset recalculation.
            # Let's trust the mapping directly to the servo angles.
            
            # Apply optional inversion flags impact on the final angle if the logic above requires it?
            # Actually, the logic:
            # if dx >= 0 (target is right of center) -> we add to alpha_center.
            # if invert_x is True, dx was flipped. So if target is physically right (positive pixel x),
            # dx becomes negative. So we go to 'else' block: alpha < alpha_center.
            # This means 'right' in image -> 'left' in servo (lower alpha).

        self.set_angles(alpha, beta)

    def center(self) -> None:
        with self._lock:
            if not self.enabled or self._ser is None:
                return
            a = int(max(self._cfg.alpha_min, min(self._cfg.alpha_max, self._cfg.alpha_center)))
            b = int(max(self._cfg.beta_min, min(self._cfg.beta_max, self._cfg.beta_center)))
            cmd = _format_command(a, b, channel="primary")
            try:
                self._ser.write(cmd.encode("ascii"))
                self._last_send_ts = time.time()
                self._last_alpha, self._last_beta = float(a), float(b)
            except Exception:
                self.disable()

    def apply_pixel_offset(self, dx_px: float, dy_px: float) -> None:
        """Adjust calibration offsets based on observed pixel error from frame center.
        Positive dx_px means laser needs to move right in image; translate to servo degrees.
        """
        with self._lock:
            if self._frame_w <= 0 or self._frame_h <= 0:
                return
            # Use half-frame mapping around center to compute local slope in deg/px
            half_w = self._frame_w / 2.0
            half_h = self._frame_h / 2.0
            # X slope toward right/left from center
            slope_right = (self._cfg.alpha_max - self._cfg.alpha_center) / max(1.0, half_w)
            slope_left = (self._cfg.alpha_center - self._cfg.alpha_min) / max(1.0, half_w)
            # Y slope toward up/down from center
            slope_up = (self._cfg.beta_max - self._cfg.beta_center) / max(1.0, half_h)
            slope_down = (self._cfg.beta_center - self._cfg.beta_min) / max(1.0, half_h)
            deg_per_px_x = slope_right if dx_px > 0 else slope_left
            # For Y: positive dy_px means point below center -> need to move down -> decrease beta
            deg_per_px_y = slope_up if dy_px < 0 else slope_down
            # If invert axes, the sign flips
            sx = -1.0 if self._cfg.invert_x else 1.0
            sy = -1.0 if self._cfg.invert_y else 1.0
            self._offset_alpha += sx * dx_px * deg_per_px_x
            # Positive dy_px (target below center) should DECREASE beta to move down
            self._offset_beta += sy * (-dy_px) * deg_per_px_y
