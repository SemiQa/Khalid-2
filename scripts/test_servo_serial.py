import argparse
import sys
import time
from typing import Tuple
import random
import platform
import subprocess
import os

try:
    import serial
    from serial.tools import list_ports
except Exception:
    print("pyserial is required. Install with: pip install pyserial", file=sys.stderr)
    raise

CMD_SEP = 'X'


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def format_command(alpha: int, beta: int) -> str:
    alpha = clamp(alpha, 10, 170)  # Arduino expects A in [10,170]
    beta = clamp(beta, 0, 180)     # Arduino expects B in [0,180]
    return f"{alpha}{CMD_SEP}{beta}\n"


def parse_pair(text: str) -> Tuple[int, int]:
    if CMD_SEP not in text:
        raise ValueError("Command must be in format 'A X B' e.g. 10X50")
    a, b = text.split(CMD_SEP, 1)
    return int(a), int(b)

def send_command(port: str, baudrate: int, alpha: int, beta: int, timeout: float = 2.0) -> None:
    cmd = format_command(alpha, beta)
    try:
        with serial.Serial(port=port, baudrate=baudrate, timeout=timeout, write_timeout=0) as ser:
            time.sleep(2.0)
            ser.write(cmd.encode("ascii"))
            time.sleep(0.05)
            while ser.in_waiting:
                line = ser.readline().decode(errors="ignore").strip()
                if line:
                    print(f"<- {line}")
    except PermissionError as e:
        if _try_fix_permissions(port):
            # Retry once after fixing permissions
            return send_command(port, baudrate, alpha, beta, timeout)
        print(_permission_help(port), file=sys.stderr)
        raise
    except serial.SerialException as e:
        # Some SerialException are permission denied too
        if "Permission" in str(e) or "EACCES" in str(e):
            if _try_fix_permissions(port):
                return send_command(port, baudrate, alpha, beta, timeout)
        print(_serial_exception_help(port, e), file=sys.stderr)
        raise

def interactive(port: str, baudrate: int) -> None:
    print("Interactive mode. Type commands like '10X50' or 'quit' to exit.")
    try:
        with serial.Serial(port=port, baudrate=baudrate, timeout=1.0, write_timeout=0) as ser:
            time.sleep(2.0)
            try:
                while True:
                    text = input("> ").strip()
                    if text.lower() in {"q", "quit", "exit"}:
                        break
                    try:
                        alpha, beta = parse_pair(text)
                    except Exception as e:
                        print(f"Invalid input: {e}")
                        continue
                    cmd = format_command(alpha, beta)
                    ser.write(cmd.encode("ascii"))
                    time.sleep(0.02)
                    while ser.in_waiting:
                        print(f"<- {ser.readline().decode(errors='ignore').strip()}")
            except KeyboardInterrupt:
                pass
    except PermissionError as e:
        if _try_fix_permissions(port):
            return interactive(port, baudrate)
        print(_permission_help(port), file=sys.stderr)
        raise
    except serial.SerialException as e:
        if "Permission" in str(e) or "EACCES" in str(e):
            if _try_fix_permissions(port):
                return interactive(port, baudrate)
        print(_serial_exception_help(port, e), file=sys.stderr)
        raise

def _permission_help(port: str) -> str:
    osname = platform.system()
    if osname == "Linux":
        return (
            f"Permission denied opening {port}.\n"
            "Fix options:\n"
            "- Add your user to the 'dialout' group and re-login: sudo usermod -aG dialout $USER\n"
            f"- Temporary (until unplug/reboot): sudo chmod a+rw {port}\n"
            "- Or create a udev rule to set permissions persistently.\n"
        )
    if osname == "Darwin":
        hint = (
            f"Permission denied opening {port}. On macOS use /dev/cu.* for outgoing connections.\n"
            "Run: python servo_serial.py --list to find the correct /dev/cu.usbmodem* or /dev/cu.usbserial* port.\n"
        )
        return hint
    return f"Permission denied opening {port}. Check serial device permissions."

def _serial_exception_help(port: str, err: Exception) -> str:
    osname = platform.system()
    msg = f"Serial error opening {port}: {err}"
    if osname == "Darwin":
        msg += "\nTip: Prefer /dev/cu.* over /dev/tty.*; use --list to discover ports."
    return msg

def _try_fix_permissions(port: str) -> bool:
    """On Linux, try to run 'sudo chmod a+rw <port>' once to fix permissions.
    Returns True if command executed (success or prompted), False if skipped.
    """
    if platform.system() != "Linux":
        return False
    print(f"Attempting to fix permissions: sudo chmod a+rw {port}")
    try:
        # This may prompt for a password in the terminal.
        res = subprocess.run(["sudo", "chmod", "a+rw", port])
        if res.returncode == 0:
            print("Permissions updated. Retrying...")
            time.sleep(0.2)
            return True
        else:
            print("Failed to update permissions (non-zero exit).")
            return False
    except Exception as e:
        print(f"Failed to run sudo chmod: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Control two servos over Arduino serial (format: A X B)")
    random_alpha = random.randint(10, 170)
    random_beta = random.randint(0, 180)
    parser.add_argument("port", nargs="?", help="Serial port (e.g. /dev/tty.usbmodemXXXX or /dev/ttyUSB0)")
    parser.add_argument(
        "pair",
        nargs="?",
        help="Angle pair as A{sep}B, e.g. 10{sep}50".format(sep=CMD_SEP),
        default=f"{random_alpha}{CMD_SEP}{random_beta}"
    )
    parser.add_argument("--baud", type=int, default=9600, help="Baudrate (default 9600)")
    parser.add_argument("--list", action="store_true", help="List available serial ports and exit")
    args = parser.parse_args()

    if args.list:
        ports = list(list_ports.comports())
        if not ports:
            print("No serial ports found.")
        else:
            for p in ports:
                print(f"{p.device}\t{p.description}")
        return

    if not args.port:
        print("Error: missing serial port. Use --list to discover ports.", file=sys.stderr)
        sys.exit(2)

    if args.pair is None:
        interactive(args.port, args.baud)
    else:
        alpha, beta = parse_pair(args.pair)
        send_command(args.port, args.baud, alpha, beta)


if __name__ == "__main__":
    main()
