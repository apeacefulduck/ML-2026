"""ESP32-S3 minimum viraj ve kalkis PWM kalibrasyon araci.

test.jetson.ino uzerindeki M,sol,sag ve X seri protokolunu kullanir.
Jetson (Linux/SSH) ve Windows terminalinde ek GUI kutuphanesi gerektirmeden calisir.

Kontroller:
    W       : PWM degerini +step (varsayilan +5) artir
    S       : PWM degerini -step (varsayilan -5) azalt
    1       : DUZ mod    (M, pwm, pwm)
    2       : SOL viraj  (M, ic_pwm, pwm)
    3       : SAG viraj  (M, pwm, ic_pwm)
    4       : TANK SOL   (M, -pwm, pwm)
    5       : TANK SAG   (M, pwm, -pwm)
    X / Bosluk : Acil durdur (PWM = 0, X gonder)
    Q       : Motorlari durdur ve cik
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional, Tuple

import serial

if os.name == "nt":
    import msvcrt
else:
    import select
    import termios
    import tty


MODES = {
    "1": "DUZ",
    "2": "SOL_VIRAJ",
    "3": "SAG_VIRAJ",
    "4": "TANK_SOL",
    "5": "TANK_SAG",
}


class RawKeyReader:
    """Non-blocking single-key reader for Windows and Linux/Jetson terminals."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._old_term = None

    def __enter__(self) -> "RawKeyReader":
        if os.name != "nt" and sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
            self._old_term = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._fd is not None and self._old_term is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)

    def read_key(self) -> Optional[str]:
        if os.name == "nt":
            if not msvcrt.kbhit():
                return None
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0") and msvcrt.kbhit():
                _ = msvcrt.getwch()
                return None
            return ch
        if self._fd is None:
            return None
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return None
        return sys.stdin.read(1)


def compute_pwms(mode: str, pwm: int, inner_ratio: float) -> Tuple[int, int, str]:
    """Compute (left_pwm, right_pwm, serial_cmd) for the selected test mode."""
    if pwm <= 0:
        return 0, 0, "X"

    inner = int(round(pwm * inner_ratio))
    if mode == "DUZ":
        return pwm, pwm, f"M,{pwm},{pwm}"
    if mode == "SOL_VIRAJ":
        return inner, pwm, f"M,{inner},{pwm}"
    if mode == "SAG_VIRAJ":
        return pwm, inner, f"M,{pwm},{inner}"
    if mode == "TANK_SOL":
        return -pwm, pwm, f"M,{-pwm},{pwm}"
    if mode == "TANK_SAG":
        return pwm, -pwm, f"M,{pwm},{-pwm}"
    return 0, 0, "X"


def print_status(mode: str, pwm: int, left_pwm: int, right_pwm: int, inner_ratio: float) -> None:
    print(
        f"[MOD: {mode:9s}] PWM: {pwm:3d} | Sol/Sag: {left_pwm:4d} / {right_pwm:4d} "
        f"(ic oran: {inner_ratio:.2f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ESP32-S3 PWM_min ve viraj kalibrasyon testi.")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="ESP32 seri portu.")
    parser.add_argument("--baud", type=int, default=115200, help="Seri baud hizi.")
    parser.add_argument("--step", type=int, default=5, help="W/S ile PWM artis/azalis adimi.")
    parser.add_argument("--start-pwm", type=int, default=0, help="Baslangic PWM degeri (0-255).")
    parser.add_argument(
        "--inner-ratio",
        type=float,
        default=0.15,
        help="SOL/SAG viraj modunda ic teker PWM orani (0.0 - 1.0).",
    )
    parser.add_argument("--dry-run", action="store_true", help="ESP32 olmadan sadece konsol testi.")
    args = parser.parse_args()

    ser: Optional[serial.Serial] = None
    if not args.dry_run:
        ser = serial.Serial(args.port, args.baud, timeout=0.05)
        time.sleep(1.2)
        ser.reset_input_buffer()

    mode = "SOL_VIRAJ"
    pwm = max(0, min(255, args.start_pwm))

    print("============================================================")
    print("  PWM_MIN KALIBRASYON ARACI (test.jetson.ino uyumlu)")
    print("============================================================")
    print("  W : PWM +%-2d  |  S : PWM -%-2d  |  X / Bosluk : DUR (0)" % (args.step, args.step))
    print("  1 : DUZ      |  2 : SOL_VIRAJ  |  3 : SAG_VIRAJ")
    print("  4 : TANK_SOL |  5 : TANK_SAG   |  Q : CIKIS")
    print("============================================================")

    left_pwm, right_pwm, serial_cmd = compute_pwms(mode, pwm, args.inner_ratio)
    print_status(mode, pwm, left_pwm, right_pwm, args.inner_ratio)

    last_send = 0.0
    send_interval = 0.10  # test.jetson.ino KOMUT_TIMEOUT_MS=500 oldugu icin 10Hz gonderim

    try:
        with RawKeyReader() as keys:
            while True:
                key = keys.read_key()
                changed = False

                if key is not None:
                    k = key.upper()
                    if k == "Q":
                        break
                    if k == "W":
                        pwm = min(255, pwm + args.step)
                        changed = True
                    elif k == "S":
                        pwm = max(0, pwm - args.step)
                        changed = True
                    elif k in ("X", " "):
                        pwm = 0
                        changed = True
                    elif k in MODES:
                        mode = MODES[k]
                        changed = True

                left_pwm, right_pwm, serial_cmd = compute_pwms(mode, pwm, args.inner_ratio)

                if changed:
                    print_status(mode, pwm, left_pwm, right_pwm, args.inner_ratio)

                now = time.monotonic()
                if ser is not None and (changed or (now - last_send >= send_interval)):
                    ser.write((serial_cmd + "\n").encode("ascii"))
                    last_send = now

                if ser is not None and ser.in_waiting > 0:
                    while ser.in_waiting > 0:
                        line = ser.readline().decode("utf-8", errors="ignore").strip()
                        if line and ("DURDU" in line or "HATA" in line or "ENGELLENDI" in line):
                            print(f"[ESP32] {line}")

                time.sleep(0.02)
    finally:
        if ser is not None:
            try:
                ser.write(b"X\n")
                ser.flush()
            finally:
                ser.close()
        print("\nMotorlar durduruldu, cikis yapildi.")


if __name__ == "__main__":
    main()
