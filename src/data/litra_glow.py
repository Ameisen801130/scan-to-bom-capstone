"""Treiber für die Logitech Litra Glow USB-Beleuchtung über Linux `/dev/hidraw*`.

Ermöglicht direktes Ein- und Ausschalten sowie stufenlose Helligkeits- (0–100 %)
und Farbtemperatur-Regelung (2700 K – 6500 K) ohne zusätzliche Systembibliotheken.
"""

from pathlib import Path
from typing import Optional

LITRA_VID = "0000046D"
LITRA_PID = "0000C900"


def find_litra_glow_hidraw() -> Optional[Path]:
    """Sucht den aktuellen `/dev/hidraw*`-Gerätepfad der Logitech Litra Glow."""
    sys_hidraw = Path("/sys/class/hidraw")
    if not sys_hidraw.exists():
        return None
    for entry in sorted(sys_hidraw.iterdir()):
        uevent = entry / "device" / "uevent"
        if not uevent.exists():
            continue
        try:
            text = uevent.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if (
            f"{LITRA_VID}:{LITRA_PID}" in text.upper()
            or "LITRA GLOW" in text.upper()
        ):
            dev_path = Path("/dev") / entry.name
            if dev_path.exists():
                return dev_path
    return None


class LitraGlowController:
    """Steuert die Logitech Litra Glow über 20-Byte HID-Reports."""

    MIN_BRIGHTNESS_RAW = 20
    MAX_BRIGHTNESS_RAW = 250
    MIN_TEMP_K = 2700
    MAX_TEMP_K = 6500

    def __init__(self, device_path: Optional[Path] = None) -> None:
        self.device_path = Path(device_path) if device_path else find_litra_glow_hidraw()

    def is_available(self) -> bool:
        if self.device_path is None or not self.device_path.exists():
            self.device_path = find_litra_glow_hidraw()
        return self.device_path is not None and self.device_path.exists()

    def _send_report(self, payload: bytes) -> None:
        if not self.is_available() or self.device_path is None:
            raise FileNotFoundError(
                "Logitech Litra Glow nicht gefunden (USB-Verbindung prüfen)."
            )
        report = payload.ljust(20, b"\x00")[:20]
        with open(self.device_path, "wb", buffering=0) as dev:
            dev.write(report)

    def turn_on(self) -> None:
        """Schaltet die Litra Glow ein."""
        self._send_report(bytes([0x11, 0xFF, 0x04, 0x1C, 0x01]))

    def turn_off(self) -> None:
        """Schaltet die Litra Glow aus."""
        self._send_report(bytes([0x11, 0xFF, 0x04, 0x1C, 0x00]))

    def set_brightness(self, percent: int) -> None:
        """Setzt die Helligkeit in Prozent (0..100 %)."""
        pct = max(0, min(100, int(percent)))
        raw = int(
            round(
                self.MIN_BRIGHTNESS_RAW
                + (pct / 100.0) * (self.MAX_BRIGHTNESS_RAW - self.MIN_BRIGHTNESS_RAW)
            )
        )
        self._send_report(bytes([0x11, 0xFF, 0x04, 0x4C, 0x00, raw]))

    def set_temperature(self, kelvin: int) -> None:
        """Setzt die Farbtemperatur in Kelvin (2700 K .. 6500 K, in 100-K-Schritten)."""
        k = max(self.MIN_TEMP_K, min(self.MAX_TEMP_K, int(kelvin)))
        hi = (k >> 8) & 0xFF
        lo = k & 0xFF
        self._send_report(bytes([0x11, 0xFF, 0x04, 0x9C, hi, lo]))


if __name__ == "__main__":
    import sys

    ctrl = LitraGlowController()
    if not ctrl.is_available():
        print("Litra Glow nicht gefunden.")
        sys.exit(1)

    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else "on"
    if cmd == "on":
        ctrl.turn_on()
        print(f"Litra Glow EIN ({ctrl.device_path})")
    elif cmd == "off":
        ctrl.turn_off()
        print(f"Litra Glow AUS ({ctrl.device_path})")
    elif cmd == "brightness" and len(sys.argv) > 2:
        ctrl.set_brightness(int(sys.argv[2]))
        print(f"Litra Glow Helligkeit -> {sys.argv[2]}%")
    elif cmd == "temp" and len(sys.argv) > 2:
        ctrl.set_temperature(int(sys.argv[2]))
        print(f"Litra Glow Farbtemperatur -> {sys.argv[2]} K")
    else:
        print("Verwendung: python -m src.data.litra_glow [on|off|brightness <0-100>|temp <2700-6500>]")
