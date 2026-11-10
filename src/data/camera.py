"""Kamera-Anbindung und Konfigurations-Loader für die Logitech HD Pro Webcam C920.

Dieses Modul stellt eine robuste, auf den NVIDIA Jetson Orin NX abgestimmte
Schnittstelle zur Bildaufnahme über Video4Linux2 (V4L2) und OpenCV bereit.
Es bevorzugt den stabilen Gerätepfad über `/dev/v4l/by-id/`, damit sich die
Kamerazuordnung auch nach einem Neustart oder Umstecken nicht verschiebt.
"""

from dataclasses import dataclass, field
from datetime import datetime
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import subprocess

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("/home/phwt/Desktop/STB/configs/config.yaml")


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Lädt die zentrale YAML-Konfigurationsdatei des STB-Projekts.

    Args:
        config_path: Optionaler Pfad zur `config.yaml`. Falls `None`, wird
            der Standardpfad `/home/phwt/Desktop/STB/configs/config.yaml` genutzt.

    Returns:
        Dictionary mit allen Projekt-, Hardware-, Kamera- und Klassenparametern.

    Raises:
        FileNotFoundError: Wenn die Konfigurationsdatei nicht existiert.
    """
    target_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Konfigurationsdatei nicht gefunden: {target_path}")

    with target_path.open("r", encoding="utf-8") as handle:
        config: Dict[str, Any] = yaml.safe_load(handle)
    return config


@dataclass
class CameraConfig:
    """Typisierte Konfiguration für die Logitech HD Pro Webcam C920."""

    device_path: str = (
        "/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_E351132F-video-index0"
    )
    fallback_index: int = 0
    pixel_format: str = "MJPG"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    warmup_frames: int = 5
    controls: Dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, config_path: Optional[Path] = None) -> "CameraConfig":
        """Erzeugt eine `CameraConfig`-Instanz direkt aus der `config.yaml`."""
        full_cfg = load_config(config_path)
        cam_cfg = full_cfg.get("camera", {})
        return cls(
            device_path=str(cam_cfg.get("device_path", cls.device_path)),
            fallback_index=int(cam_cfg.get("fallback_index", cls.fallback_index)),
            pixel_format=str(cam_cfg.get("pixel_format", cls.pixel_format)),
            width=int(cam_cfg.get("width", cls.width)),
            height=int(cam_cfg.get("height", cls.height)),
            fps=int(cam_cfg.get("fps", cls.fps)),
            warmup_frames=int(cam_cfg.get("warmup_frames", cls.warmup_frames)),
            controls=dict(cam_cfg.get("controls", {})),
        )


class LogitechC920Camera:
    """Steuerungsklasse für die Logitech HD Pro Webcam C920 am Jetson Orin NX.

    Unterstützt Kontextmanager (`with LogitechC920Camera(...) as cam:`),
    automatisches Setzen des MJPG-Formats für 1080p@30fps sowie das Auslesen
    von Qualitätsmetriken (Helligkeit, Kontrast, Schärfe) für das Monitoring.
    """

    def __init__(self, config: Optional[CameraConfig] = None) -> None:
        self.config = config or CameraConfig.from_yaml()
        self.cap: Optional[cv2.VideoCapture] = None
        self.active_source: Optional[str] = None

    def resolve_device_source(self) -> Any:
        """Ermittelt die beste verfügbare Videoquelle (bevorzugt `/dev/v4l/by-id/`)."""
        by_id_path = Path(self.config.device_path)
        if by_id_path.exists():
            return str(by_id_path)

        fallback_dev = Path(f"/dev/video{self.config.fallback_index}")
        if fallback_dev.exists():
            logger.warning(
                "Stabiler by-id Pfad %s nicht gefunden. Nutze Fallback %s.",
                by_id_path,
                fallback_dev,
            )
            return str(fallback_dev)

        return self.config.fallback_index

    def open(self) -> bool:
        """Öffnet die Kamera über V4L2, setzt MJPG, Auflösung und überspringt Warmup-Frames."""
        source = self.resolve_device_source()
        self.cap = cv2.VideoCapture(source, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            logger.error("Kamera konnte unter %s nicht geöffnet werden.", source)
            return False

        self.active_source = str(source)

        # Wichtig bei Logitech C920: ZUERST FOURCC (MJPG) setzen, DANN 1920x1080!
        if len(self.config.pixel_format) == 4:
            fourcc = cv2.VideoWriter_fourcc(*self.config.pixel_format)
            self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
        self.cap.set(cv2.CAP_PROP_FPS, float(self.config.fps))

        self._apply_v4l2_controls()

        # Erste Frames verwerfen, damit Belichtung/Sensor eingeschwungen sind
        for _ in range(max(0, self.config.warmup_frames)):
            self.cap.read()

        return True

    def _apply_v4l2_controls(self) -> None:
        """Wendet optionale Hardware-Steuerparameter (z. B. Fokus) über v4l2-ctl an."""
        if not self.config.controls or not self.active_source:
            return

        if not str(self.active_source).startswith("/dev/"):
            return

        # Fokus-Automatik muss vor focus_absolute gesetzt werden
        ordered_keys = sorted(
            self.config.controls.keys(),
            key=lambda k: 0 if "auto" in k else 1,
        )
        for ctrl_name in ordered_keys:
            ctrl_val = self.config.controls[ctrl_name]
            try:
                subprocess.run(
                    [
                        "v4l2-ctl",
                        "-d",
                        str(self.active_source),
                        "--set-ctrl",
                        f"{ctrl_name}={ctrl_val}",
                    ],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                )
            except Exception as exc:  # pragma: no cover
                logger.debug("v4l2-ctl Steuerung %s fehlgeschlagen: %s", ctrl_name, exc)

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Liest ein einzelnes BGR-Einzelbild von der geöffneten Kamera."""
        if self.cap is None or not self.cap.isOpened():
            if not self.open():
                return False, None

        assert self.cap is not None
        success, frame = self.cap.read()
        if not success or frame is None or frame.size == 0:
            logger.error("Fehler beim Lesen eines Kamera-Frames.")
            return False, None

        return True, frame

    @staticmethod
    def compute_image_stats(frame: np.ndarray) -> Dict[str, float]:
        """Berechnet Basis-Bildstatistiken für Qualitätsprüfung und Drift-Monitoring.

        Args:
            frame: BGR-Bildarray der Form (H, W, 3).

        Returns:
            Dictionary mit Helligkeit, Kontrast (Standardabweichung) und
            Laplace-Schärfe.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Leeres Bild übergeben.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        mean_brightness = float(np.mean(gray))
        std_contrast = float(np.std(gray))
        laplacian_sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        return {
            "height": float(frame.shape[0]),
            "width": float(frame.shape[1]),
            "mean_brightness": round(mean_brightness, 2),
            "std_contrast": round(std_contrast, 2),
            "laplacian_sharpness": round(laplacian_sharpness, 2),
        }

    def capture_and_save(
        self,
        output_dir: Path,
        prefix: str = "capture",
    ) -> Tuple[Path, Dict[str, float]]:
        """Nimmt ein Einzelbild auf, speichert es verlustarm ab und liefert Bildmetriken."""
        success, frame = self.read_frame()
        if not success or frame is None:
            raise RuntimeError(
                "Bildaufnahme mit der Logitech C920 fehlgeschlagen. "
                "Bitte Kameraverbindung prüfen."
            )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        file_path = output_dir / f"{prefix}_{timestamp}.jpg"

        written = cv2.imwrite(
            str(file_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        )
        if not written:
            raise IOError(f"Bild konnte nicht unter {file_path} gespeichert werden.")

        stats = self.compute_image_stats(frame)
        return file_path, stats

    def release(self) -> None:
        """Gibt die Kameraressource sauber wieder frei."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "LogitechC920Camera":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

