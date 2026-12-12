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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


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
    proj = config.setdefault("project", {})
    cfg_root = Path(str(proj.get("root_dir", "")))
    if not proj.get("root_dir") or not cfg_root.exists():
        proj["root_dir"] = str(PROJECT_ROOT)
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


def calibrate_camera_focus(
    cap: Optional[cv2.VideoCapture],
    active_source: Optional[str],
    configured_focus: Optional[int] = None,
    min_focus: int = 20,
    max_focus: int = 95,
    step: int = 15,
) -> int:
    """Lock a camera to its sharpest measured focus position."""
    fallback_focus = int(configured_focus) if configured_focus is not None else 45
    if cap is None or not cap.isOpened() or not active_source:
        return fallback_focus

    subprocess.run(
        [
            "v4l2-ctl",
            "-d",
            str(active_source),
            "--set-ctrl",
            "focus_auto=0",
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if configured_focus is not None and int(configured_focus) > 0:
        subprocess.run(
            [
                "v4l2-ctl",
                "-d",
                str(active_source),
                "--set-ctrl",
                f"focus_absolute={int(configured_focus)}",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return int(configured_focus)

    best_focus = min_focus
    best_score = -1.0
    for focus_value in range(min_focus, max_focus + 1, step):
        subprocess.run(
            [
                "v4l2-ctl",
                "-d",
                str(active_source),
                "--set-ctrl",
                f"focus_absolute={focus_value}",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ok = False
        frame: Optional[np.ndarray] = None
        for _ in range(3):
            ok, frame = cap.read()
        if not ok or frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if score > best_score:
            best_score = score
            best_focus = focus_value

    subprocess.run(
        [
            "v4l2-ctl",
            "-d",
            str(active_source),
            "--set-ctrl",
            f"focus_absolute={best_focus}",
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    logger.info(
        "Fokus für %s auf %d eingestellt (Schärfewert %.2f).",
        active_source,
        best_focus,
        best_score,
    )
    return best_focus


class LogitechC920Camera:
    """Steuerungsklasse für die Logitech HD Pro Webcam C920 am Jetson Orin NX.

    Unterstützt Kontextmanager (`with LogitechC920Camera(...) as cam:`),
    automatisches Setzen des MJPG-Formats für 1080p@30fps sowie das Auslesen
    von Qualitätsmetriken (Helligkeit, Kontrast, Schärfe) für das Monitoring.
    """

    def __init__(self, config: Optional[Any] = None) -> None:
        if isinstance(config, (str, Path)):
            self.config = CameraConfig.from_yaml(Path(config))
        elif isinstance(config, CameraConfig):
            self.config = config
        else:
            self.config = CameraConfig.from_yaml()
        self.cap: Optional[cv2.VideoCapture] = None
        self.active_source: Optional[str] = None

    def resolve_device_source(self) -> Any:
        """Ermittelt die beste verfügbare Videoquelle (bevorzugt `/dev/v4l/by-id/`)."""
        by_id_path = Path(self.config.device_path)
        if by_id_path.exists():
            return str(by_id_path)

        # Suche beliebige angeschlossene C920 index0 unter /dev/v4l/by-id/
        by_id_dir = Path("/dev/v4l/by-id")
        if by_id_dir.exists():
            c920_matches = sorted(by_id_dir.glob("*C920*-video-index0"))
            if c920_matches:
                return str(c920_matches[0])
            any_matches = sorted(by_id_dir.glob("*-video-index0"))
            if any_matches:
                return str(any_matches[0])

        fallback_dev = Path(f"/dev/video{self.config.fallback_index}")
        if fallback_dev.exists():
            logger.warning(
                "Stabiler by-id Pfad %s nicht gefunden. Nutze Fallback %s.",
                by_id_path,
                fallback_dev,
            )
            return str(fallback_dev)

        for idx in range(6):
            cand = Path(f"/dev/video{idx}")
            if cand.exists():
                return str(cand)

        return self.config.fallback_index

    def open(self) -> bool:
        """Öffnet die Kamera über V4L2, setzt MJPG, Auflösung und überspringt Warmup-Frames."""
        source = self.resolve_device_source()
        self.cap = cv2.VideoCapture(source, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            logger.error("Kamera konnte unter %s nicht geöffnet werden.", source)
            return False

        self.active_source = str(source)

        # Wichtig bei Logitech C920: ZUERST FOURCC (MJPG) setzen, DANN 1920x1080 und 30 FPS!
        if len(self.config.pixel_format) == 4:
            fourcc = cv2.VideoWriter_fourcc(*self.config.pixel_format)
            self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
        self.cap.set(cv2.CAP_PROP_FPS, float(self.config.fps))

        self._apply_v4l2_controls()
        if self.config.controls.get("focus_auto") == 0:
            self.auto_calibrate_focus()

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

    def auto_calibrate_focus(
        self,
        min_focus: int = 20,
        max_focus: int = 95,
        step: int = 15,
    ) -> int:
        """Ermittelt vollautomatisch den schärfsten Fokuswert (Kontrast-Maximierung).

        Da der eingebaute Hardware-Autofokus (`focus_auto=1`) der Logitech C920
        auf einer einfarbigen, hellen Tischplatte oft auf Unendlich (`0`) springt
        ("Focus Hunting"), scannt diese Funktion bei Bedarf automatisch den
        Nahbereich ab, misst die Kantenschärfe (Sobel-Gradient im Zentrum) und
        rastet den schärfsten Wert fest ein.
        """
        return calibrate_camera_focus(
            self.cap,
            self.active_source,
            configured_focus=self.config.controls.get("focus_absolute"),
            min_focus=min_focus,
            max_focus=max_focus,
            step=step,
        )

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

    def capture_frame(self) -> np.ndarray:
        """Komfortmethode: Liest ein einzelnes BGR-Frame oder wirft RuntimeError."""
        ok, frame = self.read_frame()
        if not ok or frame is None:
            raise RuntimeError("Kamera-Frame konnte nicht gelesen werden.")
        return frame

    def __enter__(self) -> "LogitechC920Camera":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


WebcamC920 = LogitechC920Camera


def compute_frame_stats(frame: np.ndarray) -> Dict[str, float]:
    """Berechnet Bildqualitäts-Kennzahlen (Helligkeit, Kontrast, Laplace-Schärfe)."""
    base = LogitechC920Camera.compute_image_stats(frame)
    base["brightness"] = base["mean_brightness"]
    base["contrast"] = base["std_contrast"]
    base["sharpness"] = base["laplacian_sharpness"]
    return base

