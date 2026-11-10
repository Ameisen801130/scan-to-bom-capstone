"""Automatisierte Tests für Konfiguration und Logitech-C920-Kameramodul (Phase 1).

Diese Testsuite ist sowohl mit `unittest` (Standardbibliothek) als auch mit
`pytest` ausführbar und testet:
1. Das korrekte Laden von `configs/config.yaml` (Seed, Kamerapfad, 3 LEGO-Klassen).
2. Die Berechnung der Bildqualitäts- & Drift-Metriken (`compute_image_stats`).
3. Den echten Hardware-Zugriff auf die Logitech C920 am Jetson (sofern angeschlossen).
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.data.camera import (
    DEFAULT_CONFIG_PATH,
    CameraConfig,
    LogitechC920Camera,
    load_config,
)


class TestConfigAndCamera(unittest.TestCase):
    """Testet Konfigurationsintegrität und Kamerafunktionen."""

    def test_load_config_contains_three_lego_classes_and_seed(self) -> None:
        """Prüft, ob die 3 verbindlichen LEGO-Klassen und der Seed definiert sind."""
        cfg = load_config(DEFAULT_CONFIG_PATH)

        self.assertEqual(cfg["project"]["random_seed"], 42)
        self.assertEqual(cfg["project"]["phase"], 1)

        classes = cfg["classes"]
        self.assertEqual(len(classes), 3)
        self.assertEqual(classes[0]["display_name"], "LEGO 2x2")
        self.assertEqual(classes[0]["studs"], 4)
        self.assertEqual(classes[1]["display_name"], "LEGO 4x2")
        self.assertEqual(classes[1]["studs"], 8)
        self.assertEqual(classes[2]["display_name"], "LEGO 6x1")
        self.assertEqual(classes[2]["studs"], 6)

    def test_camera_config_from_yaml_uses_stable_by_id_path(self) -> None:
        """Prüft, ob der stabile `/dev/v4l/by-id/`-Pfad der Logitech C920 geladen wird."""
        cam_cfg = CameraConfig.from_yaml(DEFAULT_CONFIG_PATH)
        self.assertIn("/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920", cam_cfg.device_path)
        self.assertEqual(cam_cfg.pixel_format, "MJPG")
        self.assertEqual(cam_cfg.width, 1920)
        self.assertEqual(cam_cfg.height, 1080)

    def test_compute_image_stats_on_synthetic_frame(self) -> None:
        """Prüft die Berechnung von Helligkeit, Kontrast und Schärfe."""
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_frame[:, 320:] = 200  # Rechte Bildhälfte hell -> definierter Kontrast

        stats = LogitechC920Camera.compute_image_stats(dummy_frame)
        self.assertEqual(stats["height"], 480.0)
        self.assertEqual(stats["width"], 640.0)
        self.assertAlmostEqual(stats["mean_brightness"], 100.0, places=1)
        self.assertAlmostEqual(stats["std_contrast"], 100.0, places=1)
        self.assertGreater(stats["laplacian_sharpness"], 0.0)

    def test_hardware_capture_logitech_c920_full_hd(self) -> None:
        """Hardware-Integrationstest: Nimmt ein echtes 1080p-Bild mit der Logitech C920 auf."""
        cam_cfg = CameraConfig.from_yaml(DEFAULT_CONFIG_PATH)
        if not Path(cam_cfg.device_path).exists() and not Path("/dev/video0").exists():
            self.skipTest("Keine Kamera am System angeschlossen.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            with LogitechC920Camera(cam_cfg) as cam:
                saved_path, stats = cam.capture_and_save(
                    output_dir=Path(tmp_dir), prefix="test_c920"
                )
                self.assertTrue(saved_path.exists())
                self.assertGreater(saved_path.stat().st_size, 10_000)
                self.assertEqual(stats["width"], 1920.0)
                self.assertEqual(stats["height"], 1080.0)


if __name__ == "__main__":
    unittest.main()

