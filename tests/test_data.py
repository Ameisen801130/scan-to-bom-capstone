"""Automatisierte Tests für Baustein 1: Auto-Labeler, Farb-Extraktor, Validierung & Leakage-freien Split."""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.data.auto_labeler import (
    classify_by_aspect_ratio,
    detect_and_prelabel_bricks,
    save_labeled_sample,
)
from src.data.color_extractor import extract_dominant_color_name
from src.data.split import split_dataset_leakage_free
from src.data.validate import validate_raw_dataset


class TestDataEngineeringPhase2(unittest.TestCase):
    """Testet alle Komponenten des Aufnahme-, Labeling- und Daten-Pipelinesystems."""

    @staticmethod
    def _create_synthetic_table_with_bricks() -> np.ndarray:
        """Erzeugt ein synthetisches 1080p-Arbeitsflächenbild mit 3 getrennten LEGO-Steinen.

        - Stein 1 (links oben): Quadratischer `2x2` (80x80 px, AR=1.0) in Rot
        - Stein 2 (Mitte): Rechteckiger `4x2` (160x80 px, AR=2.0) in Gelb
        - Stein 3 (rechts unten): Langer `6x1` (240x40 px, AR=6.0) in Blau
        """
        img = np.full((1080, 1920, 3), 235, dtype=np.uint8)  # Helle Arbeitsfläche

        # 1. Roter 2x2 Stein (BGR: 20, 20, 220)
        cv2.rectangle(img, (200, 200), (280, 280), (20, 20, 220), -1)

        # 2. Gelber 4x2 Stein (BGR: 20, 220, 230)
        cv2.rectangle(img, (700, 450), (860, 530), (20, 220, 230), -1)

        # 3. Blauer 6x1 Stein (BGR: 220, 80, 20)
        cv2.rectangle(img, (1250, 750), (1490, 790), (220, 80, 20), -1)

        return img

    def test_aspect_ratio_classifier_distinguishes_all_three_types(self) -> None:
        """Prüft die geometrische Zuordnung anhand des Seitenverhältnisses."""
        cls_2x2, _ = classify_by_aspect_ratio(1.05)
        cls_4x2, _ = classify_by_aspect_ratio(2.02)
        cls_6x1, _ = classify_by_aspect_ratio(5.85)

        self.assertEqual(cls_2x2, 0)
        self.assertEqual(cls_4x2, 1)
        self.assertEqual(cls_6x1, 2)

    def test_color_extractor_identifies_brick_colors_accurately(self) -> None:
        """Prüft die HSV-basierte Farberkennung als dokumentiertes Zusatzattribut."""
        img = self._create_synthetic_table_with_bricks()
        self.assertEqual(extract_dominant_color_name(img, (200, 200, 280, 280)), "rot")
        self.assertEqual(extract_dominant_color_name(img, (700, 450, 860, 530)), "gelb")
        self.assertEqual(extract_dominant_color_name(img, (1250, 750, 1490, 790)), "blau")

    def test_auto_labeler_detects_and_classifies_multiple_separate_bricks(self) -> None:
        """Prüft, ob einzeln liegende Steine automatisch gefunden und klassifiziert werden."""
        img = self._create_synthetic_table_with_bricks()
        candidates = detect_and_prelabel_bricks(img, forced_class_id=None)

        self.assertEqual(len(candidates), 3)
        detected_classes = [c.class_id for c in candidates]
        self.assertEqual(detected_classes, [0, 1, 2])
        detected_colors = [c.color_name for c in candidates]
        self.assertEqual(detected_colors, ["rot", "gelb", "blau"])

    def test_validate_and_leakage_free_split_pipeline(self) -> None:
        """Prüft die Speicherung, Datenvalidierung und den 0%-Data-Leakage-Split."""
        img = self._create_synthetic_table_with_bricks()
        candidates = detect_and_prelabel_bricks(img, forced_class_id=None)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            raw_dir = tmp_root / "raw"
            proc_dir = tmp_root / "processed"
            val_report_path = tmp_root / "quality.json"
            manifest_path = tmp_root / "manifest.json"

            # Erzeuge 6 verschiedene Szenen, wobei Szene 's001' zwei Aufnahmen hat
            scene_list = ["s001", "s001", "s002", "s003", "s004", "s005", "s006"]
            for idx, s_id in enumerate(scene_list):
                save_labeled_sample(
                    bgr_image=img,
                    candidates=candidates,
                    output_dir=raw_dir,
                    scene_id=s_id,
                    capture_mode=f"mixed_{idx}",
                )

            report = validate_raw_dataset(raw_dir=raw_dir, report_path=val_report_path)
            self.assertTrue(report["passed"])
            self.assertEqual(report["valid_images"], 7)
            self.assertEqual(report["unique_scenes"], 6)
            self.assertEqual(report["class_counts"]["LEGO 2x2"], 7)
            self.assertEqual(report["class_counts"]["LEGO 4x2"], 7)
            self.assertEqual(report["class_counts"]["LEGO 6x1"], 7)

            manifest = split_dataset_leakage_free(
                raw_dir=raw_dir,
                processed_dir=proc_dir,
                manifest_path=manifest_path,
            )
            self.assertTrue(manifest["leakage_check_passed"])

            train_scenes = set(manifest["splits"]["train"]["scene_ids"])
            val_scenes = set(manifest["splits"]["val"]["scene_ids"])
            test_scenes = set(manifest["splits"]["test"]["scene_ids"])

            # Beweis: Keine einzige scene_id darf in mehr als einem Split auftauchen
            self.assertTrue(train_scenes.isdisjoint(val_scenes))
            self.assertTrue(train_scenes.isdisjoint(test_scenes))
            self.assertTrue(val_scenes.isdisjoint(test_scenes))
            self.assertTrue((proc_dir / "yolo" / "dataset.yaml").exists())


if __name__ == "__main__":
    unittest.main()
