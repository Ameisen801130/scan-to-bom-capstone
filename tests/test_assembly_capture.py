import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.data.assembly_capture import save_assembly_pair


class TestAssemblyCapture(unittest.TestCase):
    @staticmethod
    def _inventory():
        return [
            {"brick_id": "B1", "class_id": 0, "color_name": "rot"},
            {"brick_id": "B2", "class_id": 1, "color_name": "gelb"},
            {"brick_id": "B3", "class_id": 2, "color_name": "blau"},
        ]

    @staticmethod
    def _frames():
        return {
            "top_down": np.full((100, 200, 3), 235, dtype=np.uint8),
            "side": np.full((100, 200, 3), 220, dtype=np.uint8),
        }

    @staticmethod
    def _views():
        return {
            "top_down": {
                "visibility": {
                    "B1": "visible",
                    "B2": "visible",
                    "B3": "visible",
                },
                "bricks": [
                    {"brick_id": "B1", "x1": 5, "y1": 5, "x2": 45, "y2": 45},
                    {"brick_id": "B2", "x1": 60, "y1": 10, "x2": 110, "y2": 40},
                    {"brick_id": "B3", "x1": 120, "y1": 20, "x2": 190, "y2": 35},
                ],
            },
            "side": {
                "visibility": {
                    "B1": "visible",
                    "B2": "hidden",
                    "B3": "visible",
                },
                "bricks": [
                    {"brick_id": "B1", "x1": 8, "y1": 20, "x2": 45, "y2": 60},
                    {"brick_id": "B3", "x1": 100, "y1": 10, "x2": 190, "y2": 30},
                ],
            },
        }

    def test_saves_paired_labels_and_visibility_separately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = save_assembly_pair(
                Path(tmp),
                "s20261209_140000_001",
                self._frames(),
                self._inventory(),
                self._views(),
            )
            scene_dir = Path(result["scene_dir"])
            manifest = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
            side_labels = (scene_dir / manifest["views"]["side"]["label"]).read_text(
                encoding="utf-8"
            )

            self.assertEqual(result["scene_count"], 1)
            self.assertEqual(len(side_labels.strip().splitlines()), 2)
            self.assertEqual(
                manifest["views"]["side"]["visibility"]["B2"], "hidden"
            )
            self.assertEqual(
                [brick["brick_id"] for brick in manifest["views"]["side"]["bricks"]],
                ["B1", "B3"],
            )

    def test_rejects_box_for_hidden_component(self) -> None:
        views = self._views()
        views["side"]["bricks"].append(
            {"brick_id": "B2", "x1": 50, "y1": 10, "x2": 90, "y2": 40}
        )

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "darf keine Box haben"):
                save_assembly_pair(
                    Path(tmp),
                    "s20261209_140000_002",
                    self._frames(),
                    self._inventory(),
                    views,
                )

    def test_rejects_visible_component_without_box(self) -> None:
        views = self._views()
        views["top_down"]["bricks"] = views["top_down"]["bricks"][:-1]

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "sichtbar markiert"):
                save_assembly_pair(
                    Path(tmp),
                    "s20261209_140000_003",
                    self._frames(),
                    self._inventory(),
                    views,
                )


if __name__ == "__main__":
    unittest.main()
