import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.data.assembly_capture import (
    list_assembly_scenes,
    load_assembly_pair,
    save_assembly_pair,
    update_assembly_pair,
)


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

    def test_saves_multiple_bricks_of_the_same_class(self) -> None:
        inventory = self._inventory() + [
            {"brick_id": "B4", "class_id": 0, "color_name": "orange"}
        ]
        views = self._views()
        views["top_down"]["visibility"]["B4"] = "visible"
        views["top_down"]["bricks"].append(
            {"brick_id": "B4", "x1": 10, "y1": 55, "x2": 45, "y2": 90}
        )
        views["side"]["visibility"]["B4"] = "hidden"

        with tempfile.TemporaryDirectory() as tmp:
            result = save_assembly_pair(
                Path(tmp),
                "s20261209_140000_006",
                self._frames(),
                inventory,
                views,
            )

            scene_dir = Path(result["scene_dir"])
            manifest = json.loads(
                (scene_dir / "scene.json").read_text(encoding="utf-8")
            )
            top_labels = (
                scene_dir / manifest["views"]["top_down"]["label"]
            ).read_text(encoding="utf-8").splitlines()
            side_labels = (
                scene_dir / manifest["views"]["side"]["label"]
            ).read_text(encoding="utf-8").splitlines()

            self.assertEqual(len(manifest["inventory"]), 4)
            self.assertEqual(len(top_labels), 4)
            self.assertEqual(len(side_labels), 2)
            self.assertEqual(manifest["views"]["side"]["visibility"]["B4"], "hidden")

    def test_accepts_free_inventory_without_each_class(self) -> None:
        inventory = self._inventory()
        inventory = [inventory[0]]
        views = {
            "top_down": {
                "visibility": {"B1": "visible"},
                "bricks": [{"brick_id": "B1", "x1": 5, "y1": 5, "x2": 45, "y2": 45}],
            },
            "side": {
                "visibility": {"B1": "visible"},
                "bricks": [{"brick_id": "B1", "x1": 8, "y1": 20, "x2": 45, "y2": 60}],
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            result = save_assembly_pair(
                Path(tmp),
                "s20261209_140000_007",
                self._frames(),
                inventory,
                views,
            )
            scene_dir = Path(result["scene_dir"])
            manifest = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["inventory"]), 1)
            self.assertEqual(manifest["inventory"][0]["brick_id"], "B1")

    def test_rejects_inventory_over_maximum_size(self) -> None:
        inventory = self._inventory() + [
            {"brick_id": f"B{number}", "class_id": (number - 1) % 3, "color_name": "rot"}
            for number in range(4, 14)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "1 bis 12"):
                save_assembly_pair(
                    Path(tmp),
                    "s20261209_140000_008",
                    self._frames(),
                    inventory,
                    self._views(),
                )

    def test_updates_existing_labels_without_changing_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp)
            scene_id = "s20261209_140000_004"
            saved = save_assembly_pair(
                dataset_dir,
                scene_id,
                self._frames(),
                self._inventory(),
                self._views(),
            )
            scene_dir = Path(saved["scene_dir"])
            image_paths = [
                scene_dir / info["image"]
                for info in json.loads(
                    (scene_dir / "scene.json").read_text(encoding="utf-8")
                )["views"].values()
            ]
            original_images = [path.read_bytes() for path in image_paths]
            updated_inventory = self._inventory()
            updated_inventory[0]["color_name"] = "orange"
            updated_views = self._views()
            updated_views["top_down"]["bricks"][0] = {
                "brick_id": "B1",
                "x1": 10,
                "y1": 10,
                "x2": 50,
                "y2": 50,
            }

            result = update_assembly_pair(
                dataset_dir, scene_id, updated_inventory, updated_views
            )

            manifest = json.loads(
                (scene_dir / "scene.json").read_text(encoding="utf-8")
            )
            top_view = manifest["views"]["top_down"]
            top_metadata = json.loads(
                (scene_dir / Path(top_view["image"]).with_suffix(".json").name)
                .read_text(encoding="utf-8")
            )
            yolo_labels = (scene_dir / top_view["label"]).read_text(
                encoding="utf-8"
            ).splitlines()
            segmentation_labels = (
                scene_dir / Path(top_view["image"]).with_suffix(".seg.txt").name
            ).read_text(encoding="utf-8").splitlines()
            frames, loaded_manifest = load_assembly_pair(dataset_dir, scene_id)

            self.assertEqual(result["scene_count"], 1)
            self.assertEqual(list_assembly_scenes(dataset_dir), [scene_id])
            self.assertEqual([path.read_bytes() for path in image_paths], original_images)
            self.assertEqual(top_view["bricks"][0]["bbox_xyxy"], [10, 10, 50, 50])
            self.assertEqual(manifest["inventory"][0]["color_name"], "orange")
            self.assertEqual(top_metadata["visibility"], top_view["visibility"])
            self.assertEqual(len(yolo_labels), 3)
            self.assertEqual(len(segmentation_labels), 3)
            self.assertEqual(set(frames), {"top_down", "side"})
            self.assertEqual(loaded_manifest["scene_id"], scene_id)

    def test_invalid_update_leaves_saved_scene_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp)
            scene_id = "s20261209_140000_005"
            saved = save_assembly_pair(
                dataset_dir,
                scene_id,
                self._frames(),
                self._inventory(),
                self._views(),
            )
            scene_dir = Path(saved["scene_dir"])
            manifest_path = scene_dir / "scene.json"
            original_manifest = manifest_path.read_bytes()
            invalid_views = self._views()
            invalid_views["top_down"]["bricks"] = invalid_views["top_down"][
                "bricks"
            ][:-1]

            with self.assertRaisesRegex(ValueError, "sichtbar markiert"):
                update_assembly_pair(
                    dataset_dir, scene_id, self._inventory(), invalid_views
                )

            self.assertEqual(manifest_path.read_bytes(), original_manifest)
            self.assertEqual(list_assembly_scenes(dataset_dir), [scene_id])


if __name__ == "__main__":
    unittest.main()
