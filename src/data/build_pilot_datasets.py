"""Build grouped top/side PILOT datasets from 80 assembly scenes."""

import json
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.data.assembly_capture import list_assembly_scenes
from src.data.augment_train_split import (
    _format_yolo_boxes,
    _parse_yolo_boxes,
    _warp_perspective_sample,
)


CLASS_NAMES = {0: "LEGO 2x2", 1: "LEGO 4x2", 2: "LEGO 6x1"}
VIEWS = {"top_down": "top", "side": "side"}


def build_pilot_datasets(seed: int = 42) -> dict:
    root = Path(__file__).resolve().parents[2]
    raw_dir = root / "data" / "raw_assemblies"
    pilot_root = root / "data" / "processed_pilot"
    scenes = list_assembly_scenes(raw_dir)
    if len(scenes) != 80:
        raise RuntimeError(f"Expected 80 assembly scenes, found {len(scenes)}")

    rng = random.Random(seed)
    shuffled = scenes.copy()
    rng.shuffle(shuffled)
    train_ids = sorted(shuffled[:56])
    val_ids = sorted(shuffled[56:68])
    test_ids = sorted(shuffled[68:])
    splits = {"train": train_ids, "val": val_ids, "test": test_ids}

    scene_sets = [set(ids) for ids in splits.values()]
    assert sum(map(len, scene_sets)) == len(scenes)
    assert not (scene_sets[0] & scene_sets[1])
    assert not (scene_sets[0] & scene_sets[2])
    assert not (scene_sets[1] & scene_sets[2])

    outputs = {}
    for manifest_view, output_name in VIEWS.items():
        output_dir = pilot_root / output_name
        if output_dir.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing pilot dataset: {output_dir}"
            )
        for split in splits:
            (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        outputs[output_name] = output_dir

    for manifest_view, output_name in VIEWS.items():
        output_dir = outputs[output_name]
        rng_view = random.Random(seed + (0 if manifest_view == "top_down" else 1))
        real_counts = Counter()
        synthetic_counts = Counter()
        label_counts = {split: Counter() for split in splits}

        with tempfile.TemporaryDirectory(prefix=f"stb_pilot_{output_name}_") as temp_dir:
            temp_root = Path(temp_dir)
            staged = []
            for split, scene_ids in splits.items():
                for scene_id in scene_ids:
                    scene_dir = raw_dir / scene_id
                    scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
                    view = scene["views"][manifest_view]
                    image_src = scene_dir / view["image"]
                    label_src = scene_dir / view["label"]
                    image = cv2.imread(str(image_src))
                    boxes = _parse_yolo_boxes(label_src)
                    if image is None:
                        raise RuntimeError(f"Could not decode {image_src}")
                    if len(boxes) != len(view["bricks"]):
                        raise RuntimeError(f"Box/label mismatch in {scene_id}/{manifest_view}")

                    stem = f"assembly80_{scene_id}_{manifest_view}"
                    variants = [(stem + "_original", image, boxes)]
                    if split == "train":
                        variants.append((
                            stem + "_fliph",
                            cv2.flip(image, 1),
                            [(cid, 1.0 - cx, cy, bw, bh) for cid, cx, cy, bw, bh in boxes],
                        ))
                        alpha = rng_view.uniform(0.88, 1.12)
                        beta = rng_view.uniform(-12.0, 12.0)
                        bright = np.clip(
                            image.astype(np.float32) * alpha + beta,
                            0,
                            255,
                        ).astype(np.uint8)
                        variants.append((stem + "_brightness", bright, boxes))
                        tilted, tilted_boxes, _ = _warp_perspective_sample(
                            image, boxes, [], rng_view
                        )
                        variants.append((stem + "_tilt", tilted, tilted_boxes))

                    for variant_stem, variant_image, variant_boxes in variants:
                        if any(
                            cid not in CLASS_NAMES
                            or cx < 0 or cx > 1
                            or cy < 0 or cy > 1
                            or bw <= 0 or bw > 1
                            or bh <= 0 or bh > 1
                            for cid, cx, cy, bw, bh in variant_boxes
                        ):
                            raise RuntimeError(
                                f"Invalid augmented box in {scene_id}/{manifest_view}"
                            )

                        img_dst = output_dir / "images" / split / f"{variant_stem}.jpg"
                        label_dst = output_dir / "labels" / split / f"{variant_stem}.txt"
                        if img_dst.exists() or label_dst.exists():
                            raise FileExistsError(f"Refusing overwrite {img_dst}")

                        img_stage = temp_root / f"{variant_stem}.jpg"
                        label_stage = temp_root / f"{variant_stem}.txt"
                        if not cv2.imwrite(
                            str(img_stage),
                            variant_image,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                        ):
                            raise RuntimeError(f"Could not write {img_stage}")
                        label_stage.write_text(
                            _format_yolo_boxes(variant_boxes),
                            encoding="utf-8",
                        )
                        staged.append((img_stage, img_dst, label_stage, label_dst))

                        real_counts[split] += int(variant_stem.endswith("_original"))
                        if variant_stem != stem + "_original":
                            synthetic_counts[split] += 1
                        for cid, *_ in variant_boxes:
                            label_counts[split][cid] += 1

            try:
                for img_stage, img_dst, label_stage, label_dst in staged:
                    shutil.copy2(img_stage, img_dst)
                    shutil.copy2(label_stage, label_dst)
            except Exception:
                for _, img_dst, _, label_dst in staged:
                    img_dst.unlink(missing_ok=True)
                    label_dst.unlink(missing_ok=True)
                raise

        image_counts = {
            split: len(list((output_dir / "images" / split).glob("*.jpg")))
            for split in splits
        }
        yaml_path = output_dir / "dataset.yaml"
        yaml_path.write_text(
            f"path: {output_dir.resolve()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "names:\n"
            "  0: LEGO 2x2\n"
            "  1: LEGO 4x2\n"
            "  2: LEGO 6x1\n",
            encoding="utf-8",
        )

        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "view": manifest_view,
                    "seed": seed,
                    "synthetic_augmentations": [
                        "horizontal_flip",
                        "brightness",
                        "mild_rotation_perspective",
                    ],
                    "splits": splits,
                    "image_counts": image_counts,
                    "synthetic_train_images": synthetic_counts["train"],
                    "label_counts": {
                        split: {
                            CLASS_NAMES[cid]: count
                            for cid, count in sorted(label_counts[split].items())
                        }
                        for split in splits
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    manifest = {
        "seed": seed,
        "total_scenes": len(scenes),
        "splits": splits,
        "test_split_usage": "never train or evaluate; reserved outside pilot",
    }
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = reports_dir / "pilot_split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "splits": {split: len(ids) for split, ids in splits.items()},
        "outputs": {name: str(path) for name, path in outputs.items()},
        "manifest": str(manifest_path),
    }


if __name__ == "__main__":
    print(json.dumps(build_pilot_datasets(), indent=2))
