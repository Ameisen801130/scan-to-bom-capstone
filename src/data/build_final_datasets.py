"""Extend the frozen PILOT split with new assembly scenes and build FINAL datasets.

Rules:
- All 80 scenes from reports/pilot_split_manifest.json keep their exact split.
- Only new scenes are split 70% train / 15% val / 15% test with seed=42.
- Top and Side of the same scene always stay in the same split.
- Augmentation is applied ONLY on train, identical to build_pilot_datasets.py.
"""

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


def build_final_datasets(seed: int = 42) -> dict:
    root = Path(__file__).resolve().parents[2]
    raw_dir = root / "data" / "raw_assemblies"
    pilot_manifest_path = root / "reports" / "pilot_split_manifest.json"
    final_manifest_path = root / "reports" / "final_split_manifest.json"
    final_root = root / "data" / "processed_final"

    pilot_manifest = json.loads(pilot_manifest_path.read_text(encoding="utf-8"))
    old_splits = {
        k: list(pilot_manifest["splits"][k]) for k in ("train", "val", "test")
    }
    old_all = set(old_splits["train"]) | set(old_splits["val"]) | set(old_splits["test"])

    all_scenes = list_assembly_scenes(raw_dir)
    missing_old = sorted(old_all - set(all_scenes))
    if missing_old:
        raise RuntimeError(f"Old pilot scenes missing in raw_assemblies: {missing_old}")

    new_scenes = sorted(s for s in all_scenes if s not in old_all)
    if not new_scenes:
        raise RuntimeError("No new scenes found beyond pilot_split_manifest.json")

    rng = random.Random(seed)
    shuffled_new = new_scenes.copy()
    rng.shuffle(shuffled_new)
    n_new = len(shuffled_new)
    n_new_train = int(round(n_new * 0.70))
    n_new_val = (n_new - n_new_train + 1) // 2
    new_splits = {
        "train": sorted(shuffled_new[:n_new_train]),
        "val": sorted(shuffled_new[n_new_train : n_new_train + n_new_val]),
        "test": sorted(shuffled_new[n_new_train + n_new_val :]),
    }

    splits = {
        split: sorted(old_splits[split] + new_splits[split])
        for split in ("train", "val", "test")
    }

    # Strict leakage & preservation assertions
    scene_sets = [set(splits[k]) for k in ("train", "val", "test")]
    assert sum(len(s) for s in scene_sets) == len(all_scenes), "Scene count mismatch"
    assert not (scene_sets[0] & scene_sets[1]), "Overlap between train and val"
    assert not (scene_sets[0] & scene_sets[2]), "Overlap between train and test"
    assert not (scene_sets[1] & scene_sets[2]), "Overlap between val and test"
    for split in ("train", "val", "test"):
        assert set(old_splits[split]).issubset(set(splits[split])), (
            f"Old split {split} was not preserved"
        )

    outputs = {}
    for manifest_view, output_name in VIEWS.items():
        output_dir = final_root / output_name
        if output_dir.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing final dataset: {output_dir}"
            )
        for split in splits:
            (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        outputs[output_name] = output_dir

    view_summaries = {}
    for manifest_view, output_name in VIEWS.items():
        output_dir = outputs[output_name]
        rng_view = random.Random(seed + (0 if manifest_view == "top_down" else 1))
        real_counts = Counter()
        synthetic_counts = Counter()
        label_counts = {split: Counter() for split in splits}

        with tempfile.TemporaryDirectory(prefix=f"stb_final_{output_name}_") as temp_dir:
            temp_root = Path(temp_dir)
            staged = []
            for split, scene_ids in splits.items():
                for scene_id in scene_ids:
                    scene_dir = raw_dir / scene_id
                    scene = json.loads(
                        (scene_dir / "scene.json").read_text(encoding="utf-8")
                    )
                    view = scene["views"][manifest_view]
                    image_src = scene_dir / view["image"]
                    label_src = scene_dir / view["label"]
                    image = cv2.imread(str(image_src))
                    boxes = _parse_yolo_boxes(label_src)
                    if image is None:
                        raise RuntimeError(f"Could not decode {image_src}")
                    if len(boxes) != len(view["bricks"]):
                        raise RuntimeError(
                            f"Box/label mismatch in {scene_id}/{manifest_view}"
                        )

                    stem = f"assembly_final_{scene_id}_{manifest_view}"
                    variants = [(stem + "_original", image, boxes)]
                    if split == "train":
                        variants.append(
                            (
                                stem + "_fliph",
                                cv2.flip(image, 1),
                                [
                                    (cid, 1.0 - cx, cy, bw, bh)
                                    for cid, cx, cy, bw, bh in boxes
                                ],
                            )
                        )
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
                            or cx < 0
                            or cx > 1
                            or cy < 0
                            or cy > 1
                            or bw <= 0
                            or bw > 1
                            or bh <= 0
                            or bh > 1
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
        view_manifest = {
            "view": manifest_view,
            "seed": seed,
            "synthetic_augmentations": [
                "horizontal_flip",
                "brightness",
                "mild_rotation_perspective",
            ],
            "splits": splits,
            "image_counts": image_counts,
            "real_image_counts": dict(real_counts),
            "synthetic_image_counts": dict(synthetic_counts),
            "label_counts": {
                split: {str(cid): int(label_counts[split][cid]) for cid in CLASS_NAMES}
                for split in splits
            },
        }
        (output_dir / "manifest.json").write_text(
            json.dumps(view_manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        view_summaries[output_name] = view_manifest

    scene_origin = {
        sid: ("alt" if sid in old_all else "neu") for sid in sorted(all_scenes)
    }
    final_manifest = {
        "seed": seed,
        "total_scenes": len(all_scenes),
        "old_scenes_count": len(old_all),
        "new_scenes_count": len(new_scenes),
        "splits": splits,
        "old_splits": old_splits,
        "new_splits": new_splits,
        "scenes_marked": {
            split: [
                {"scene_id": sid, "origin": scene_origin[sid]}
                for sid in splits[split]
            ]
            for split in ("train", "val", "test")
        },
        "test_split_usage": "never train or evaluate; reserved for final evaluation only",
    }
    final_manifest_path.write_text(
        json.dumps(final_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "manifest_path": str(final_manifest_path),
        "counts": {k: len(v) for k, v in splits.items()},
        "new_counts": {k: len(v) for k, v in new_splits.items()},
        "top_images": view_summaries["top"]["image_counts"],
        "side_images": view_summaries["side"]["image_counts"],
    }


def main() -> None:
    print(json.dumps(build_final_datasets(seed=42), indent=2))


if __name__ == "__main__":
    main()
