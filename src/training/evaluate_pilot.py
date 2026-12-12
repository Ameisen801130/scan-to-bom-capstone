"""Evaluate PILOT weights on VAL only and fuse top/side BOM counts."""

import json
import time
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from src.bom.fusion import fuse_bom_max
from src.models.torchvision_nms_patch import apply_torchvision_nms_patch


CLASS_IDS = (0, 1, 2)
CLASS_NAMES = {0: "LEGO 2x2", 1: "LEGO 4x2", 2: "LEGO 6x1"}


def benchmark(model: YOLO, images_dir: Path) -> dict:
    images = sorted((images_dir / "val").glob("*.jpg"))
    if not images:
        raise RuntimeError(f"No VAL images in {images_dir}")
    if images[0].name.endswith("_original.jpg"):
        pass

    for image_path in images[:10]:
        model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            iou=0.45,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )

    warmup_count = min(10, len(images))
    for image_path in images[:warmup_count]:
        model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            iou=0.45,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )

    timings = []
    for image_path in images:
        started = time.perf_counter()
        model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            iou=0.45,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )
        timings.append((time.perf_counter() - started) * 1000.0)
    return {
        "warmup_images": warmup_count,
        "measured_images": len(timings),
        "mean_ms": round(sum(timings) / len(timings), 2),
        "maximum_ms": round(max(timings), 2),
    }


def predict_counts(model: YOLO, image_path: Path) -> dict:
    result = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.25,
        iou=0.45,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )[0]
    counts = Counter()
    boxes = result.boxes
    if boxes is not None:
        for class_id in boxes.cls.cpu().tolist():
            counts[int(class_id)] += 1
    return {class_id: counts[class_id] for class_id in CLASS_IDS}


def count_mae(expected: dict, actual: dict) -> int:
    return sum(
        abs(int(expected.get(class_id, 0)) - int(actual.get(class_id, 0)))
        for class_id in CLASS_IDS
    )


def evaluate_pilot(root: Path) -> dict:
    apply_torchvision_nms_patch()
    split_manifest = json.loads(
        (root / "reports" / "pilot_split_manifest.json").read_text(encoding="utf-8")
    )
    val_ids = split_manifest["splits"]["val"]
    assert set(val_ids).isdisjoint(set(split_manifest["splits"]["train"]))
    assert set(val_ids).isdisjoint(set(split_manifest["splits"]["test"]))

    top_model = YOLO(str(root / "models" / "pilot" / "top_best.pt"))
    side_model = YOLO(str(root / "models" / "pilot" / "side_best.pt"))

    top_bench = benchmark(top_model, root / "data" / "processed_pilot" / "top" / "images")
    side_bench = benchmark(side_model, root / "data" / "processed_pilot" / "side" / "images")

    top_root = root / "data" / "processed_pilot" / "top" / "images" / "val"
    side_root = root / "data" / "processed_pilot" / "side" / "images" / "val"

    top_total_mae = side_total_mae = fused_total_mae = 0
    top_exact = side_exact = fused_exact = 0
    wrong_scenes = []

    for scene_id in val_ids:
        scene_dir = root / "data" / "raw_assemblies" / scene_id
        scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
        expected = Counter()
        for item in scene["inventory"]:
            expected[int(item["class_id"])] += 1
        expected_counts = {class_id: expected[class_id] for class_id in CLASS_IDS}

        top_candidates = sorted(top_root.glob(f"assembly80_{scene_id}_top_down_original.jpg"))
        side_candidates = sorted(side_root.glob(f"assembly80_{scene_id}_side_original.jpg"))
        if len(top_candidates) != 1 or len(side_candidates) != 1:
            raise RuntimeError(
                f"Expected one original VAL image per view for {scene_id}"
            )
        top_counts = predict_counts(top_model, top_candidates[0])
        side_counts = predict_counts(side_model, side_candidates[0])
        fused_counts = fuse_bom_max(top_counts, side_counts)

        top_mae = count_mae(expected_counts, top_counts)
        side_mae = count_mae(expected_counts, side_counts)
        fused_mae = count_mae(expected_counts, fused_counts)
        top_total_mae += top_mae
        side_total_mae += side_mae
        fused_total_mae += fused_mae
        top_exact += top_counts == expected_counts
        side_exact += side_counts == expected_counts
        fused_exact += fused_counts == expected_counts

        if fused_counts != expected_counts:
            wrong_scenes.append({
                "scene_id": scene_id,
                "expected": expected_counts,
                "top": top_counts,
                "side": side_counts,
                "fused": fused_counts,
            })

    scene_count = len(val_ids)

    def stats(exact: int, mae: int) -> dict:
        return {
            "exact_bom_rate": round(exact / max(1, scene_count), 4),
            "count_mae_per_scene": round(mae / max(1, scene_count), 4),
        }

    report = {
        "split": "val",
        "test_split_used": False,
        "scene_count": scene_count,
        "top": stats(top_exact, top_total_mae),
        "side": stats(side_exact, side_total_mae),
        "top_plus_side_max": stats(fused_exact, fused_total_mae),
        "wrong_scenes_for_fusion": wrong_scenes,
        "benchmark": {
            "top": top_bench,
            "side": side_bench,
        },
    }
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "pilot_fusion_val.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    import os
    root = Path(__file__).resolve().parents[2]
    print(json.dumps(evaluate_pilot(root), indent=2))
