"""Evaluate PILOT vs CANDIDATE models on VAL only (all Val scenes & 12 old Val scenes).

Never touches the TEST split. Saves results to reports/final_val_comparison.json.
"""

import json
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import torch
from ultralytics import YOLO

from src.bom.fusion_status import CLASS_IDS, CLASS_NAMES, fuse_bom_with_status
from src.models.baseline import DetectionResult
from src.models.torchvision_nms_patch import apply_torchvision_nms_patch


def _expected_counts(scene: dict) -> Dict[int, int]:
    counts = {cid: 0 for cid in CLASS_IDS}
    for item in scene.get("inventory", []):
        cid = int(item["class_id"])
        if cid in counts:
            counts[cid] += int(item.get("quantity", 1))
    return counts


def _predict_detections(
    model: YOLO,
    image_path: Path,
    conf: float = 0.25,
    iou: float = 0.45,
) -> List[DetectionResult]:
    res = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=conf,
        iou=iou,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )[0]
    dets: List[DetectionResult] = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy_arr = res.boxes.xyxy.cpu().numpy()
        conf_arr = res.boxes.conf.cpu().numpy()
        cls_arr = res.boxes.cls.cpu().numpy()
        for xyxy, cf, cls_val in zip(xyxy_arr, conf_arr, cls_arr):
            cid = int(round(float(cls_val)))
            if cid not in CLASS_NAMES:
                continue
            bbox = (
                int(round(float(xyxy[0]))),
                int(round(float(xyxy[1]))),
                int(round(float(xyxy[2]))),
                int(round(float(xyxy[3]))),
            )
            dets.append(
                DetectionResult(
                    class_id=cid,
                    class_name=CLASS_NAMES[cid],
                    confidence=round(float(cf), 4),
                    bbox_xyxy=bbox,
                    color_name="unbekannt",
                )
            )
    return dets


def _count_mae(expected: Dict[int, int], actual: Dict[int, int]) -> int:
    return sum(
        abs(int(expected.get(cid, 0)) - int(actual.get(cid, 0)))
        for cid in CLASS_IDS
    )


def _eval_detection_metrics(model: YOLO, dataset_yaml: Path) -> dict:
    metrics = model.val(
        data=str(dataset_yaml),
        split="val",
        imgsz=640,
        batch=4,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )
    return {
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
    }


def _eval_bom_subset(
    top_model: YOLO,
    side_model: YOLO,
    raw_dir: Path,
    scene_ids: Sequence[str],
    conf: float = 0.25,
    review_conf: float = 0.70,
) -> dict:
    n = len(scene_ids)
    top_exact = 0
    side_exact = 0
    fused_exact = 0
    top_mae_sum = 0
    side_mae_sum = 0
    fused_mae_sum = 0
    yellow_count = 0
    false_green_count = 0
    wrong_scenes = []

    for sid in scene_ids:
        scene_dir = raw_dir / sid
        scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
        expected = _expected_counts(scene)

        top_img = scene_dir / scene["views"]["top_down"]["image"]
        side_img = scene_dir / scene["views"]["side"]["image"]

        top_dets = _predict_detections(top_model, top_img, conf=conf)
        side_dets = _predict_detections(side_model, side_img, conf=conf)

        fusion = fuse_bom_with_status(top_dets, side_dets, review_conf=review_conf)
        c_top = fusion["counts_top"]
        c_side = fusion["counts_side"]
        c_fused = fusion["counts"]

        top_err = _count_mae(expected, c_top)
        side_err = _count_mae(expected, c_side)
        fused_err = _count_mae(expected, c_fused)

        top_mae_sum += top_err
        side_mae_sum += side_err
        fused_mae_sum += fused_err

        top_exact += int(top_err == 0)
        side_exact += int(side_err == 0)
        fused_exact += int(fused_err == 0)

        is_yellow = fusion["ampel"] == "gelb"
        yellow_count += int(is_yellow)
        if not is_yellow and fused_err > 0:
            false_green_count += 1

        if fused_err > 0:
            wrong_scenes.append(
                {
                    "scene_id": sid,
                    "expected": {str(k): v for k, v in expected.items()},
                    "top": {str(k): v for k, v in c_top.items()},
                    "side": {str(k): v for k, v in c_side.items()},
                    "fused": {str(k): v for k, v in c_fused.items()},
                    "ampel": fusion["ampel"],
                    "gruende": fusion["gruende"],
                }
            )

    return {
        "scene_count": n,
        "top_only": {
            "exact_bom_rate": round(top_exact / max(1, n), 4),
            "exact_count": top_exact,
            "count_mae_per_scene": round(top_mae_sum / max(1, n), 4),
        },
        "side_only": {
            "exact_bom_rate": round(side_exact / max(1, n), 4),
            "exact_count": side_exact,
            "count_mae_per_scene": round(side_mae_sum / max(1, n), 4),
        },
        "fusion_with_ampel": {
            "exact_bom_rate": round(fused_exact / max(1, n), 4),
            "exact_count": fused_exact,
            "count_mae_per_scene": round(fused_mae_sum / max(1, n), 4),
            "yellow_count": yellow_count,
            "yellow_rate": round(yellow_count / max(1, n), 4),
            "false_green_count": false_green_count,
            "false_green_rate": round(false_green_count / max(1, n), 4),
        },
        "wrong_scenes_for_fusion": wrong_scenes,
    }


def evaluate_all(conf: float = 0.25, review_conf: float = 0.70) -> dict:
    apply_torchvision_nms_patch()
    root = Path(__file__).resolve().parents[2]
    raw_dir = root / "data" / "raw_assemblies"
    final_manifest = json.loads(
        (root / "reports" / "final_split_manifest.json").read_text(encoding="utf-8")
    )
    all_val_scenes = list(final_manifest["splits"]["val"])
    old_val_scenes = list(final_manifest["old_splits"]["val"])

    model_sets = {
        "pilot": {
            "top": YOLO(str(root / "models" / "pilot" / "top_best.pt")),
            "side": YOLO(str(root / "models" / "pilot" / "side_best.pt")),
        },
        "candidate": {
            "top": YOLO(str(root / "models" / "candidate" / "top_best.pt")),
            "side": YOLO(str(root / "models" / "candidate" / "side_best.pt")),
        },
    }

    yaml_all_top = root / "data" / "processed_final" / "top" / "dataset.yaml"
    yaml_all_side = root / "data" / "processed_final" / "side" / "dataset.yaml"
    yaml_old_top = root / "data" / "processed_pilot" / "top" / "dataset.yaml"
    yaml_old_side = root / "data" / "processed_pilot" / "side" / "dataset.yaml"

    report = {
        "test_split_used": False,
        "eval_conf": conf,
        "review_conf": review_conf,
        "all_val_scene_count": len(all_val_scenes),
        "old_val_scene_count": len(old_val_scenes),
        "all_val": {},
        "old_12_val": {},
    }

    for name, pair in model_sets.items():
        report["all_val"][name] = {
            "detection_metrics": {
                "top": _eval_detection_metrics(pair["top"], yaml_all_top),
                "side": _eval_detection_metrics(pair["side"], yaml_all_side),
            },
            "bom_metrics": _eval_bom_subset(
                pair["top"], pair["side"], raw_dir, all_val_scenes, conf=conf, review_conf=review_conf
            ),
        }
        report["old_12_val"][name] = {
            "detection_metrics": {
                "top": _eval_detection_metrics(pair["top"], yaml_old_top),
                "side": _eval_detection_metrics(pair["side"], yaml_old_side),
            },
            "bom_metrics": _eval_bom_subset(
                pair["top"], pair["side"], raw_dir, old_val_scenes, conf=conf, review_conf=review_conf
            ),
        }

    out_path = root / "reports" / "final_val_comparison.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(evaluate_all(), indent=2))


if __name__ == "__main__":
    main()
