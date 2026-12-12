"""Einmalige finale Auswertung auf dem ungesehenen TEST-Split (TEIL D).

Wertet Pilot (2-Kamera-Fusion), Kandidat (2-Kamera-Fusion), YOLOv8n-seg (Top)
und die Geometrie-Baseline (OpenCV + Random Forest, Top) GENAU EINMAL auf den
16 zurückgehaltenen TEST-Szenen aus `reports/final_split_manifest.json` aus.
Speichert alle Ergebnisse in `reports/final_test_results.json`.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.bom.fusion_status import CLASS_IDS, CLASS_NAMES, fuse_bom_with_status
from src.models.baseline import DetectionResult, GeometricBaselineDetector
from src.models.torchvision_nms_patch import apply_torchvision_nms_patch


def _expected_counts(scene: dict) -> Dict[int, int]:
    counts = {cid: 0 for cid in CLASS_IDS}
    for item in scene.get("inventory", []):
        cid = int(item["class_id"])
        if cid in counts:
            counts[cid] += int(item.get("quantity", 1))
    return counts


def _count_mae(expected: Dict[int, int], actual: Dict[int, int]) -> int:
    return sum(
        abs(int(expected.get(cid, 0)) - int(actual.get(cid, 0)))
        for cid in CLASS_IDS
    )


def _predict_yolo_dets(
    model: YOLO,
    image_path: Path,
    conf: float = 0.25,
    iou: float = 0.45,
) -> tuple:
    t0 = time.perf_counter()
    res = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=conf,
        iou=iou,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )[0]
    ms = (time.perf_counter() - t0) * 1000.0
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
    return dets, ms


def _eval_yolo_test_metrics(model: YOLO, dataset_yaml: Path) -> dict:
    metrics = model.val(
        data=str(dataset_yaml),
        split="test",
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


def _eval_dual_on_test(
    top_model: YOLO,
    side_model: YOLO,
    raw_dir: Path,
    test_scenes: Sequence[str],
    conf: float = 0.25,
    review_conf: float = 0.70,
) -> dict:
    n = len(test_scenes)
    top_exact = 0
    side_exact = 0
    fused_exact = 0
    top_mae_sum = 0
    side_mae_sum = 0
    fused_mae_sum = 0
    yellow_count = 0
    false_green_count = 0
    top_times: List[float] = []
    side_times: List[float] = []

    for sid in test_scenes:
        scene_dir = raw_dir / sid
        scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
        expected = _expected_counts(scene)

        top_img = scene_dir / scene["views"]["top_down"]["image"]
        side_img = scene_dir / scene["views"]["side"]["image"]

        top_dets, t_ms = _predict_yolo_dets(top_model, top_img, conf=conf)
        side_dets, s_ms = _predict_yolo_dets(side_model, side_img, conf=conf)
        top_times.append(t_ms)
        side_times.append(s_ms)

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

    mean_top_ms = round(float(np.mean(top_times)), 1) if top_times else 0.0
    mean_side_ms = round(float(np.mean(side_times)), 1) if side_times else 0.0
    return {
        "scene_count": n,
        "top_only": {
            "exact_bom_rate": round(top_exact / max(1, n), 4),
            "exact_count": top_exact,
            "count_mae_per_scene": round(top_mae_sum / max(1, n), 4),
            "mean_inference_ms": mean_top_ms,
        },
        "side_only": {
            "exact_bom_rate": round(side_exact / max(1, n), 4),
            "exact_count": side_exact,
            "count_mae_per_scene": round(side_mae_sum / max(1, n), 4),
            "mean_inference_ms": mean_side_ms,
        },
        "fusion_with_ampel": {
            "exact_bom_rate": round(fused_exact / max(1, n), 4),
            "exact_count": fused_exact,
            "count_mae_per_scene": round(fused_mae_sum / max(1, n), 4),
            "yellow_count": yellow_count,
            "yellow_rate": round(yellow_count / max(1, n), 4),
            "green_count": n - yellow_count,
            "green_rate": round((n - yellow_count) / max(1, n), 4),
            "false_green_count": false_green_count,
            "false_green_rate": round(false_green_count / max(1, n), 4),
            "mean_total_inference_ms": round(mean_top_ms + mean_side_ms, 1),
        },
    }


def _eval_single_top_on_test(
    detector_fn,
    raw_dir: Path,
    test_scenes: Sequence[str],
) -> dict:
    n = len(test_scenes)
    exact = 0
    mae_sum = 0
    tp = fp = fn = 0
    times: List[float] = []

    for sid in test_scenes:
        scene_dir = raw_dir / sid
        scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
        expected = _expected_counts(scene)
        top_img = scene_dir / scene["views"]["top_down"]["image"]

        dets, ms = detector_fn(top_img)
        times.append(ms)
        pred_counts = {cid: 0 for cid in CLASS_IDS}
        for d in dets:
            if d.class_id in pred_counts:
                pred_counts[d.class_id] += 1

        err = _count_mae(expected, pred_counts)
        mae_sum += err
        exact += int(err == 0)

        for cid in CLASS_IDS:
            e = expected[cid]
            p = pred_counts[cid]
            matched = min(e, p)
            tp += matched
            fp += max(0, p - e)
            fn += max(0, e - p)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "scene_count": n,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "exact_bom_rate": round(exact / max(1, n), 4),
        "exact_count": exact,
        "count_mae_per_scene": round(mae_sum / max(1, n), 4),
        "mean_inference_ms": round(float(np.mean(times)), 1) if times else 0.0,
    }


def run_final_test_evaluation(conf: float = 0.25, review_conf: float = 0.70) -> dict:
    apply_torchvision_nms_patch()
    root = Path(__file__).resolve().parents[2]
    raw_dir = root / "data" / "raw_assemblies"
    manifest = json.loads(
        (root / "reports" / "final_split_manifest.json").read_text(encoding="utf-8")
    )
    test_scenes = list(manifest["splits"]["test"])
    yaml_top = root / "data" / "processed_final" / "top" / "dataset.yaml"
    yaml_side = root / "data" / "processed_final" / "side" / "dataset.yaml"

    pilot_top = YOLO(str(root / "models" / "pilot" / "top_best.pt"))
    pilot_side = YOLO(str(root / "models" / "pilot" / "side_best.pt"))
    cand_top = YOLO(str(root / "models" / "candidate" / "top_best.pt"))
    cand_side = YOLO(str(root / "models" / "candidate" / "side_best.pt"))

    results: Dict[str, object] = {
        "split": "test",
        "test_scene_count": len(test_scenes),
        "eval_conf": conf,
        "review_conf": review_conf,
        "note": "Einmalige finale Auswertung auf dem zurückgehaltenen TEST-Split (danach nicht mehr anfassen).",
        "pilot": {
            "detection_metrics": {
                "top": _eval_yolo_test_metrics(pilot_top, yaml_top),
                "side": _eval_yolo_test_metrics(pilot_side, yaml_side),
            },
            "bom_metrics": _eval_dual_on_test(
                pilot_top, pilot_side, raw_dir, test_scenes, conf=conf, review_conf=review_conf
            ),
        },
        "candidate": {
            "detection_metrics": {
                "top": _eval_yolo_test_metrics(cand_top, yaml_top),
                "side": _eval_yolo_test_metrics(cand_side, yaml_side),
            },
            "bom_metrics": _eval_dual_on_test(
                cand_top, cand_side, raw_dir, test_scenes, conf=conf, review_conf=review_conf
            ),
        },
    }

    # Vergleichs-Pipeline 2: YOLOv8n-seg (Top)
    seg_pt = root / "models" / "production" / "best_seg.pt"
    if seg_pt.is_file():
        seg_model = YOLO(str(seg_pt))
        results["yolov8n_seg_top"] = _eval_single_top_on_test(
            lambda p: _predict_yolo_dets(seg_model, p, conf=conf),
            raw_dir,
            test_scenes,
        )

    # Vergleichs-Pipeline 3: Geometrie-Baseline (OpenCV + Random Forest, Top)
    rf_path = root / "models" / "baseline" / "geometric_rf_baseline.joblib"
    if rf_path.is_file():
        rf_det = GeometricBaselineDetector.load(rf_path)

        def _rf_pred(img_path: Path):
            bgr = cv2.imread(str(img_path))
            t0 = time.perf_counter()
            dets = rf_det.predict_image(bgr)
            ms = (time.perf_counter() - t0) * 1000.0
            return dets, ms

        results["baseline_geometry_rf_top"] = _eval_single_top_on_test(
            _rf_pred, raw_dir, test_scenes
        )

    out_path = root / "reports" / "final_test_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_final_test_evaluation(), indent=2, ensure_ascii=False))
