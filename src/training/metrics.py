"""Einheitliche Modell-Evaluationsmetriken für Baseline und Deep Learning (Baustein 2).

Damit die klassische Geometrie-Baseline (`GeometricBaselineDetector`) und das
Deep-Learning-Hauptmodell (`YOLOv8n`) zu 100 % fair und wissenschaftlich
vergleichbar bewertet werden, berechnet dieses Modul auf demselben Testsplit:
1. Objektdetektions-Metriken (IoU >= 0.50 Matching):
   - `precision`, `recall`, `f1_score` (gesamt sowie pro Klasse `2x2`, `4x2`, `6x1`)
   - `mean_iou` der gematchten Boxen
2. Scan-to-BOM Geschäftsmetriken (Stücklisten-Genauigkeit):
   - `exact_bom_match_rate`: Anteil der Bilder, auf denen die gezählte Stückliste
     exakt mit der wahren Stückliste übereinstimmt (`0` Abweichung bei allen 3 Klassen!).
   - `count_mae`: Mittlerer absoluter Zählfehler pro Bild.
3. Hardware-Effizienz auf dem Jetson Orin NX:
   - `mean_inference_time_ms` (Durchschnittliche Inferenzzeit pro 1080p-Bild in ms).
"""

from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np

from src.data.auto_labeler import CLASS_ID_TO_NAME
from src.data.validate import parse_yolo_label_file
from src.models.baseline import DetectionResult


def compute_iou_xyxy(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> float:
    """Berechnet die Intersection over Union (IoU) zweier Pixel-Boxen `(x1, y1, x2, y2)`."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = float(inter_w * inter_h)

    area_a = float(max(0, xa2 - xa1) * max(0, ya2 - ya1))
    area_b = float(max(0, xb2 - xb1) * max(0, yb2 - yb1))
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def evaluate_detector_on_split(
    predict_fn: Callable[[np.ndarray], List[DetectionResult]],
    images_dir: Path,
    labels_dir: Path,
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Evaluiert einen beliebigen Detektor (`Baseline` oder `YOLOv8n`) auf einem Datensplit."""
    tp_per_class = {0: 0, 1: 0, 2: 0}
    fp_per_class = {0: 0, 1: 0, 2: 0}
    fn_per_class = {0: 0, 1: 0, 2: 0}

    confusion_matrix = np.zeros((4, 4), dtype=np.int64)  # 0:2x2, 1:4x2, 2:6x1, 3:Background/FP/FN
    matched_ious: List[float] = []
    inference_times_ms: List[float] = []
    exact_bom_matches = 0
    total_abs_count_error = 0
    per_image_errors: List[Dict[str, Any]] = []

    image_paths = sorted(images_dir.glob("*.jpg"))
    for img_path in image_paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        img_h, img_w = bgr.shape[:2]

        lbl_path = labels_dir / f"{img_path.stem}.txt"
        raw_boxes, _ = parse_yolo_label_file(lbl_path)
        gt_boxes: List[Tuple[int, Tuple[int, int, int, int]]] = []
        for cls_id, cx, cy, bw, bh in raw_boxes:
            x1 = int((cx - bw / 2.0) * img_w)
            y1 = int((cy - bh / 2.0) * img_h)
            x2 = int((cx + bw / 2.0) * img_w)
            y2 = int((cy + bh / 2.0) * img_h)
            gt_boxes.append((int(cls_id), (x1, y1, x2, y2)))

        t0 = time.perf_counter()
        preds = predict_fn(bgr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        inference_times_ms.append(dt_ms)

        # BOM-Mengenabgleich pro Bild
        gt_counts = {c: sum(1 for g_cls, _ in gt_boxes if g_cls == c) for c in (0, 1, 2)}
        pred_counts = {c: sum(1 for p in preds if p.class_id == c) for c in (0, 1, 2)}

        if gt_counts == pred_counts:
            exact_bom_matches += 1
        else:
            per_image_errors.append(
                {
                    "image": img_path.name,
                    "gt_counts": {CLASS_ID_TO_NAME[k]: v for k, v in gt_counts.items()},
                    "pred_counts": {CLASS_ID_TO_NAME[k]: v for k, v in pred_counts.items()},
                }
            )
        total_abs_count_error += sum(abs(gt_counts[c] - pred_counts[c]) for c in (0, 1, 2))

        # Greedy IoU-Matching (sortiert nach Konfidenz absteigend)
        preds_sorted = sorted(preds, key=lambda p: p.confidence, reverse=True)
        gt_matched = [False] * len(gt_boxes)

        for pred in preds_sorted:
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, (_, g_box) in enumerate(gt_boxes):
                if gt_matched[g_idx]:
                    continue
                iou = compute_iou_xyxy(pred.bbox_xyxy, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                gt_matched[best_gt_idx] = True
                true_cls = gt_boxes[best_gt_idx][0]
                confusion_matrix[true_cls, pred.class_id] += 1
                if pred.class_id == true_cls:
                    tp_per_class[true_cls] += 1
                    matched_ious.append(best_iou)
                else:
                    # Lokalisiert, aber falsche Klasse -> FP für pred.class_id, FN für true_cls
                    fp_per_class[pred.class_id] += 1
                    fn_per_class[true_cls] += 1
            else:
                fp_per_class[pred.class_id] += 1
                confusion_matrix[3, pred.class_id] += 1

        for g_idx, (true_cls, _) in enumerate(gt_boxes):
            if not gt_matched[g_idx]:
                fn_per_class[true_cls] += 1
                confusion_matrix[true_cls, 3] += 1

    total_tp = sum(tp_per_class.values())
    total_fp = sum(fp_per_class.values())
    total_fn = sum(fn_per_class.values())

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = (2.0 * precision * recall) / max(1e-8, precision + recall)

    per_class_metrics: Dict[str, Dict[str, float]] = {}
    for c_id, c_name in CLASS_ID_TO_NAME.items():
        tp = tp_per_class[c_id]
        fp = fp_per_class[c_id]
        fn = fn_per_class[c_id]
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1_c = (2.0 * p * r) / max(1e-8, p + r)
        per_class_metrics[c_name] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1_score": round(float(f1_c), 4),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }

    n_imgs = max(1, len(image_paths))
    return {
        "num_images": len(image_paths),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "mean_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "exact_bom_match_rate": round(float(exact_bom_matches / n_imgs), 4),
        "count_mae_per_image": round(float(total_abs_count_error / n_imgs), 4),
        "mean_inference_time_ms": round(
            float(np.mean(inference_times_ms)) if inference_times_ms else 0.0, 2
        ),
        "per_class": per_class_metrics,
        "confusion_matrix_4x4": confusion_matrix.tolist(),
        "bom_mismatches": per_image_errors,
    }

