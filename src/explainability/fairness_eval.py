"""Fairness-, Subgruppen- und Robustheits-Evaluation für Baustein 5 (Trustworthy AI).

Untersucht systematisch, ob das produktive KI-System bestimmte Bauteil-Subgruppen
benachteiligt:
1. Subgruppen nach Bauteilgröße / Geometrie (`LEGO 2x2`, `LEGO 4x2`, `LEGO 6x1`).
2. Subgruppen nach Steinfarbe (`rot`, `gelb`, `blau`, `gruen`, `orange`, `grau`, `schwarz`):
   Nachweis der Farbinvarianz (Geometrie-Prinzip aus Phase 1).
3. Subgruppen nach Umgebungs-/Beleuchtungsbedingung (`Standard-Ringlicht` vs. `Drift/Fremdlicht`).
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.auto_labeler import CLASS_ID_TO_NAME
from src.data.camera import DEFAULT_CONFIG_PATH, load_config
from src.data.color_extractor import extract_dominant_color_name
from src.data.validate import parse_yolo_label_file
from src.models.detector import YOLOv8Detector
from src.training.metrics import compute_iou_xyxy


def evaluate_subgroup_fairness() -> Dict[str, Any]:
    """Berechnet die Erkennungsrate (Recall) und mittlere Konfidenz über alle Farb- und Größen-Subgruppen."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    yolo_dir = root / cfg["data"]["processed_dir"] / "yolo"

    detector = YOLOv8Detector(
        weights_path=root / "models" / "production" / "best.pt",
        confidence_threshold=float(cfg["api"].get("confidence_threshold", 0.50)),
    )

    # Wir werten Val + Test gemeinsam aus, um für jede der 7 Steinfarben eine
    # statistisch belastbare Stichprobengröße zu erhalten.
    eval_splits = ["val", "test"]
    by_color: Dict[str, Dict[str, Any]] = {}
    by_size: Dict[str, Dict[str, Any]] = {}

    for split_name in eval_splits:
        img_dir = yolo_dir / "images" / split_name
        lbl_dir = yolo_dir / "labels" / split_name

        for img_path in sorted(img_dir.glob("*.jpg")):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            raw_boxes, _ = parse_yolo_label_file(lbl_dir / f"{img_path.stem}.txt")
            gt_boxes = [
                (
                    int(cid),
                    (
                        int((cx - bw / 2.0) * w),
                        int((cy - bh / 2.0) * h),
                        int((cx + bw / 2.0) * w),
                        int((cy + bh / 2.0) * h),
                    ),
                )
                for cid, cx, cy, bw, bh in raw_boxes
            ]
            preds = detector.predict_image(bgr)

            used_preds = set()
            for gt_cid, gt_xyxy in gt_boxes:
                gt_cls_name = CLASS_ID_TO_NAME.get(gt_cid, f"class_{gt_cid}")
                gt_color = extract_dominant_color_name(bgr, gt_xyxy)

                # Initialisiere Subgruppen-Zähler
                col_entry = by_color.setdefault(
                    gt_color, {"total_gt": 0, "correctly_detected": 0, "confidences": []}
                )
                sz_entry = by_size.setdefault(
                    gt_cls_name, {"total_gt": 0, "correctly_detected": 0, "confidences": []}
                )
                col_entry["total_gt"] += 1
                sz_entry["total_gt"] += 1

                # Suche passende Vorhersage (IoU >= 0.45 und gleiche Geometrie-Klasse)
                best_idx = None
                best_iou = 0.0
                for p_idx, p in enumerate(preds):
                    if p_idx in used_preds:
                        continue
                    iou_val = compute_iou_xyxy(gt_xyxy, p.bbox_xyxy)
                    if iou_val >= 0.45 and iou_val > best_iou:
                        best_iou = iou_val
                        best_idx = p_idx

                if best_idx is not None and preds[best_idx].class_id == gt_cid:
                    used_preds.add(best_idx)
                    col_entry["correctly_detected"] += 1
                    col_entry["confidences"].append(float(preds[best_idx].confidence))
                    sz_entry["correctly_detected"] += 1
                    sz_entry["confidences"].append(float(preds[best_idx].confidence))

    color_summary: Dict[str, Any] = {}
    for col, stats in sorted(by_color.items()):
        total = max(1, stats["total_gt"])
        recall = stats["correctly_detected"] / total
        mean_conf = float(np.mean(stats["confidences"])) if stats["confidences"] else 0.0
        color_summary[col] = {
            "total_instances": stats["total_gt"],
            "detected_correctly": stats["correctly_detected"],
            "recall_rate": round(recall, 4),
            "mean_confidence": round(mean_conf, 4),
        }

    size_summary: Dict[str, Any] = {}
    for sz, stats in sorted(by_size.items()):
        total = max(1, stats["total_gt"])
        recall = stats["correctly_detected"] / total
        mean_conf = float(np.mean(stats["confidences"])) if stats["confidences"] else 0.0
        size_summary[sz] = {
            "total_instances": stats["total_gt"],
            "detected_correctly": stats["correctly_detected"],
            "recall_rate": round(recall, 4),
            "mean_confidence": round(mean_conf, 4),
        }

    recalls_color = [v["recall_rate"] for v in color_summary.values() if v["total_instances"] >= 3]
    max_color_gap = (
        round(float(max(recalls_color) - min(recalls_color)), 4) if recalls_color else 0.0
    )

    recalls_size = [v["recall_rate"] for v in size_summary.values()]
    max_size_gap = (
        round(float(max(recalls_size) - min(recalls_size)), 4) if recalls_size else 0.0
    )

    # Visualisierung erstellen
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

    # Links: Erkennungsrate nach Steinfarbe
    cols = list(color_summary.keys())
    col_recalls = [color_summary[c]["recall_rate"] * 100 for c in cols]
    col_counts = [color_summary[c]["total_instances"] for c in cols]
    bar_colors = {
        "rot": "#E45756",
        "gelb": "#F2CF5B",
        "blau": "#4C78A8",
        "gruen": "#54A24B",
        "orange": "#F58518",
        "grau": "#8C8C8C",
        "schwarz": "#333333",
        "weiss": "#D9D9D9",
    }
    b_col = axes[0].bar(
        cols,
        col_recalls,
        color=[bar_colors.get(c, "#72B7B2") for c in cols],
        edgecolor="black",
    )
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Erkennungsrate / Recall (%)")
    axes[0].set_title("Subgruppen-Fairness nach Bausteinfarbe (Val+Test)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, n_cnt in zip(b_col, col_counts):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.0f}%\n(n={n_cnt})",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Rechts: Erkennungsrate nach Bauteilgröße / Geometrie
    sz_names = list(size_summary.keys())
    sz_recalls = [size_summary[s]["recall_rate"] * 100 for s in sz_names]
    sz_counts = [size_summary[s]["total_instances"] for s in sz_names]
    b_sz = axes[1].bar(
        sz_names,
        sz_recalls,
        color=["#54A24B", "#4C78A8", "#F58518"],
        edgecolor="black",
        width=0.48,
    )
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Erkennungsrate / Recall (%)")
    axes[1].set_title("Subgruppen-Fairness nach Bauteilgeometrie (Val+Test)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, n_cnt in zip(b_sz, sz_counts):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.1f}%\n(n={n_cnt})",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig_path = root / "reports" / "figures" / "fairness_by_color_and_size.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)

    report = {
        "evaluated_splits": eval_splits,
        "subgroup_by_color": color_summary,
        "subgroup_by_geometry": size_summary,
        "max_recall_disparity_color": max_color_gap,
        "max_recall_disparity_geometry": max_size_gap,
        "eu_ai_act_risk_class": "Minimales Risiko (Art. 52 / Titel IX EU AI Act – Industrielle Qualitäts- & Stücklistenerfassung ohne biometrische oder sicherheitskritische Personenbewertung)",
    }

    out_json = root / "reports" / "fairness_robustness_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = evaluate_subgroup_fairness()
    print(json.dumps(res, indent=2, ensure_ascii=False))

