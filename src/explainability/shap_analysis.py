"""SHAP-Feature-Attributionsanalyse (Baustein 5 – Explainable AI / Trustworthy AI).

Berechnet exakte TreeSHAP-Werte (`shap.TreeExplainer`) für den trainierten
Geometrie-Klassifikator (`GeometricBaselineDetector`) auf den realen
LEGO-Bausteinkonturen des Datensatzes.
Zeigt quantitativ, welchen Beitrag jedes der 5 geometrischen Merkmale
(`aspect_ratio`, `perimeter_ratio`, `norm_area`, `extent`, `solidity`)
für die Entscheidung zwischen `LEGO 2x2`, `LEGO 4x2` und `LEGO 6x1` leistet.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.data.auto_labeler import CLASS_ID_TO_NAME
from src.data.camera import DEFAULT_CONFIG_PATH, load_config
from src.data.validate import parse_yolo_label_file
from src.models.baseline import (
    FEATURE_NAMES,
    GeometricBaselineDetector,
    extract_features_from_ground_truth_box,
)


def _collect_feature_matrix_from_split(
    images_dir: Path,
    labels_dir: Path,
) -> tuple:
    """Extrahiert die 5D-Geometrie-Feature-Matrix (X) und Klassenlabels (y) eines Splits."""
    x_rows: List[np.ndarray] = []
    y_labels: List[int] = []

    for img_path in sorted(Path(images_dir).glob("*.jpg")):
        lbl_path = Path(labels_dir) / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        boxes, errors = parse_yolo_label_file(lbl_path)
        if errors or not boxes:
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        img_h, img_w = bgr.shape[:2]

        for cls_id, cx, cy, bw, bh in boxes:
            x1 = int((cx - bw / 2.0) * img_w)
            y1 = int((cy - bh / 2.0) * img_h)
            x2 = int((cx + bw / 2.0) * img_w)
            y2 = int((cy + bh / 2.0) * img_h)
            feats = extract_features_from_ground_truth_box(bgr, (x1, y1, x2, y2))
            x_rows.append(feats)
            y_labels.append(int(cls_id))

    return np.vstack(x_rows), np.array(y_labels, dtype=np.int64)


def run_shap_analysis() -> Dict[str, Any]:
    """Berechnet TreeSHAP-Werte für alle 3 LEGO-Klassen und speichert Grafik + JSON-Report."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    yolo_dir = root / cfg["data"]["processed_dir"] / "yolo"

    baseline = GeometricBaselineDetector.load(
        root / "models" / "baseline" / "geometric_rf_baseline.joblib"
    )

    x_train, _ = _collect_feature_matrix_from_split(
        yolo_dir / "images" / "train", yolo_dir / "labels" / "train"
    )
    x_test, _ = _collect_feature_matrix_from_split(
        yolo_dir / "images" / "test", yolo_dir / "labels" / "test"
    )

    explainer = shap.TreeExplainer(baseline.classifier)
    shap_values = explainer.shap_values(x_test)

    if isinstance(shap_values, list):
        class_shap_arrays = [np.abs(arr) for arr in shap_values]
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            class_shap_arrays = [np.abs(arr[:, :, i]) for i in range(arr.shape[2])]
        else:
            class_shap_arrays = [np.abs(arr)]

    per_class_importance: Dict[str, Dict[str, float]] = {}
    global_accum = np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    for cid, abs_mat in enumerate(class_shap_arrays):
        mean_abs = np.mean(abs_mat, axis=0)
        global_accum += mean_abs
        cls_name = CLASS_ID_TO_NAME.get(cid, f"class_{cid}")
        per_class_importance[cls_name] = {
            feat: round(float(val), 4) for feat, val in zip(FEATURE_NAMES, mean_abs)
        }

    global_mean = global_accum / max(1, len(class_shap_arrays))
    ranked_indices = np.argsort(global_mean)[::-1]
    global_ranking = {
        FEATURE_NAMES[idx]: round(float(global_mean[idx]), 4) for idx in ranked_indices
    }

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=150)
    pretty_labels = {
        "aspect_ratio": "Seitenverhältnis\n(aspect_ratio)",
        "perimeter_ratio": "Umfangs-Verhältnis\n(perimeter_ratio)",
        "norm_area": "Normierte Fläche\n(norm_area)",
        "extent": "Rechteck-Füllgrad\n(extent)",
        "solidity": "Konvexe Dichte\n(solidity)",
    }
    ordered_feats = [FEATURE_NAMES[idx] for idx in ranked_indices]
    x_pos = np.arange(len(ordered_feats))
    width = 0.25
    colors = ["#4C78A8", "#54A24B", "#F58518"]

    for cid in range(len(class_shap_arrays)):
        cls_name = CLASS_ID_TO_NAME.get(cid, f"class_{cid}")
        vals = [per_class_importance[cls_name][f] for f in ordered_feats]
        ax.bar(
            x_pos + (cid - 1) * width,
            vals,
            width,
            label=cls_name,
            color=colors[cid % len(colors)],
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([pretty_labels.get(f, f) for f in ordered_feats], fontweight="bold")
    ax.set_ylabel("Mittlerer absoluter SHAP-Wert |SHAP|")
    ax.set_title("Explainable AI (TreeSHAP): Geometrische Merkmalsbedeutung pro LEGO-Klasse")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    fig_path = root / "reports" / "figures" / "shap_feature_importance.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)

    report = {
        "num_train_background_samples": int(len(x_train)),
        "num_test_explained_samples": int(len(x_test)),
        "global_mean_abs_shap": global_ranking,
        "per_class_mean_abs_shap": per_class_importance,
        "key_finding": (
            f"Das wichtigste Entscheidungsmerkmal ist '{ordered_feats[0]}' "
            f"(|SHAP|={global_ranking[ordered_feats[0]]:.4f}), gefolgt von "
            f"'{ordered_feats[1]}' ({global_ranking[ordered_feats[1]]:.4f}) und "
            f"'{ordered_feats[2]}' ({global_ranking[ordered_feats[2]]:.4f})."
        ),
    }

    out_json = root / "reports" / "shap_summary.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_shap_analysis()
    print(json.dumps(res, indent=2, ensure_ascii=False))
