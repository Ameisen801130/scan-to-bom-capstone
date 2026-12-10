"""Statistische Drift-Erkennung & Performance-Drift-Analyse (Baustein 4).

Vergleicht die Referenzdaten (`data/raw/` bzw. `test`-Split unter Standard-Ringlicht)
mit den real aufgenommenen Drift-Szenarien (`data/drift_scenarios/` mit verändertem
Beleuchtungswinkel, Schattenwurf und geneigter Kamera):
1. Input Drift (Covariate Shift):
   Kolmogorov-Smirnov-Test (`scipy.stats.ks_2samp`) auf Helligkeit, Kontrast,
   Laplace-Kantenschärfe und Sättigung.
2. Prediction & Performance Drift:
   Gegenüberstellung von Konfidenz, F1-Score und Exakter Stücklisten-Rate (BOM Match)
   zwischen `YOLOv8n` und der `GeometricBaselineDetector` unter Drift-Bedingungen.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp

from src.data.camera import DEFAULT_CONFIG_PATH, compute_frame_stats, load_config
from src.models.baseline import GeometricBaselineDetector
from src.models.detector import YOLOv8Detector
from src.training.metrics import evaluate_detector_on_split


def extract_image_feature_distributions(image_dir: Path) -> Dict[str, List[float]]:
    """Extrahiert physikalische Bildmerkmale für alle `.jpg`-Aufnahmen eines Ordners."""
    features: Dict[str, List[float]] = {
        "brightness": [],
        "contrast": [],
        "sharpness": [],
        "saturation": [],
    }
    for img_path in sorted(Path(image_dir).glob("*.jpg")):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        stats = compute_frame_stats(bgr)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat_mean = float(np.mean(hsv[:, :, 1]))

        features["brightness"].append(float(stats["brightness"]))
        features["contrast"].append(float(stats["contrast"]))
        features["sharpness"].append(float(stats["sharpness"]))
        features["saturation"].append(round(sat_mean, 2))

    return features


def compute_ks_drift_tests(
    ref_features: Dict[str, List[float]],
    cur_features: Dict[str, List[float]],
    p_value_threshold: float = 0.05,
) -> Dict[str, Any]:
    """Führt für jedes Bildmerkmal einen zweiseitigen Kolmogorov-Smirnov-Test durch."""
    results: Dict[str, Any] = {}
    any_drift = False

    for feat_name in ("brightness", "contrast", "sharpness", "saturation"):
        ref_vals = np.asarray(ref_features.get(feat_name, []), dtype=np.float64)
        cur_vals = np.asarray(cur_features.get(feat_name, []), dtype=np.float64)
        if len(ref_vals) < 2 or len(cur_vals) < 2:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        ref_mean = float(np.mean(ref_vals))
        cur_mean = float(np.mean(cur_vals))
        rel_shift_pct = ((cur_mean - ref_mean) / max(1e-6, abs(ref_mean))) * 100.0
        drift_detected = bool(p_val < p_value_threshold)
        if drift_detected:
            any_drift = True

        results[feat_name] = {
            "reference_mean": round(ref_mean, 2),
            "reference_std": round(float(np.std(ref_vals)), 2),
            "drift_mean": round(cur_mean, 2),
            "drift_std": round(float(np.std(cur_vals)), 2),
            "relative_shift_percent": round(rel_shift_pct, 2),
            "ks_statistic": round(float(ks_stat), 4),
            "p_value": round(float(p_val), 6),
            "drift_detected": drift_detected,
        }

    return {
        "p_value_threshold": p_value_threshold,
        "overall_input_drift_detected": any_drift,
        "features": results,
    }


def _plot_drift_report(
    ref_feats: Dict[str, List[float]],
    drift_feats: Dict[str, List[float]],
    perf_comparison: Dict[str, Any],
    output_path: Path,
) -> None:
    """Erzeugt eine 2-teilige Grafik: Input-Drift-Verteilungen & Performance-Drift."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)

    # Links: Input-Merkmale (Referenz vs. Drift)
    feat_keys = ["brightness", "contrast", "saturation"]
    feat_labels = ["Helligkeit\n(0-255)", "Kontrast\n(Std)", "Farbsättigung\n(HSV-S)"]
    ref_means = [np.mean(ref_feats[k]) for k in feat_keys]
    drf_means = [np.mean(drift_feats[k]) for k in feat_keys]

    x = np.arange(len(feat_keys))
    w = 0.34
    axes[0].bar(x - w / 2, ref_means, w, label="Referenz (Standard-Licht)", color="#4C78A8")
    axes[0].bar(x + w / 2, drf_means, w, label="Drift-Szenario (Fremdlicht/Winkel)", color="#E45756")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(feat_labels)
    axes[0].set_ylabel("Mittelwert")
    axes[0].set_title("Input Data Drift (Bildmerkmale)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend()

    # Rechts: Performance Drift (F1-Score Referenz vs. Drift)
    models = ["Geometrie-Baseline\n(OpenCV + RF)", "Hauptmodell\n(YOLOv8n)"]
    ref_f1 = [
        perf_comparison["baseline_rf"]["test_reference"]["f1_score"] * 100,
        perf_comparison["yolov8n"]["test_reference"]["f1_score"] * 100,
    ]
    drf_f1 = [
        perf_comparison["baseline_rf"]["drift_scenarios"]["f1_score"] * 100,
        perf_comparison["yolov8n"]["drift_scenarios"]["f1_score"] * 100,
    ]

    x2 = np.arange(len(models))
    b1 = axes[1].bar(x2 - w / 2, ref_f1, w, label="Test-Split (Referenz)", color="#54A24B")
    b2 = axes[1].bar(x2 + w / 2, drf_f1, w, label="Drift-Szenarien", color="#F58518")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(models)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("F1-Score (%)")
    axes[1].set_title("Performance Drift: Klassisch vs. Deep Learning")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower right")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def run_drift_analysis() -> Dict[str, Any]:
    """Führt die vollständige Input- und Performance-Drift-Evaluation durch."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    p_thr = float(cfg.get("monitoring", {}).get("drift_p_value_threshold", 0.05))

    raw_dir = root / cfg["data"]["raw_dir"]
    drift_dir = root / cfg["data"]["drift_dir"]
    test_img_dir = root / cfg["data"]["processed_dir"] / "yolo" / "images" / "test"
    test_lbl_dir = root / cfg["data"]["processed_dir"] / "yolo" / "labels" / "test"

    ref_feats = extract_image_feature_distributions(raw_dir)
    drift_feats = extract_image_feature_distributions(drift_dir)
    ks_report = compute_ks_drift_tests(ref_feats, drift_feats, p_value_threshold=p_thr)

    baseline = GeometricBaselineDetector.load(
        root / "models" / "baseline" / "geometric_rf_baseline.joblib"
    )
    yolo_det = YOLOv8Detector(
        weights_path=root / "models" / "production" / "best.pt",
        confidence_threshold=float(cfg["api"].get("confidence_threshold", 0.50)),
    )

    base_ref_eval = evaluate_detector_on_split(baseline.predict_image, test_img_dir, test_lbl_dir)
    base_drf_eval = evaluate_detector_on_split(baseline.predict_image, drift_dir, drift_dir)

    yolo_ref_eval = evaluate_detector_on_split(yolo_det.predict_image, test_img_dir, test_lbl_dir)
    yolo_drf_eval = evaluate_detector_on_split(yolo_det.predict_image, drift_dir, drift_dir)

    perf_comparison = {
        "baseline_rf": {
            "test_reference": {
                "precision": base_ref_eval["precision"],
                "recall": base_ref_eval["recall"],
                "f1_score": base_ref_eval["f1_score"],
                "exact_bom_match_rate": base_ref_eval["exact_bom_match_rate"],
            },
            "drift_scenarios": {
                "precision": base_drf_eval["precision"],
                "recall": base_drf_eval["recall"],
                "f1_score": base_drf_eval["f1_score"],
                "exact_bom_match_rate": base_drf_eval["exact_bom_match_rate"],
            },
            "f1_drop_percentage_points": round(
                (base_ref_eval["f1_score"] - base_drf_eval["f1_score"]) * 100.0, 2
            ),
        },
        "yolov8n": {
            "test_reference": {
                "precision": yolo_ref_eval["precision"],
                "recall": yolo_ref_eval["recall"],
                "f1_score": yolo_ref_eval["f1_score"],
                "exact_bom_match_rate": yolo_ref_eval["exact_bom_match_rate"],
            },
            "drift_scenarios": {
                "precision": yolo_drf_eval["precision"],
                "recall": yolo_drf_eval["recall"],
                "f1_score": yolo_drf_eval["f1_score"],
                "exact_bom_match_rate": yolo_drf_eval["exact_bom_match_rate"],
            },
            "f1_drop_percentage_points": round(
                (yolo_ref_eval["f1_score"] - yolo_drf_eval["f1_score"]) * 100.0, 2
            ),
        },
    }

    report = {
        "num_reference_images": len(ref_feats["brightness"]),
        "num_drift_images": len(drift_feats["brightness"]),
        "input_drift_ks_test": ks_report,
        "performance_drift": perf_comparison,
        "alert_policy": {
            "trigger_condition": "KS-Test p_value < 0.05 in >= 2 Bildmerkmalen ODER mittlere Konfidenz < 0.70",
            "recommended_action": "Kamera-Beleuchtung (Ringlicht) prüfen und ggf. Nachtraining mit neuen Drift-Szenarien via DVC starten.",
        },
    }

    out_json = root / "reports" / "drift_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    out_fig = root / "reports" / "figures" / "drift_analysis.png"
    _plot_drift_report(ref_feats, drift_feats, perf_comparison, out_fig)
    return report


if __name__ == "__main__":
    res = run_drift_analysis()
    print(json.dumps(res["input_drift_ks_test"], indent=2, ensure_ascii=False))
    print(json.dumps(res["performance_drift"], indent=2, ensure_ascii=False))

