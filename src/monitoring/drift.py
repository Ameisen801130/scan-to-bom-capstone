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


# =============================================================================
# 3-EBENEN-MONITORING FÜR DEN 2-KAMERA-BETRIEB (TOP + SIDE)
# =============================================================================

MONITORING_FEATURES = ("brightness", "contrast", "sharpness", "saturation")
CLASS_LABELS = ("LEGO 2x2", "LEGO 4x2", "LEGO 6x1")


def compute_image_features(bgr_image: np.ndarray) -> Dict[str, float]:
    """Extrahiert Helligkeit, Kontrast, Schärfe und Farbsättigung aus einem BGR-Bild."""
    stats = compute_frame_stats(bgr_image)
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    sat_mean = float(np.mean(hsv[:, :, 1]))
    return {
        "brightness": round(float(stats["brightness"]), 2),
        "contrast": round(float(stats["contrast"]), 2),
        "sharpness": round(float(stats["sharpness"]), 2),
        "saturation": round(sat_mean, 2),
    }


def apply_synthetic_drift(bgr_image: np.ndarray, mode: str = "brightness") -> np.ndarray:
    """Erzeugt einen künstlichen Drift-Effekt für die Demo-Simulation.

    Unterstützte Modi:
      - "brightness": Helligkeit × 1,6 (überbelichtet / Deckel offen)
      - "blur": starke Unschärfe (verstellter Fokus)
      - "jpeg20": starke JPEG-Kompression (Qualität 20)
    """
    if mode == "brightness":
        return np.clip(bgr_image.astype(np.float32) * 1.6, 0, 255).astype(np.uint8)
    if mode == "blur":
        return cv2.GaussianBlur(bgr_image, (21, 21), 5.0)
    if mode == "jpeg20":
        ok, buf = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is not None:
                return decoded
    return bgr_image.copy()


def compute_psi_numeric(
    ref_vals: List[float],
    cur_vals: List[float],
    bins: int = 4,
) -> float:
    """Berechnet den Population Stability Index (PSI) mit Laplace-Glättung für kleine Stichproben."""
    ref = np.asarray(ref_vals, dtype=np.float64)
    cur = np.asarray(cur_vals, dtype=np.float64)
    if len(ref) < 2 or len(cur) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) < 2:
        lo = float(min(np.min(ref), np.min(cur))) - 1e-3
        hi = float(max(np.max(ref), np.max(cur))) + 1e-3
        edges = np.linspace(lo, hi, max(2, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    k = float(len(ref_hist))
    alpha = 0.5
    ref_pct = (ref_hist + alpha) / (float(np.sum(ref_hist)) + alpha * k)
    cur_pct = (cur_hist + alpha) / (float(np.sum(cur_hist)) + alpha * k)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 4)


def compute_psi_categorical(
    ref_counts: Dict[str, int],
    cur_counts: Dict[str, int],
    categories: tuple = CLASS_LABELS,
) -> float:
    """Berechnet den PSI für kategoriale Anteile mit Laplace-Glättung."""
    ref_total = sum(max(0, int(ref_counts.get(c, 0))) for c in categories)
    cur_total = sum(max(0, int(cur_counts.get(c, 0))) for c in categories)
    if ref_total == 0 or cur_total == 0:
        return 0.0

    alpha = 0.5
    k = float(len(categories))
    psi = 0.0
    for c in categories:
        rp = (int(ref_counts.get(c, 0)) + alpha) / (float(ref_total) + alpha * k)
        cp = (int(cur_counts.get(c, 0)) + alpha) / (float(cur_total) + alpha * k)
        psi += (cp - rp) * float(np.log(cp / rp))
    return round(max(0.0, psi), 4)


def classify_psi(psi_val: float) -> str:
    """Ampel-Klassifikation nach PSI (< 0,10 grün, 0,10–0,25 gelb, > 0,25 rot)."""
    if psi_val < 0.10:
        return "gruen"
    if psi_val <= 0.25:
        return "gelb"
    return "rot"


def build_monitoring_reference(
    root: Path,
    model_stage: str = "pilot",
    conf: float = 0.25,
) -> Dict[str, Any]:
    """Erstellt die Referenz-Verteilungen für Top & Side (Train-Bilder + VAL-Vorhersagen)."""
    import torch
    from ultralytics import YOLO
    from src.models.torchvision_nms_patch import apply_torchvision_nms_patch

    apply_torchvision_nms_patch()
    stage_dir = "pilot" if model_stage == "pilot" else "candidate"
    id_to_name = {0: "LEGO 2x2", 1: "LEGO 4x2", 2: "LEGO 6x1"}

    reference: Dict[str, Any] = {
        "model_stage": stage_dir,
        "conf": conf,
        "cameras": {},
    }

    for view in ("top", "side"):
        train_dir = root / "data" / "processed_final" / view / "images" / "train"
        val_dir = root / "data" / "processed_final" / view / "images" / "val"
        weights_path = root / "models" / stage_dir / f"{view}_best.pt"

        # 1. Eingangsdaten-Referenz aus den Original-Trainingsbildern
        train_imgs = sorted(train_dir.glob("*_original.jpg")) or sorted(train_dir.glob("*.jpg"))
        feat_dist: Dict[str, List[float]] = {k: [] for k in MONITORING_FEATURES}
        for img_p in train_imgs:
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            f = compute_image_features(bgr)
            for k in MONITORING_FEATURES:
                feat_dist[k].append(f[k])

        # 2. Vorhersage-Referenz aus den VAL-Bildern (niemals TEST!)
        val_confs: List[float] = []
        val_counts: List[int] = []
        val_class_totals: Dict[str, int] = {c: 0 for c in CLASS_LABELS}

        if weights_path.is_file() and val_dir.is_dir():
            model = YOLO(str(weights_path))
            for img_p in sorted(val_dir.glob("*.jpg")):
                res = model.predict(
                    source=str(img_p),
                    imgsz=640,
                    conf=conf,
                    iou=0.45,
                    device=0 if torch.cuda.is_available() else "cpu",
                    verbose=False,
                )[0]
                confs_img: List[float] = []
                n_det = 0
                if res.boxes is not None and len(res.boxes) > 0:
                    for cf, cl in zip(
                        res.boxes.conf.cpu().tolist(),
                        res.boxes.cls.cpu().tolist(),
                    ):
                        cid = int(round(float(cl)))
                        cname = id_to_name.get(cid)
                        if cname is None:
                            continue
                        confs_img.append(float(cf))
                        val_class_totals[cname] += 1
                        n_det += 1
                val_counts.append(n_det)
                val_confs.append(round(float(np.mean(confs_img)), 4) if confs_img else 0.0)

        reference["cameras"][view] = {
            "num_train_images": len(feat_dist["brightness"]),
            "num_val_images": len(val_counts),
            "image_features": feat_dist,
            "val_predictions": {
                "mean_confidence": val_confs,
                "total_parts": val_counts,
                "class_totals": val_class_totals,
            },
        }

    # Normalbereich für "Differenz Side minus Top" (Anzahl Steine) aus VAL bestimmen
    top_val_counts = reference["cameras"].get("top", {}).get("val_predictions", {}).get("total_parts", [])
    side_val_counts = reference["cameras"].get("side", {}).get("val_predictions", {}).get("total_parts", [])
    n_pair = min(len(top_val_counts), len(side_val_counts))
    val_diffs = [int(side_val_counts[i]) - int(top_val_counts[i]) for i in range(n_pair)]
    if val_diffs:
        reference["val_diff_side_minus_top"] = {
            "values": val_diffs,
            "min": int(min(val_diffs)),
            "max": int(max(val_diffs)),
            "mean": round(float(np.mean(val_diffs)), 2),
            "p10": round(float(np.quantile(val_diffs, 0.10)), 2),
            "p90": round(float(np.quantile(val_diffs, 0.90)), 2),
        }
    else:
        reference["val_diff_side_minus_top"] = {
            "values": [],
            "min": -1,
            "max": 2,
            "mean": 0.0,
            "p10": -1.0,
            "p90": 2.0,
        }

    # Normalen Gelb-Anteil aus den VAL-Szenen bestimmen (Ebene-3-Referenz)
    from src.bom.fusion_status import fuse_bom_with_status
    from src.models.baseline import DetectionResult

    manifest_path = root / "reports" / "final_split_manifest.json"
    raw_asm = root / "data" / "raw_assemblies"
    top_w = root / "models" / stage_dir / "top_best.pt"
    side_w = root / "models" / stage_dir / "side_best.pt"
    if manifest_path.is_file() and top_w.is_file() and side_w.is_file():
        fman = json.loads(manifest_path.read_text(encoding="utf-8"))
        val_sids = list(fman.get("splits", {}).get("val", []))
        m_top = YOLO(str(top_w))
        m_side = YOLO(str(side_w))
        val_yellow = 0
        val_eval_n = 0
        for sid in val_sids:
            sjson = raw_asm / sid / "scene.json"
            if not sjson.is_file():
                continue
            sc = json.loads(sjson.read_text(encoding="utf-8"))
            t_img = raw_asm / sid / sc["views"]["top_down"]["image"]
            s_img = raw_asm / sid / sc["views"]["side"]["image"]
            if not t_img.is_file() or not s_img.is_file():
                continue

            def _to_dets(model_obj, img_file):
                r = model_obj.predict(
                    source=str(img_file),
                    imgsz=640,
                    conf=conf,
                    iou=0.45,
                    device=0 if torch.cuda.is_available() else "cpu",
                    verbose=False,
                )[0]
                out = []
                if r.boxes is not None and len(r.boxes) > 0:
                    for xyxy, cf, cl in zip(
                        r.boxes.xyxy.cpu().numpy(),
                        r.boxes.conf.cpu().numpy(),
                        r.boxes.cls.cpu().numpy(),
                    ):
                        cid = int(round(float(cl)))
                        cname = id_to_name.get(cid)
                        if cname is None:
                            continue
                        out.append(
                            DetectionResult(
                                class_id=cid,
                                class_name=cname,
                                confidence=round(float(cf), 4),
                                bbox_xyxy=tuple(int(round(float(v))) for v in xyxy),
                                color_name="unbekannt",
                            )
                        )
                return out

            fus = fuse_bom_with_status(_to_dets(m_top, t_img), _to_dets(m_side, s_img), review_conf=0.70)
            val_eval_n += 1
            if fus["ampel"] == "gelb":
                val_yellow += 1
        if val_eval_n > 0:
            reference["normal_yellow_rate"] = round(val_yellow / float(val_eval_n), 4)
            reference["val_yellow_scenes"] = val_yellow
            reference["val_total_scenes"] = val_eval_n

    out_path = root / "reports" / "monitoring_reference.json"
    out_path.write_text(json.dumps(reference, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return reference


def update_reference_from_recent_logs(
    root: Path,
    log_records: List[Dict[str, Any]],
    window: int = 15,
) -> Dict[str, Any]:
    """Übernimmt die letzten Live-Scans (mit beiden Kameras) als neue Betriebs-Referenz."""
    ref_path = root / "reports" / "monitoring_reference.json"
    base_ref = (
        json.loads(ref_path.read_text(encoding="utf-8"))
        if ref_path.is_file()
        else {"model_stage": "pilot", "cameras": {}}
    )
    valid = [
        r
        for r in log_records
        if str(r.get("source", "")) == "streamlit:dual_live"
        and not r.get("camera_missing")
        and isinstance(r.get("cameras"), dict)
        and "top" in r["cameras"]
        and "side" in r["cameras"]
    ][-window:]

    if len(valid) < 2:
        raise ValueError("Mindestens 2 aktuelle 2-Kamera-Live-Scans nötig.")

    for view in ("top", "side"):
        feats: Dict[str, List[float]] = {k: [] for k in MONITORING_FEATURES}
        confs: List[float] = []
        counts: List[int] = []
        class_totals: Dict[str, int] = {c: 0 for c in CLASS_LABELS}
        for rec in valid:
            cd = rec["cameras"][view]
            st_d = cd.get("image_stats") or {}
            for k in MONITORING_FEATURES:
                if k in st_d and st_d[k] is not None:
                    feats[k].append(float(st_d[k]))
            confs.append(float(cd.get("mean_confidence", 0.0)))
            counts.append(int(cd.get("total_parts", 0)))
            cbc = cd.get("counts_by_class") or {}
            for c in CLASS_LABELS:
                class_totals[c] += int(cbc.get(c, 0))

        base_ref.setdefault("cameras", {})[view] = {
            "num_train_images": len(feats["brightness"]),
            "num_val_images": len(confs),
            "image_features": feats,
            "val_predictions": {
                "mean_confidence": confs,
                "total_parts": counts,
                "class_totals": class_totals,
            },
        }

    base_ref["reference_source"] = f"live_calibration_last_{len(valid)}_scans"
    ref_path.write_text(json.dumps(base_ref, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return base_ref


def evaluate_three_level_monitoring(
    reference: Dict[str, Any],
    log_records: List[Dict[str, Any]],
    include_demo: bool = False,
    window: int = 30,
) -> Dict[str, Any]:
    """Wertet alle 3 Monitoring-Ebenen getrennt für Top & Side über die letzten `window` Scans aus."""
    filtered: List[Dict[str, Any]] = []
    missing_camera_count = 0

    for rec in log_records:
        src = str(rec.get("source", ""))
        if not include_demo and src == "drift_demo":
            continue
        if rec.get("camera_missing"):
            missing_camera_count += 1
            continue
        # Nur relevante Live- / Demo-Scans einbeziehen
        if src in ("streamlit:dual_live", "drift_demo") or "cameras" in rec:
            filtered.append(rec)

    recent = filtered[-window:] if window > 0 else filtered

    cameras_report: Dict[str, Any] = {}
    for view in ("top", "side"):
        ref_cam = reference.get("cameras", {}).get(view, {})
        ref_feats = ref_cam.get("image_features", {k: [] for k in MONITORING_FEATURES})
        ref_preds = ref_cam.get("val_predictions", {})

        cur_feats: Dict[str, List[float]] = {k: [] for k in MONITORING_FEATURES}
        cur_confs: List[float] = []
        cur_counts: List[int] = []
        cur_class_totals: Dict[str, int] = {c: 0 for c in CLASS_LABELS}
        infer_times: List[float] = []

        for rec in recent:
            cam_data = (rec.get("cameras") or {}).get(view)
            if cam_data is None and view == "top":
                # Rückwärtskompatibel für ältere dual_live Einträge ohne `cameras`-Feld
                cam_data = {
                    "image_stats": rec.get("image_stats") or {},
                    "mean_confidence": rec.get("mean_confidence", 0.0),
                    "total_parts": rec.get("total_parts", 0),
                    "counts_by_class": rec.get("counts_by_class") or {},
                    "inference_time_ms": rec.get("inference_time_ms", 0.0),
                }
            if cam_data is None:
                continue

            stats = cam_data.get("image_stats") or {}
            for k in MONITORING_FEATURES:
                if k in stats and stats[k] is not None:
                    cur_feats[k].append(float(stats[k]))

            if "mean_confidence" in cam_data and cam_data["mean_confidence"] is not None:
                cur_confs.append(float(cam_data["mean_confidence"]))
            if "total_parts" in cam_data and cam_data["total_parts"] is not None:
                cur_counts.append(int(cam_data["total_parts"]))
            cbc = cam_data.get("counts_by_class") or {}
            for cname in CLASS_LABELS:
                cur_class_totals[cname] += int(cbc.get(cname, 0))
            if "inference_time_ms" in cam_data and cam_data["inference_time_ms"] is not None:
                infer_times.append(float(cam_data["inference_time_ms"]))

        # Ebene 1: Data Drift (KS-Test je Merkmal; ALARM ab >= 2 Merkmalen p < 0.05)
        ks_res = compute_ks_drift_tests(ref_feats, cur_feats, p_value_threshold=0.05)
        drifted_feats = [
            fname
            for fname, finfo in ks_res["features"].items()
            if finfo.get("drift_detected")
        ]
        min_p = min(
            (finfo["p_value"] for finfo in ks_res["features"].values()),
            default=1.0,
        )
        if len(cur_feats["brightness"]) < 2:
            data_status = "gruen"
        elif len(drifted_feats) >= 2:
            data_status = "rot"
        elif len(drifted_feats) == 1:
            data_status = "gelb"
        else:
            data_status = "gruen"

        # Ebene 2: Prediction Drift (PSI)
        psi_conf = compute_psi_numeric(ref_preds.get("mean_confidence", []), cur_confs)
        psi_count = compute_psi_numeric(ref_preds.get("total_parts", []), cur_counts)
        psi_class = compute_psi_categorical(
            ref_preds.get("class_totals", {}), cur_class_totals
        )
        max_psi = max(psi_conf, psi_count, psi_class)
        pred_status = classify_psi(max_psi) if len(cur_confs) >= 2 else "gruen"

        cameras_report[view] = {
            "sample_count": len(cur_confs),
            "data_drift": {
                "status": data_status,
                "drifted_feature_count": len(drifted_feats),
                "drifted_features": drifted_feats,
                "min_p_value": round(float(min_p), 6),
                "features": ks_res["features"],
                "cur_brightness": cur_feats["brightness"],
                "ref_brightness": ref_feats.get("brightness", []),
            },
            "prediction_drift": {
                "status": pred_status,
                "max_psi": round(float(max_psi), 4),
                "psi_confidence": psi_conf,
                "psi_count": psi_count,
                "psi_class": psi_class,
                "cur_confidences": cur_confs,
                "ref_confidences": ref_preds.get("mean_confidence", []),
                "cur_class_totals": cur_class_totals,
            },
            "ops": {
                "mean_inference_ms": round(float(np.mean(infer_times)), 1) if infer_times else 0.0,
                "max_inference_ms": round(float(np.max(infer_times)), 1) if infer_times else 0.0,
            },
        }

    # Ebene 3: Qualität ohne Musterlösung (Proxy: Anteil Gelb relativ zum VAL-Normalwert)
    # Gelb ab Normalwert + 8 Prozentpunkte, Rot ab Normalwert + 13 Prozentpunkte (max. 100 %).
    # Fallback ohne Referenzwert: Gelb ab 0.90, Rot ab 0.95.
    ampel_scans = [r for r in recent if r.get("ampel") in ("gruen", "gelb")]
    n_ampel = len(ampel_scans)
    yellow_count = sum(1 for r in ampel_scans if r.get("ampel") == "gelb")
    disagree_count = sum(1 for r in ampel_scans if r.get("disagreement"))
    yellow_rate = (yellow_count / float(n_ampel)) if n_ampel > 0 else 0.0
    disagree_rate = (disagree_count / float(n_ampel)) if n_ampel > 0 else 0.0

    raw_normal_yellow = reference.get("normal_yellow_rate")
    if raw_normal_yellow is not None:
        normal_yellow_rate: float = float(raw_normal_yellow)
        yellow_threshold = round(min(1.0, normal_yellow_rate + 0.08), 4)
        red_threshold = round(min(1.0, normal_yellow_rate + 0.13), 4)
    else:
        normal_yellow_rate = -1.0
        yellow_threshold = 0.90
        red_threshold = 0.95

    if n_ampel == 0:
        proxy_status = "gruen"
    elif yellow_rate >= red_threshold:
        proxy_status = "rot"
    elif yellow_rate >= yellow_threshold:
        proxy_status = "gelb"
    else:
        proxy_status = "gruen"

    # Verlauf für Charts (mittlere Konfidenz & gleitender Gelb-Anteil)
    history = []
    running_yellow = 0
    running_ampel = 0
    for idx, rec in enumerate(recent, start=1):
        if rec.get("ampel") in ("gruen", "gelb"):
            running_ampel += 1
            if rec.get("ampel") == "gelb":
                running_yellow += 1
        diff_val = rec.get("diff_side_minus_top")
        if diff_val is None:
            cams = rec.get("cameras") or {}
            if "top" in cams and "side" in cams:
                diff_val = int(cams["side"].get("total_parts", 0)) - int(
                    cams["top"].get("total_parts", 0)
                )
        history.append(
            {
                "scan_idx": idx,
                "timestamp": str(rec.get("timestamp_utc", ""))[:19].replace("T", " "),
                "mean_confidence": float(rec.get("mean_confidence", 0.0)),
                "yellow_rate_pct": round(
                    (running_yellow / float(running_ampel)) * 100.0, 1
                )
                if running_ampel > 0
                else 0.0,
                "ampel": rec.get("ampel", "-"),
                "diff_side_minus_top": diff_val,
                "source": rec.get("source", ""),
                "model_stage": rec.get("model_stage", "-"),
                "inference_time_ms": float(rec.get("inference_time_ms", 0.0)),
            }
        )

    return {
        "window_size": len(recent),
        "include_demo": include_demo,
        "cameras": cameras_report,
        "proxy_quality": {
            "status": proxy_status,
            "evaluated_scans": n_ampel,
            "yellow_count": yellow_count,
            "yellow_rate": round(yellow_rate, 4),
            "normal_yellow_rate": None if normal_yellow_rate < 0 else round(normal_yellow_rate, 4),
            "yellow_threshold": yellow_threshold,
            "red_threshold": red_threshold,
            "disagreement_count": disagree_count,
            "disagreement_rate": round(disagree_rate, 4),
        },
        "ops": {
            "missing_camera_scans": missing_camera_count,
            "mean_total_inference_ms": round(
                float(np.mean([float(r.get("inference_time_ms", 0.0)) for r in recent])), 1
            )
            if recent
            else 0.0,
        },
        "history": history,
    }


if __name__ == "__main__":
    res = run_drift_analysis()
    print(json.dumps(res["input_drift_ks_test"], indent=2, ensure_ascii=False))
    print(json.dumps(res["performance_drift"], indent=2, ensure_ascii=False))

