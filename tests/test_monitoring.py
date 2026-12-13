"""Automatisierte Tests für Monitoring-Logging und statistische Drift-Erkennung (Baustein 4)."""

from pathlib import Path
import numpy as np

from src.bom.generator import generate_bom
from src.models.baseline import DetectionResult
from src.monitoring.drift import (
    apply_synthetic_drift,
    classify_psi,
    compute_ks_drift_tests,
    compute_psi_categorical,
    compute_psi_numeric,
    evaluate_three_level_monitoring,
)
from src.monitoring.logger import log_prediction_event, read_prediction_logs


def test_prediction_logger_writes_and_reads_jsonl(tmp_path: Path) -> None:
    """Prüft das Schreiben und Einlesen von Vorhersage-Events im JSONL-Format."""
    log_file = tmp_path / "predictions_test.jsonl"
    dummy_img = np.full((200, 300, 3), 210, dtype=np.uint8)
    dets = [DetectionResult(0, "LEGO 2x2", 0.94, (10, 10, 60, 60), "rot")]
    bom = generate_bom(dets, model_name="yolov8n", inference_time_ms=22.4)

    event = log_prediction_event(
        bgr_image=dummy_img,
        detections=dets,
        bom_data=bom,
        model_name="yolov8n",
        inference_time_ms=22.4,
        source="pytest",
        log_path=log_file,
    )
    assert event["total_parts"] == 1
    records = read_prediction_logs(log_path=log_file)
    assert len(records) == 1
    assert records[0]["bom_id"] == bom["bom_id"]
    assert records[0]["counts_by_class"]["LEGO 2x2"] == 1


def test_ks_drift_test_detects_shifted_distribution() -> None:
    """Prüft, ob der Kolmogorov-Smirnov-Test signifikanten Covariate Shift erkennt."""
    ref = {
        "brightness": [175.0, 176.5, 174.2, 177.1, 175.8, 176.0, 174.9, 175.3],
        "contrast": [22.0, 21.5, 22.4, 21.8, 22.1, 22.3, 21.7, 22.2],
        "sharpness": [110.0, 112.0, 108.5, 111.0, 109.5, 110.8, 111.2, 109.9],
        "saturation": [18.0, 19.0, 17.5, 18.2, 18.8, 17.9, 18.4, 18.1],
    }
    # Deutlich dunklere & kontrastveränderte Verteilung (Simulierter Beleuchtungs-Drift)
    drifted = {
        "brightness": [120.0, 125.0, 118.0, 122.0, 119.5, 121.0, 123.5, 117.8],
        "contrast": [45.0, 48.0, 42.0, 46.5, 44.0, 47.2, 43.8, 45.9],
        "sharpness": [109.0, 111.5, 108.0, 110.2, 109.8, 110.5, 111.0, 109.2],
        "saturation": [18.1, 18.9, 17.6, 18.3, 18.7, 18.0, 18.2, 18.4],
    }
    res = compute_ks_drift_tests(ref, drifted, p_value_threshold=0.05)
    assert res["overall_input_drift_detected"] is True
    assert res["features"]["brightness"]["drift_detected"] is True
    assert res["features"]["contrast"]["drift_detected"] is True
    assert res["features"]["sharpness"]["drift_detected"] is False


def test_psi_numeric_and_categorical_classification() -> None:
    ref = [0.85, 0.87, 0.88, 0.86, 0.90, 0.89, 0.84, 0.88, 0.91, 0.86]
    similar = [0.86, 0.88, 0.87, 0.85, 0.89, 0.90, 0.86, 0.87, 0.88, 0.85]
    shifted = [0.42, 0.45, 0.40, 0.48, 0.44, 0.46, 0.41, 0.43, 0.47, 0.45]

    psi_ok = compute_psi_numeric(ref, similar)
    psi_bad = compute_psi_numeric(ref, shifted)
    assert classify_psi(psi_ok) == "gruen"
    assert classify_psi(psi_bad) == "rot"

    psi_cat_ok = compute_psi_categorical(
        {"LEGO 2x2": 10, "LEGO 4x2": 10, "LEGO 6x1": 10},
        {"LEGO 2x2": 11, "LEGO 4x2": 10, "LEGO 6x1": 9},
    )
    psi_cat_bad = compute_psi_categorical(
        {"LEGO 2x2": 10, "LEGO 4x2": 10, "LEGO 6x1": 10},
        {"LEGO 2x2": 28, "LEGO 4x2": 1, "LEGO 6x1": 1},
    )
    assert classify_psi(psi_cat_ok) == "gruen"
    assert classify_psi(psi_cat_bad) == "rot"


def test_three_level_monitoring_alarms_and_demo_filtering() -> None:
    ref = {
        "normal_yellow_rate": 0.40,
        "cameras": {
            "top": {
                "image_features": {
                    "brightness": [145.0] * 10,
                    "contrast": [22.0] * 10,
                    "sharpness": [10.0] * 10,
                    "saturation": [18.0] * 10,
                },
                "val_predictions": {
                    "mean_confidence": [0.90, 0.91, 0.89, 0.92, 0.88, 0.90],
                    "total_parts": [3, 3, 4, 3, 2, 3],
                    "class_totals": {"LEGO 2x2": 6, "LEGO 4x2": 6, "LEGO 6x1": 6},
                },
            },
            "side": {
                "image_features": {
                    "brightness": [195.0] * 10,
                    "contrast": [24.0] * 10,
                    "sharpness": [3.0] * 10,
                    "saturation": [16.0] * 10,
                },
                "val_predictions": {
                    "mean_confidence": [0.89, 0.90, 0.88, 0.91, 0.87, 0.90],
                    "total_parts": [3, 3, 4, 3, 2, 3],
                    "class_totals": {"LEGO 2x2": 6, "LEGO 4x2": 6, "LEGO 6x1": 6},
                },
            },
        }
    }
    normal_logs = [
        {
            "timestamp_utc": f"2026-12-12T08:00:0{i}+00:00",
            "source": "streamlit:dual_live",
            "model_stage": "Pilot",
            "ampel": "gruen",
            "disagreement": False,
            "mean_confidence": 0.90,
            "inference_time_ms": 110.0,
            "cameras": {
                "top": {
                    "image_stats": {"brightness": 145.0, "contrast": 22.0, "sharpness": 10.0, "saturation": 18.0},
                    "mean_confidence": 0.90,
                    "total_parts": 3,
                    "counts_by_class": {"LEGO 2x2": 1, "LEGO 4x2": 1, "LEGO 6x1": 1},
                    "inference_time_ms": 55.0,
                },
                "side": {
                    "image_stats": {"brightness": 195.0, "contrast": 24.0, "sharpness": 3.0, "saturation": 16.0},
                    "mean_confidence": 0.89,
                    "total_parts": 3,
                    "counts_by_class": {"LEGO 2x2": 1, "LEGO 4x2": 1, "LEGO 6x1": 1},
                    "inference_time_ms": 55.0,
                },
            },
        }
        for i in range(5)
    ]
    demo_drifted = [
        {
            "timestamp_utc": f"2026-12-12T08:01:0{i}+00:00",
            "source": "drift_demo",
            "model_stage": "Pilot",
            "ampel": "gelb",
            "disagreement": True,
            "mean_confidence": 0.45,
            "inference_time_ms": 120.0,
            "cameras": {
                "top": {
                    "image_stats": {"brightness": 240.0, "contrast": 55.0, "sharpness": 1.0, "saturation": 45.0},
                    "mean_confidence": 0.45,
                    "total_parts": 1,
                    "counts_by_class": {"LEGO 2x2": 1, "LEGO 4x2": 0, "LEGO 6x1": 0},
                    "inference_time_ms": 60.0,
                },
                "side": {
                    "image_stats": {"brightness": 250.0, "contrast": 60.0, "sharpness": 0.5, "saturation": 40.0},
                    "mean_confidence": 0.42,
                    "total_parts": 0,
                    "counts_by_class": {"LEGO 2x2": 0, "LEGO 4x2": 0, "LEGO 6x1": 0},
                    "inference_time_ms": 60.0,
                },
            },
        }
        for i in range(10)
    ]

    # Ohne Demo-Scans: alles grün
    res_clean = evaluate_three_level_monitoring(ref, normal_logs + demo_drifted, include_demo=False)
    assert res_clean["window_size"] == 5
    assert res_clean["cameras"]["top"]["data_drift"]["status"] == "gruen"
    assert res_clean["proxy_quality"]["status"] == "gruen"

    # Mit Demo-Scans: Data Drift Alarm (>=2 Merkmale), Prediction Drift rot, Proxy Warnung (>= 0.40 + 0.13 = 0.53)
    res_demo = evaluate_three_level_monitoring(ref, normal_logs + demo_drifted, include_demo=True)
    assert res_demo["window_size"] == 15
    assert res_demo["cameras"]["top"]["data_drift"]["status"] == "rot"
    assert res_demo["cameras"]["top"]["prediction_drift"]["status"] == "rot"
    assert res_demo["proxy_quality"]["status"] == "rot"
    assert res_demo["proxy_quality"]["yellow_threshold"] == 0.48
    assert res_demo["proxy_quality"]["red_threshold"] == 0.53
    assert res_demo["proxy_quality"]["yellow_rate"] > 0.53

    # Fallback-Prüfung ohne normal_yellow_rate: Gelb ab 0.90, Rot ab 0.95
    ref_no_norm = {"cameras": ref["cameras"]}
    res_fallback = evaluate_three_level_monitoring(ref_no_norm, normal_logs + demo_drifted, include_demo=True)
    assert res_fallback["proxy_quality"]["yellow_threshold"] == 0.90
    assert res_fallback["proxy_quality"]["red_threshold"] == 0.95
    assert res_fallback["proxy_quality"]["status"] == "gruen"  # 10/15 = 66.7% < 90%


def test_apply_synthetic_drift_modes() -> None:
    img = np.full((120, 160, 3), 100, dtype=np.uint8)
    img[30:90, 40:120] = (40, 180, 220)
    bright = apply_synthetic_drift(img, "brightness")
    blurred = apply_synthetic_drift(img, "blur")
    jpeg20 = apply_synthetic_drift(img, "jpeg20")
    assert bright.shape == img.shape and float(bright.mean()) > float(img.mean()) * 1.3
    assert blurred.shape == img.shape
    assert jpeg20.shape == img.shape

