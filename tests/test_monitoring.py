"""Automatisierte Tests für Monitoring-Logging und statistische Drift-Erkennung (Baustein 4)."""

from pathlib import Path
import numpy as np

from src.bom.generator import generate_bom
from src.models.baseline import DetectionResult
from src.monitoring.drift import compute_ks_drift_tests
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

