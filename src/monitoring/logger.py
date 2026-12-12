"""Strukturiertes Request- und Prediction-Logging (JSON Lines) für Baustein 4.

Jede Vorhersage (egal ob über FastAPI `/predict` oder die Streamlit-Oberfläche)
wird revisionssicher mit Zeitstempel, Bildqualitäts-Kennzahlen (Helligkeit,
Kontrast, Laplace-Schärfe), Modellname, Latenzzeit (ms), erkannten Stückzahlen
und Konfidenzwerten in `logs/predictions.jsonl` protokolliert.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np

from src.data.camera import DEFAULT_CONFIG_PATH, compute_frame_stats, load_config
from src.models.baseline import DetectionResult


def get_default_log_path() -> Path:
    """Ermittelt den konfigurierten Pfad zur JSONL-Logdatei."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    rel = cfg.get("monitoring", {}).get("log_file", "logs/predictions.jsonl")
    return root / rel


def log_prediction_event(
    bgr_image: Optional[np.ndarray],
    detections: List[DetectionResult],
    bom_data: Dict[str, Any],
    model_name: str,
    inference_time_ms: float,
    source: str = "api",
    log_path: Optional[Path] = None,
    model_stage: Optional[str] = None,
    ampel: Optional[str] = None,
    disagreement: Optional[bool] = None,
    diff_side_minus_top: Optional[int] = None,
    camera_missing: bool = False,
    cameras: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Berechnet Bild- & Vorhersage-Kennzahlen und hängt einen JSONL-Eintrag an."""
    target_path = Path(log_path) if log_path is not None else get_default_log_path()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    img_stats: Dict[str, float] = {}
    if bgr_image is not None and bgr_image.size > 0:
        img_stats = compute_frame_stats(bgr_image)
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        img_stats["saturation"] = round(float(np.mean(hsv[:, :, 1])), 2)

    confidences = [float(d.confidence) for d in detections]
    mean_conf = round(float(np.mean(confidences)), 4) if confidences else 0.0
    min_conf = round(float(np.min(confidences)), 4) if confidences else 0.0

    event: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "bom_id": bom_data.get("bom_id", ""),
        "source": source,
        "model_name": model_name,
        "inference_time_ms": round(float(inference_time_ms), 2),
        "image_stats": img_stats,
        "total_parts": len(detections),
        "counts_by_class": bom_data.get("counts_by_class", {}),
        "mean_confidence": mean_conf,
        "min_confidence": min_conf,
    }
    if model_stage is not None:
        event["model_stage"] = model_stage
    if ampel is not None:
        event["ampel"] = ampel
    if disagreement is not None:
        event["disagreement"] = bool(disagreement)
    if diff_side_minus_top is not None:
        event["diff_side_minus_top"] = int(diff_side_minus_top)
    if camera_missing:
        event["camera_missing"] = True
    if cameras is not None:
        event["cameras"] = cameras

    with target_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")

    return event


def read_prediction_logs(log_path: Optional[Path] = None, limit: int = 500) -> List[Dict[str, Any]]:
    """Liest die letzten `limit` Einträge aus der JSONL-Protokolldatei."""
    target_path = Path(log_path) if log_path is not None else get_default_log_path()
    if not target_path.exists():
        return []

    records: List[Dict[str, Any]] = []
    for line in target_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records[-limit:]

