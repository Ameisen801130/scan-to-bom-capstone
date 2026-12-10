"""FastAPI-Produktionsservice für Scan-to-BOM (Baustein 3 – Deployment & MLOps).

Endpunkte:
- `GET /health`: System-, Kamera-, GPU- und Modell-Bereitschaftsprüfung.
- `POST /predict`: Nimmt ein Bild (`multipart/form-data`) entgegen, führt die
  LEGO-Bausteinerkennung (`yolov8n` oder `baseline_rf`) aus, generiert die
  automatische Stückliste (BOM) und protokolliert den Request im Monitoring-Log.
- `POST /predict/pdf`: Führt die Erkennung aus und liefert direkt den fertigen
  DIN-A4 PDF-Stücklistenbericht zurück.
"""

from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Optional

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
import numpy as np
import torch

from src.bom.generator import draw_detections_overlay, generate_bom
from src.data.camera import DEFAULT_CONFIG_PATH, compute_frame_stats, load_config
from src.models.baseline import GeometricBaselineDetector
from src.models.detector import YOLOv8Detector
from src.monitoring.logger import log_prediction_event
from src.visualization.pdf_export import export_bom_to_pdf

app = FastAPI(
    title="Scan-to-BOM (STB) – KI-Stücklisten-API",
    description=(
        "REST-API zur kamerabasierten LEGO-Einzelsteinerkennung (2x2, 4x2, 6x1) "
        "und automatischen Stücklistenerstellung auf NVIDIA Jetson Orin NX."
    ),
    version="1.0.0",
)

_MODEL_CACHE: Dict[str, Any] = {}


def _get_detectors() -> Dict[str, Any]:
    """Lädt das produktive YOLOv8n-Modell und die Geometrie-Baseline verzögert (Lazy Singleton)."""
    if _MODEL_CACHE:
        return _MODEL_CACHE

    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    conf_thr = float(cfg["api"].get("confidence_threshold", 0.50))
    iou_thr = float(cfg["api"].get("iou_threshold", 0.45))

    yolo_pt = root / "models" / "production" / "best.pt"
    if yolo_pt.exists():
        _MODEL_CACHE["yolov8n"] = YOLOv8Detector(
            weights_path=yolo_pt,
            confidence_threshold=conf_thr,
            iou_threshold=iou_thr,
        )

    base_joblib = root / "models" / "baseline" / "geometric_rf_baseline.joblib"
    if base_joblib.exists():
        _MODEL_CACHE["baseline_rf"] = GeometricBaselineDetector.load(base_joblib)

    return _MODEL_CACHE


def _decode_upload_to_bgr(file_bytes: bytes) -> np.ndarray:
    """Dekodiert hochgeladene Bild-Bytes sicher in ein OpenCV-BGR-Array."""
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Leere Bilddatei übergeben.")
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Ungültiges Bildformat. Bitte JPEG oder PNG übergeben.",
        )
    return bgr


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Prüft den Gesundheitszustand des API-Services, der GPU und der geladenen Modelle."""
    detectors = _get_detectors()
    cfg = load_config(DEFAULT_CONFIG_PATH)
    return {
        "status": "healthy" if detectors else "degraded",
        "project": cfg["project"]["name"],
        "version": cfg["project"]["version"],
        "phase": cfg["project"]["phase"],
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "loaded_models": list(detectors.keys()),
    }


@app.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(...),
    model_type: str = Query(
        "yolov8n",
        description="Auswahl des Modells: 'yolov8n' (Hauptmodell) oder 'baseline_rf' (Geometrie-Baseline)",
    ),
    confidence_threshold: Optional[float] = Query(
        None,
        ge=0.05,
        le=0.99,
        description="Optionaler Konfidenz-Schwellenwert für YOLOv8n",
    ),
) -> Dict[str, Any]:
    """Erkennt LEGO-Bausteine im hochgeladenen Bild und gibt die Stückliste (BOM) als JSON zurück."""
    raw_bytes = await file.read()
    bgr = _decode_upload_to_bgr(raw_bytes)

    detectors = _get_detectors()
    if model_type not in detectors:
        raise HTTPException(
            status_code=404,
            detail=f"Modell '{model_type}' nicht verfügbar. Geladene Modelle: {list(detectors.keys())}",
        )

    detector = detectors[model_type]
    t0 = time.perf_counter()
    if model_type == "yolov8n":
        detections = detector.predict_image(bgr, confidence_threshold=confidence_threshold)
    else:
        detections = detector.predict_image(bgr)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    bom = generate_bom(
        detections=detections,
        model_name=model_type,
        inference_time_ms=infer_ms,
    )
    img_stats = compute_frame_stats(bgr)

    log_prediction_event(
        bgr_image=bgr,
        detections=detections,
        bom_data=bom,
        model_name=model_type,
        inference_time_ms=infer_ms,
        source="fastapi_predict",
    )

    return {
        "status": "success",
        "filename": file.filename,
        "image_resolution": {"width": int(bgr.shape[1]), "height": int(bgr.shape[0])},
        "image_quality": img_stats,
        "bom": bom,
    }


@app.post("/predict/pdf")
async def predict_pdf_endpoint(
    file: UploadFile = File(...),
    model_type: str = Query("yolov8n"),
    confidence_threshold: Optional[float] = Query(None, ge=0.05, le=0.99),
) -> FileResponse:
    """Führt die Bausteinerkennung aus und liefert einen druckfertigen PDF-Stücklistenbericht."""
    raw_bytes = await file.read()
    bgr = _decode_upload_to_bgr(raw_bytes)

    detectors = _get_detectors()
    if model_type not in detectors:
        raise HTTPException(status_code=404, detail=f"Modell '{model_type}' nicht verfügbar.")

    detector = detectors[model_type]
    t0 = time.perf_counter()
    if model_type == "yolov8n":
        detections = detector.predict_image(bgr, confidence_threshold=confidence_threshold)
    else:
        detections = detector.predict_image(bgr)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    bom = generate_bom(detections=detections, model_name=model_type, inference_time_ms=infer_ms)
    annotated = draw_detections_overlay(bgr, detections)

    tmp_pdf = Path(tempfile.mktemp(suffix=f"_{bom['bom_id']}.pdf"))
    export_bom_to_pdf(bom_data=bom, output_pdf_path=tmp_pdf, annotated_bgr_image=annotated)

    return FileResponse(
        path=str(tmp_pdf),
        media_type="application/pdf",
        filename=f"{bom['bom_id']}.pdf",
    )

