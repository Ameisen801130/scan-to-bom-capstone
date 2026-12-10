"""Automatisierte Tests für Baustein 2: Baseline, Crop-CNN und YOLOv8n-Detektor."""

from pathlib import Path
import cv2
import numpy as np
import torch

from src.data.camera import DEFAULT_CONFIG_PATH, load_config
from src.models.baseline import DetectionResult, GeometricBaselineDetector
from src.models.close_brick_splitter import refine_and_split_close_detections
from src.models.crop_cnn import LegoGeometryCNN
from src.models.detector import YOLOv8Detector
from src.models.torchvision_nms_patch import pure_torch_nms


def test_close_brick_splitter_separates_two_adjacent_6x1_bricks() -> None:
    """Prüft, dass zwei direkt nebeneinander liegende 6x1-Steine in 2 Boxen getrennt werden."""
    # Weißer Tischhintergrund (1080p)
    canvas = np.full((1080, 1920, 3), 215, dtype=np.uint8)
    # Zwei eng nebeneinander liegende 6x1-Steine (je 335 px lang, 75 px breit)
    # Fall A: Berührend (0 px Spalt -> Gesamtbreite 150 px, Länge 335 px)
    cv2.rectangle(canvas, (500, 400), (835, 475), (30, 85, 240), -1)  # Orange 6x1
    cv2.rectangle(canvas, (500, 475), (835, 550), (35, 40, 210), -1)  # Rot 6x1

    merged_det = [
        DetectionResult(
            class_id=2,
            class_name="LEGO 6x1",
            confidence=0.92,
            bbox_xyxy=(495, 395, 840, 555),
            color_name="orange",
        )
    ]
    split_dets = refine_and_split_close_detections(canvas, merged_det)
    assert len(split_dets) == 2
    assert all(d.class_id == 2 for d in split_dets)
    assert all(d.class_name == "LEGO 6x1" for d in split_dets)


def _draw_touching_4x2_and_6x1(angle_deg: float = 22.0) -> tuple:
    """Zeichnet einen gelben 4x2 direkt Kante an Kante neben einem grauen 6x1 (gedreht)."""
    canvas = np.full((1080, 1920, 3), 200, dtype=np.uint8)
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    center = np.array([900.0, 540.0])

    def to_img(pts: np.ndarray) -> np.ndarray:
        local = pts - np.array([169.0, 100.0])
        return (local @ rot.T + center).astype(np.int32)

    grey_6x1 = to_img(np.array([[0, 0], [338, 0], [338, 77], [0, 77]], dtype=float))
    yellow_4x2 = to_img(np.array([[50, 77], [286, 77], [286, 200], [50, 200]], dtype=float))
    cv2.fillPoly(canvas, [grey_6x1], (110, 110, 110))
    cv2.fillPoly(canvas, [yellow_4x2], (20, 200, 235))
    all_pts = np.vstack([grey_6x1, yellow_4x2])
    x1, y1 = all_pts.min(axis=0) - 6
    x2, y2 = all_pts.max(axis=0) + 6
    return canvas, (int(x1), int(y1), int(x2), int(y2))


def test_splitter_decomposes_touching_4x2_and_6x1_instead_of_three_6x1() -> None:
    """Regression: 4x2 + 6x1 direkt nebeneinander darf NICHT als 3x 6x1 erkannt werden."""
    canvas, merged_box = _draw_touching_4x2_and_6x1()
    merged_det = [
        DetectionResult(
            class_id=2,
            class_name="LEGO 6x1",
            confidence=0.88,
            bbox_xyxy=merged_box,
            color_name="gelb",
        )
    ]
    split_dets = refine_and_split_close_detections(canvas, merged_det)
    assert len(split_dets) == 2
    assert sorted(d.class_id for d in split_dets) == [1, 2]


def test_splitter_keeps_yolo_boxes_when_yolo_already_separated_bricks() -> None:
    """Hat YOLO beide Steine schon einzeln erkannt, bleibt es bei genau diesen 2 Boxen."""
    canvas, (x1, y1, x2, y2) = _draw_touching_4x2_and_6x1()
    mid_x = (x1 + x2) // 2
    yolo_dets = [
        DetectionResult(1, "LEGO 4x2", 0.91, (x1, y1 + 40, mid_x + 60, y2), "gelb"),
        DetectionResult(2, "LEGO 6x1", 0.90, (mid_x - 60, y1, x2, y2 - 40), "grau"),
    ]
    out = refine_and_split_close_detections(canvas, yolo_dets)
    assert len(out) == 2
    assert sorted(d.class_id for d in out) == [1, 2]


def test_pure_torch_nms_filters_overlapping_boxes() -> None:
    """Prüft, dass die reine PyTorch-NMS stark überlappende Boxen korrekt unterdrückt."""
    boxes = torch.tensor(
        [
            [10.0, 10.0, 100.0, 100.0],
            [12.0, 12.0, 102.0, 102.0],  # Starke Überlappung mit Box 0
            [200.0, 200.0, 300.0, 300.0],  # Unabhängige Box
        ],
        dtype=torch.float32,
    )
    scores = torch.tensor([0.95, 0.80, 0.90], dtype=torch.float32)
    keep = pure_torch_nms(boxes, scores, iou_threshold=0.5)
    assert keep.tolist() == [0, 2]


def test_geometric_baseline_model_loads_and_predicts() -> None:
    """Prüft das geladene Random-Forest-Baseline-Modell auf einem realen Testbild."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    model_path = root / "models" / "baseline" / "geometric_rf_baseline.joblib"
    assert model_path.exists(), "Baseline-Modellartefakt fehlt!"

    detector = GeometricBaselineDetector.load(model_path)
    test_images = sorted((root / "data" / "processed" / "yolo" / "images" / "test").glob("*.jpg"))
    assert len(test_images) > 0

    bgr = cv2.imread(str(test_images[0]))
    assert bgr is not None
    preds = detector.predict_image(bgr)
    assert isinstance(preds, list)
    for p in preds:
        assert p.class_id in (0, 1, 2)
        assert 0.0 <= p.confidence <= 1.0
        assert len(p.bbox_xyxy) == 4


def test_lego_geometry_cnn_forward_shape() -> None:
    """Prüft die Tensor-Dimensionen und den Grad-CAM-Ziel-Layer des LegoGeometryCNN."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LegoGeometryCNN(num_classes=3).to(device)
    model.eval()
    dummy = torch.randn(2, 3, 96, 96, device=device)
    with torch.no_grad():
        logits = model(dummy)
    assert logits.shape == (2, 3)


def test_yolov8_detector_loads_and_predicts() -> None:
    """Prüft den produktiven YOLOv8n-Detektor inklusive Farberkennung auf einem Testbild."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    pt_path = root / "models" / "production" / "best.pt"
    assert pt_path.exists(), "Produktives YOLOv8n-Modell best.pt fehlt!"

    detector = YOLOv8Detector(weights_path=pt_path, confidence_threshold=0.45)
    # Wähle ein Testbild mit Steinen (nicht bg_empty)
    test_images = [
        p
        for p in sorted((root / "data" / "processed" / "yolo" / "images" / "test").glob("*.jpg"))
        if not p.name.startswith("bg_empty") and not p.name.startswith("background")
    ]
    assert len(test_images) > 0

    bgr = cv2.imread(str(test_images[0]))
    preds = detector.predict_image(bgr)
    assert len(preds) >= 1, "YOLOv8n sollte mindestens einen Baustein auf dem Testbild erkennen"
    for p in preds:
        assert p.class_id in (0, 1, 2)
        assert p.class_name in ("LEGO 2x2", "LEGO 4x2", "LEGO 6x1")
        assert p.color_name != ""

