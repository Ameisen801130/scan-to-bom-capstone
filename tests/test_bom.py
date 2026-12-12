"""Automatisierte Unit-Tests für den Stücklisten-Generator (BOM) und PDF-Export (Baustein 3)."""

from pathlib import Path
import numpy as np

from src.bom.generator import draw_detections_overlay, generate_bom
from src.bom.assembly_fusion import evaluate_assembly_pair, fuse_assembly_views
from src.models.baseline import DetectionResult
from src.visualization.pdf_export import export_bom_to_pdf


def test_fuse_assembly_views_counts_each_physical_variant_only_once() -> None:
    top = [
        DetectionResult(0, "LEGO 2x2", 0.95, (10, 10, 50, 50), "rot"),
        DetectionResult(0, "LEGO 2x2", 0.90, (60, 10, 100, 50), "rot"),
        DetectionResult(1, "LEGO 4x2", 0.94, (110, 10, 190, 50), "blau"),
    ]
    side = [
        DetectionResult(0, "LEGO 2x2", 0.96, (12, 12, 52, 52), "rot"),
        DetectionResult(1, "LEGO 4x2", 0.93, (112, 12, 192, 52), "blau"),
    ]

    fused = fuse_assembly_views(top, side)

    assert len(fused) == 3
    assert sum(det.class_id == 0 for det in fused) == 2
    assert sum(det.class_id == 1 for det in fused) == 1


def test_fuse_assembly_views_uses_visibility_candidates_and_inventory_limit() -> None:
    top = [
        DetectionResult(2, "LEGO 6x1", 0.88, (20, 20, 100, 40), "orange"),
    ]
    side = []
    inventory = [
        {"brick_id": "B1", "class_id": 2, "color_name": "orange"},
    ]

    fused = fuse_assembly_views(top, side, inventory)
    assert len(fused) == 1
    assert fused[0].color_name == "orange"


def test_evaluate_assembly_pair_reports_missing_variant() -> None:
    inventory = [
        {"brick_id": "B1", "class_id": 0, "color_name": "rot"},
        {"brick_id": "B2", "class_id": 0, "color_name": "rot"},
        {"brick_id": "B3", "class_id": 1, "color_name": "blau"},
    ]
    top = [
        DetectionResult(0, "LEGO 2x2", 0.95, (10, 10, 50, 50), "rot"),
        DetectionResult(1, "LEGO 4x2", 0.94, (60, 10, 140, 50), "blau"),
    ]
    side = [
        DetectionResult(0, "LEGO 2x2", 0.96, (12, 12, 52, 52), "rot"),
        DetectionResult(1, "LEGO 4x2", 0.93, (62, 12, 142, 52), "blau"),
    ]

    result = evaluate_assembly_pair(inventory, top, side)

    assert result["expected_total"] == 3
    assert result["actual_total"] == 2
    assert result["exact_bom_match"] is False
    assert result["errors"][0]["expected"] == 2
    assert result["errors"][0]["found"] == 1


def test_generate_bom_aggregates_geometry_and_color_correctly() -> None:
    """Prüft, ob Einzeldetektionen fehlerfrei nach Geometrie und Farb-Attribut aggregiert werden."""
    detections = [
        DetectionResult(0, "LEGO 2x2", 0.96, (10, 10, 50, 50), "rot"),
        DetectionResult(0, "LEGO 2x2", 0.92, (60, 10, 100, 50), "blau"),
        DetectionResult(1, "LEGO 4x2", 0.98, (120, 10, 200, 50), "gelb"),
        DetectionResult(2, "LEGO 6x1", 0.91, (220, 10, 340, 35), "orange"),
    ]
    bom = generate_bom(detections, model_name="YOLOv8n_test", inference_time_ms=18.5)

    assert bom["total_parts"] == 4
    assert bom["total_studs"] == (2 * 4) + (1 * 8) + (1 * 6)
    assert bom["counts_by_class"] == {"LEGO 2x2": 2, "LEGO 4x2": 1, "LEGO 6x1": 1}
    assert len(bom["positions_by_geometry"]) == 3
    assert len(bom["positions_by_variant"]) == 4

    pos_2x2 = bom["positions_by_geometry"][0]
    assert pos_2x2["part_number"] == "STB-LEGO-2X2"
    assert pos_2x2["quantity"] == 2
    assert pos_2x2["color_breakdown"] == {"rot": 1, "blau": 1}


def test_export_bom_to_pdf_creates_valid_pdf_file(tmp_path: Path) -> None:
    """Prüft, ob der PDF-Export eine gültige PDF-Datei (%PDF-Header) erzeugt."""
    detections = [
        DetectionResult(0, "LEGO 2x2", 0.95, (20, 20, 80, 80), "rot"),
        DetectionResult(1, "LEGO 4x2", 0.94, (100, 20, 200, 80), "gruen"),
    ]
    bom = generate_bom(detections, model_name="YOLOv8n")
    dummy_img = np.full((240, 320, 3), 240, dtype=np.uint8)
    overlay = draw_detections_overlay(dummy_img, detections)

    pdf_file = tmp_path / "test_bom.pdf"
    out = export_bom_to_pdf(bom, pdf_file, annotated_bgr_image=overlay)

    assert out.exists()
    raw = out.read_bytes()
    assert raw.startswith(b"%PDF")
    assert len(raw) > 1000

