"""Unit-Tests für die 2-Kamera-Fusion mit Ampel-Entscheidungslogik."""

from src.bom.fusion_status import fuse_bom_with_status
from src.models.baseline import DetectionResult


def _det(class_id: int, conf: float = 0.90, color: str = "rot") -> DetectionResult:
    names = {0: "LEGO 2x2", 1: "LEGO 4x2", 2: "LEGO 6x1"}
    return DetectionResult(
        class_id=class_id,
        class_name=names[class_id],
        confidence=conf,
        bbox_xyxy=(10, 10, 100, 100),
        color_name=color,
    )


def test_fusion_status_green_when_cameras_agree_and_confident() -> None:
    top_dets = [_det(0, 0.92, "rot"), _det(1, 0.88, "blau")]
    side_dets = [_det(0, 0.85, "rot"), _det(1, 0.81, "blau")]

    res = fuse_bom_with_status(top_dets, side_dets, review_conf=0.70)

    assert res["ampel"] == "gruen"
    assert res["gruende"] == ["Beide Kameras stimmen überein"]
    assert res["counts"] == {0: 1, 1: 1, 2: 0}
    assert res["diff_side_minus_top"] == 0
    assert len(res["detections"]) == 2


def test_fusion_status_green_on_normal_occlusion_side_sees_more() -> None:
    # Verdeckungsfall: Top sieht 1x 4x2, Side sieht 1x 4x2 + 2 verdeckte 2x2 -> GRÜN!
    top_dets = [_det(1, 0.91, "rot")]
    side_dets = [_det(1, 0.88, "rot"), _det(0, 0.86, "blau"), _det(0, 0.84, "gelb")]

    res = fuse_bom_with_status(top_dets, side_dets, review_conf=0.70)

    assert res["ampel"] == "gruen"
    assert res["counts"] == {0: 2, 1: 1, 2: 0}
    assert res["diff_side_minus_top"] == 2
    assert res["gruende"] == ["Seitenkamera sieht 2 verdeckte Steine zusätzlich"]
    assert len(res["detections"]) == 3


def test_fusion_status_yellow_on_opposing_counts_pattern() -> None:
    # Gegenläufiges Muster: Top > Side bei 4x2 UND Side > Top bei 6x1 -> GELB!
    top_dets = [_det(1, 0.93, "gelb")]
    side_dets = [_det(2, 0.91, "gruen")]

    res = fuse_bom_with_status(top_dets, side_dets, review_conf=0.70)

    assert res["ampel"] == "gelb"
    assert res["counts"] == {0: 0, 1: 1, 2: 1}
    assert res["diff_side_minus_top"] == 0
    assert any("Gegenläufiges Muster" in g for g in res["gruende"])
    assert len(res["detections"]) == 2


def test_fusion_status_yellow_on_low_confidence_counted_brick() -> None:
    # Side gewinnt bei LEGO 2x2 und hat dort einen unsicheren Stein mit 62 % -> GELB!
    top_dets = [_det(0, 0.90, "rot")]
    side_dets = [_det(0, 0.88, "rot"), _det(0, 0.62, "blau")]

    res = fuse_bom_with_status(top_dets, side_dets, review_conf=0.70)

    assert res["ampel"] == "gelb"
    assert res["counts"] == {0: 2, 1: 0, 2: 0}
    assert res["diff_side_minus_top"] == 1
    assert "Unsicherer Stein: LEGO 2x2 mit 62 % (Side)" in res["gruende"]
    assert len(res["detections"]) == 2
    assert {d.color_name for d in res["detections"]} == {"rot", "blau"}
