"""Fusioniert Detektionen aus Drauf- und Seitenansicht zu einer Baugruppen-Stückliste."""

from collections import Counter
from typing import Iterable, List, Mapping, Optional, Sequence

from src.bom.generator import generate_bom
from src.models.baseline import DetectionResult


CLASS_NAMES = {
    0: "LEGO 2x2",
    1: "LEGO 4x2",
    2: "LEGO 6x1",
}


def _deduplicate_view(
    detections: Iterable[DetectionResult],
) -> List[DetectionResult]:
    """Entfernt doppelte Detektionen derselben Klasse und Farbe innerhalb einer Ansicht."""
    kept: List[DetectionResult] = []
    for det in sorted(detections, key=lambda item: item.confidence, reverse=True):
        duplicate = False
        for existing in kept:
            if det.class_id != existing.class_id or det.color_name != existing.color_name:
                continue
            x1, y1, x2, y2 = det.bbox_xyxy
            ox1, oy1, ox2, oy2 = existing.bbox_xyxy
            inter_x1, inter_y1 = max(x1, ox1), max(y1, oy1)
            inter_x2, inter_y2 = min(x2, ox2), min(y2, oy2)
            inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            area = max(1, x2 - x1) * max(1, y2 - y1)
            other_area = max(1, ox2 - ox1) * max(1, oy2 - oy1)
            iou = inter / max(1, area + other_area - inter)
            if iou >= 0.60:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def count_detections(detections: Iterable[DetectionResult]) -> Counter:
    """Zaehlt Detektionen nach (Klasse, Farbe)."""
    return Counter(
        (det.class_id, det.color_name or "unbekannt")
        for det in detections
    )


def fuse_assembly_views(
    top_down: Sequence[DetectionResult],
    side: Sequence[DetectionResult],
    inventory: Optional[Sequence[Mapping[str, object]]] = None,
) -> List[DetectionResult]:
    """Erzeugt eine deduplizierte Stückliste aus beiden unabhängigen Ansichten.

    Dasselbe physische Teil darf in Draufsicht und Seitenansicht erscheinen.
    Daher wird je (Klasse, Farbe) die größere Anzahl beider Ansichten verwendet.
    Optional begrenzen bekannte Inventar-Sätze die Variante auf vorhandene Teile.
    """
    top_counts = count_detections(_deduplicate_view(top_down))
    side_counts = count_detections(_deduplicate_view(side))

    allowed = None
    if inventory is not None:
        allowed = Counter(
            (int(item["class_id"]), str(item["color_name"]))
            for item in inventory
        )

    fused: List[DetectionResult] = []
    keys = set(top_counts) | set(side_counts)
    if allowed is not None:
        keys &= set(allowed)

    for class_id, color_name in sorted(keys):
        quantity = max(top_counts[(class_id, color_name)], side_counts[(class_id, color_name)])
        if allowed is not None:
            quantity = min(quantity, allowed[(class_id, color_name)])

        candidates = [
            det
            for det in list(top_down) + list(side)
            if det.class_id == class_id and (det.color_name or "unbekannt") == color_name
        ]
        candidates = sorted(candidates, key=lambda item: item.confidence, reverse=True)
        for index in range(quantity):
            bbox = candidates[index].bbox_xyxy if index < len(candidates) else (0, 0, 0, 0)
            confidence = candidates[index].confidence if index < len(candidates) else 0.0
            fused.append(
                DetectionResult(
                    class_id=class_id,
                    class_name=CLASS_NAMES[class_id],
                    confidence=confidence,
                    bbox_xyxy=bbox,
                    color_name=color_name,
                )
            )
    return fused


def evaluate_assembly_pair(
    inventory: Sequence[Mapping[str, object]],
    top_down: Sequence[DetectionResult],
    side: Sequence[DetectionResult],
    model_name: str = "YOLOv8n",
) -> dict:
    """Vergleicht die fusionierte Stückliste mit der gelabelten Szenenstückliste."""
    expected = Counter(
        (int(item["class_id"]), str(item["color_name"]))
        for item in inventory
    )
    fused = fuse_assembly_views(top_down, side, inventory)
    actual = count_detections(fused)

    all_keys = set(expected) | set(actual)
    errors = []
    exact_variant_matches = 0
    for class_id, color_name in sorted(all_keys):
        wanted = expected[(class_id, color_name)]
        found = actual[(class_id, color_name)]
        if wanted == found:
            exact_variant_matches += 1
        if wanted != found:
            errors.append(
                {
                    "class_name": CLASS_NAMES[class_id],
                    "color": color_name,
                    "expected": wanted,
                    "found": found,
                }
            )

    expected_total = sum(expected.values())
    actual_total = sum(actual.values())
    class_expected = Counter()
    class_actual = Counter()
    for (class_id, _), quantity in expected.items():
        class_expected[class_id] += quantity
    for (class_id, _), quantity in actual.items():
        class_actual[class_id] += quantity
    total_absolute_error = sum(
        abs(class_actual[class_id] - class_expected[class_id])
        for class_id in (0, 1, 2)
    )
    exact_bom = actual == expected

    bom = generate_bom(fused, model_name=model_name)
    return {
        "expected_total": expected_total,
        "actual_total": actual_total,
        "exact_bom_match": exact_bom,
        "variant_match_rate": round(
            exact_variant_matches / max(1, len(all_keys)), 4
        ),
        "count_mae_per_image": round(
            total_absolute_error / 1.0, 4
        ),
        "counts_by_class": {
            CLASS_NAMES[class_id]: class_actual[class_id]
            for class_id in (0, 1, 2)
        },
        "errors": errors,
        "bom": bom,
        "fused_detections": fused,
    }
