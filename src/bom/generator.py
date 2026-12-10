"""Automatischer Stücklisten-Generator (Bill of Materials / BOM) für Scan-to-BOM.

Aggregiert die vom Objektdetektor erkannten LEGO-Einzelsteine (`DetectionResult`)
in eine normgerechte Baukasten-Stückliste:
1. Haupt-Stückliste (`positions_by_geometry`): Gruppiert nach den 3 geometrischen
   Bauteilklassen (`LEGO 2x2`, `LEGO 4x2`, `LEGO 6x1`) mit Artikelnummer,
   Noppenanzahl, Nennmaß (mm), Stückzahl, mittlerer Konfidenz und Farbverteilung.
2. Detaillierte Varianten-Stückliste (`positions_by_geometry_and_color`):
   Aufgeschlüsselt nach Geometrie + dokumentiertem Farb-Attribut.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List
import cv2
import numpy as np

from src.data.auto_labeler import CLASS_ID_TO_COLOR_BGR
from src.models.baseline import DetectionResult

# Technische Stammdaten der 3 LEGO-Grundbausteine (Rastermaß 8,0 mm pro Noppe)
PART_CATALOG: Dict[int, Dict[str, Any]] = {
    0: {
        "part_number": "STB-LEGO-2X2",
        "class_name": "LEGO 2x2",
        "studs": 4,
        "dimensions_mm": "16.0 x 16.0 x 9.6 mm",
        "aspect_ratio_nominal": "1:1",
        "unit_weight_g": 1.15,
    },
    1: {
        "part_number": "STB-LEGO-4X2",
        "class_name": "LEGO 4x2",
        "studs": 8,
        "dimensions_mm": "32.0 x 16.0 x 9.6 mm",
        "aspect_ratio_nominal": "2:1",
        "unit_weight_g": 2.32,
    },
    2: {
        "part_number": "STB-LEGO-6X1",
        "class_name": "LEGO 6x1",
        "studs": 6,
        "dimensions_mm": "48.0 x 8.0 x 9.6 mm",
        "aspect_ratio_nominal": "6:1",
        "unit_weight_g": 1.45,
    },
}


def generate_bom(
    detections: List[DetectionResult],
    model_name: str = "YOLOv8n",
    inference_time_ms: float = 0.0,
) -> Dict[str, Any]:
    """Erzeugt aus einer Liste von Detektionen eine strukturierte Stückliste (BOM)."""
    now = datetime.now(timezone.utc)
    bom_id = f"BOM-{now.strftime('%Y%m%d-%H%M%S')}"

    by_class: Dict[int, List[DetectionResult]] = {0: [], 1: [], 2: []}
    for det in detections:
        by_class.setdefault(det.class_id, []).append(det)

    positions_by_geometry: List[Dict[str, Any]] = []
    pos_idx = 1
    total_weight_g = 0.0
    total_studs = 0

    for cid in sorted(PART_CATALOG.keys()):
        items = by_class.get(cid, [])
        cat = PART_CATALOG[cid]
        qty = len(items)
        if qty == 0:
            continue

        color_counts: Dict[str, int] = {}
        for item in items:
            c = item.color_name or "unbekannt"
            color_counts[c] = color_counts.get(c, 0) + 1

        color_summary = ", ".join(
            f"{cnt}x {col}" for col, cnt in sorted(color_counts.items())
        )
        mean_conf = float(np.mean([it.confidence for it in items]))
        sub_weight = round(qty * float(cat["unit_weight_g"]), 2)
        total_weight_g += sub_weight
        total_studs += qty * int(cat["studs"])

        positions_by_geometry.append(
            {
                "pos": pos_idx,
                "part_number": cat["part_number"],
                "class_id": cid,
                "class_name": cat["class_name"],
                "studs": cat["studs"],
                "dimensions_mm": cat["dimensions_mm"],
                "quantity": qty,
                "unit": "Stk.",
                "color_breakdown": color_counts,
                "color_summary": color_summary,
                "mean_confidence": round(mean_conf, 4),
                "total_weight_g": sub_weight,
            }
        )
        pos_idx += 1

    # Detaillierte Unterpositionen (Geometrie + Farbe)
    variant_groups: Dict[tuple, List[DetectionResult]] = {}
    for det in detections:
        key = (det.class_id, det.color_name or "unbekannt")
        variant_groups.setdefault(key, []).append(det)

    positions_by_variant: List[Dict[str, Any]] = []
    for v_idx, ((cid, col_name), items) in enumerate(sorted(variant_groups.items()), start=1):
        cat = PART_CATALOG.get(
            cid,
            {
                "part_number": f"STB-LEGO-{cid}",
                "class_name": f"class_{cid}",
                "studs": 0,
                "dimensions_mm": "-",
                "unit_weight_g": 0.0,
            },
        )
        qty = len(items)
        positions_by_variant.append(
            {
                "pos": v_idx,
                "part_number": f"{cat['part_number']}-{col_name.upper()[:3]}",
                "class_id": cid,
                "class_name": cat["class_name"],
                "color": col_name,
                "studs": cat["studs"],
                "dimensions_mm": cat["dimensions_mm"],
                "quantity": qty,
                "unit": "Stk.",
                "mean_confidence": round(float(np.mean([it.confidence for it in items])), 4),
            }
        )

    counts_dict = {
        PART_CATALOG[cid]["class_name"]: len(by_class.get(cid, []))
        for cid in sorted(PART_CATALOG.keys())
    }

    return {
        "bom_id": bom_id,
        "timestamp_utc": now.isoformat(),
        "model_name": model_name,
        "inference_time_ms": round(float(inference_time_ms), 2),
        "total_parts": len(detections),
        "total_studs": total_studs,
        "total_weight_g": round(total_weight_g, 2),
        "counts_by_class": counts_dict,
        "positions_by_geometry": positions_by_geometry,
        "positions_by_variant": positions_by_variant,
        "detections": [d.to_dict() for d in detections],
    }


def draw_detections_overlay(
    bgr_image: np.ndarray,
    detections: List[DetectionResult],
) -> np.ndarray:
    """Zeichnet erkannte LEGO-Bausteine inklusive Klasse, Farbe und Konfidenz in das Bild."""
    vis = bgr_image.copy()
    for idx, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = det.bbox_xyxy
        color = CLASS_ID_TO_COLOR_BGR.get(det.class_id, (0, 220, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)

        label = f"#{idx} {det.class_name} [{det.color_name}] ({det.confidence:.0%})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ty1 = max(0, y1 - th - 10)
        cv2.rectangle(vis, (x1, ty1), (x1 + tw + 10, y1), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 5, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return vis

