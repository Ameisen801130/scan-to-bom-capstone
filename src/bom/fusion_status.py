"""Entscheidungs- und Ampel-Logik für die 2-Kamera-Pilot-Fusion (Top + Side).

Führt die Detektionen der Draufsicht (Top) und der Seitenansicht (Side) pro
LEGO-Klasse über das Maximum zusammen und bewertet die Zuverlässigkeit mit
einer Ampel (`"gruen"` oder `"gelb"`) samt verständlichen Gründen.
"""

from typing import Any, Dict, List, Sequence

from src.bom.generator import PART_CATALOG
from src.models.baseline import DetectionResult

CLASS_IDS = (0, 1, 2)
CLASS_NAMES: Dict[int, str] = {
    cid: str(PART_CATALOG[cid]["class_name"]) for cid in CLASS_IDS
}


def fuse_bom_with_status(
    top_dets: Sequence[DetectionResult],
    side_dets: Sequence[DetectionResult],
    review_conf: float = 0.70,
) -> Dict[str, Any]:
    """Fusioniert Top- und Side-Detektionen zu einer Stückliste inkl. Ampel-Status.

    Ampel-Regeln (GELB, sobald mindestens eine Bedingung zutrifft):
      1. Gegenläufiges Muster: Es gibt eine Klasse mit `top > side` UND eine
         andere Klasse mit `side > top` (Hinweis auf Verwechslung).
      2. Mindestens ein Stein, der in die fusionierte Stückliste eingeht,
         hat eine Konfidenz unter `review_conf` (Standard 0,70).
    Sonst GRÜN – auch wenn eine Kamera insgesamt weniger Steine sieht (normale
    Verdeckung). Bei zusätzlichen Steinen in der Seitenkamera lautet der
    Begründungstext: "Seitenkamera sieht X verdeckte Steine zusätzlich".
    """
    top_by_class: Dict[int, List[DetectionResult]] = {cid: [] for cid in CLASS_IDS}
    side_by_class: Dict[int, List[DetectionResult]] = {cid: [] for cid in CLASS_IDS}

    for det in top_dets:
        if det.class_id in top_by_class:
            top_by_class[det.class_id].append(det)

    for det in side_dets:
        if det.class_id in side_by_class:
            side_by_class[det.class_id].append(det)

    counts_top: Dict[int, int] = {cid: len(top_by_class[cid]) for cid in CLASS_IDS}
    counts_side: Dict[int, int] = {cid: len(side_by_class[cid]) for cid in CLASS_IDS}
    counts: Dict[int, int] = {}
    fused_detections: List[DetectionResult] = []
    winning_views: Dict[int, str] = {}
    gruende: List[str] = []

    top_gt_side: List[str] = []
    side_gt_top: List[str] = []

    for cid in CLASS_IDS:
        top_cnt = counts_top[cid]
        side_cnt = counts_side[cid]
        class_name = CLASS_NAMES[cid]

        if top_cnt > side_cnt:
            top_gt_side.append(f"{class_name} (Top {top_cnt}, Side {side_cnt})")
        elif side_cnt > top_cnt:
            side_gt_top.append(f"{class_name} (Top {top_cnt}, Side {side_cnt})")

        if side_cnt > top_cnt:
            counts[cid] = side_cnt
            winning_views[cid] = "Side"
            chosen_dets = side_by_class[cid]
        else:
            counts[cid] = top_cnt
            winning_views[cid] = "Top"
            chosen_dets = top_by_class[cid]

        fused_detections.extend(chosen_dets)

    # Regel 1: Gegenläufiges Muster (Top > Side in einer Klasse UND Side > Top in einer anderen)
    if top_gt_side and side_gt_top:
        gruende.append(
            "Gegenläufiges Muster (mögliche Verwechslung): Top > Side bei "
            + ", ".join(top_gt_side)
            + " und Side > Top bei "
            + ", ".join(side_gt_top)
        )

    # Regel 2: Mindestens ein Stein in der fusionierten Stückliste hat Konfidenz < review_conf
    for cid in CLASS_IDS:
        view_name = winning_views[cid]
        chosen_dets = side_by_class[cid] if view_name == "Side" else top_by_class[cid]
        class_name = CLASS_NAMES[cid]
        for det in chosen_dets:
            if float(det.confidence) < float(review_conf):
                pct = int(round(float(det.confidence) * 100))
                gruende.append(
                    f"Unsicherer Stein: {class_name} mit {pct} % ({view_name})"
                )

    total_top = sum(counts_top.values())
    total_side = sum(counts_side.values())
    diff_side_minus_top = total_side - total_top

    if gruende:
        ampel = "gelb"
    else:
        ampel = "gruen"
        if diff_side_minus_top > 0:
            gruende = [
                f"Seitenkamera sieht {diff_side_minus_top} verdeckte Steine zusätzlich"
            ]
        elif diff_side_minus_top < 0:
            gruende = [
                f"Draufsicht sieht {-diff_side_minus_top} verdeckte Steine zusätzlich"
            ]
        else:
            gruende = ["Beide Kameras stimmen überein"]

    return {
        "counts": counts,
        "counts_top": counts_top,
        "counts_side": counts_side,
        "diff_side_minus_top": diff_side_minus_top,
        "ampel": ampel,
        "gruende": gruende,
        "detections": fused_detections,
        "winning_views": winning_views,
    }
