"""Halbautomatisches Vor-Labeling & Geometrie-Merkmalsextraktion für Phase 1.

Da die drei LEGO-Bausteintypen (`LEGO 2x2`, `LEGO 4x2`, `LEGO 6x1`) in Phase 1
einzeln und getrennt voneinander auf einer definierten Arbeitsfläche liegen,
kann dieses Modul:
1. Die einzelnen Steine automatisch vom Hintergrund trennen (Kontur-Detektion).
2. Rotationsinvariante Geometrie-Merkmale berechnen (`aspect_ratio`, `area`,
   `solidity`, `extent`).
3. Im sortenreinen Aufnahmemodus (`forced_class_id = 0, 1 oder 2`) zu 100 %
   exakte YOLO-Labels erzeugen bzw. im gemischten Modus anhand des
   Seitenverhältnisses (`1:1` vs. `2:1` vs. `6:1`) die Klasse vorschlagen.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.data.color_extractor import extract_dominant_color_name

CLASS_ID_TO_NAME: Dict[int, str] = {
    0: "LEGO 2x2",
    1: "LEGO 4x2",
    2: "LEGO 6x1",
}

CLASS_ID_TO_COLOR_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (255, 140, 0),   # Blau/Orange für 2x2
    1: (40, 200, 40),   # Grün für 4x2
    2: (40, 60, 245),   # Rot für 6x1
}


@dataclass
class BrickCandidate:
    """Repräsentiert einen im Bild lokalisierten LEGO-Stein inkl. Geometrie und Farbe."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    yolo_xywhn: Tuple[float, float, float, float]
    aspect_ratio: float
    contour_area: float
    solidity: float
    extent: float
    rotation_deg: float
    color_name: str

    def to_yolo_line(self) -> str:
        """Erzeugt eine standardisierte YOLO-Label-Zeile (`class cx cy w h`)."""
        cx, cy, bw, bh = self.yolo_xywhn
        return f"{self.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"

    def to_dict(self) -> Dict[str, Any]:
        """Konvertiert den Kandidaten in ein JSON-serialisierbares Dictionary."""
        return asdict(self)


def classify_by_aspect_ratio(aspect_ratio: float) -> Tuple[int, float]:
    """Klassifiziert einen Stein anhand seines Länge-zu-Breite-Verhältnisses.

    Erwartete theoretische Seitenverhältnisse der 3 Bausteintypen:
    - `0` (`LEGO 2x2`): 1.0 (quadratisch, Toleranzbereich ~ 1.0 .. 1.48)
    - `1` (`LEGO 4x2`): 2.0 (rechteckig, Toleranzbereich ~ 1.48 .. 3.40)
    - `2` (`LEGO 6x1`): 6.0 (lang/schmal, Bereich > 3.40)

    Args:
        aspect_ratio: Verhältnis `max(w, h) / min(w, h)` des minimalen Hüllrechtecks.

    Returns:
        Tupel aus `(class_id, heuristic_confidence)`.
    """
    ar = max(1.0, float(aspect_ratio))
    if ar < 1.48:
        dist = abs(ar - 1.0)
        conf = max(0.55, min(0.98, 1.0 - 0.5 * dist))
        return 0, round(conf, 3)
    if ar < 3.40:
        dist = abs(ar - 2.0) / 1.4
        conf = max(0.55, min(0.98, 1.0 - 0.35 * dist))
        return 1, round(conf, 3)

    dist = min(1.0, abs(ar - 6.0) / 4.0)
    conf = max(0.55, min(0.98, 1.0 - 0.25 * dist))
    return 2, round(conf, 3)


def segment_foreground_mask(
    bgr_image: np.ndarray,
    border_margin_px: int = 12,
    color_diff_threshold: float = 28.0,
) -> np.ndarray:
    """Trennt LEGO-Steine unabhängig von ihrer Farbe vom Tischhintergrund.

    Methode:
    1. Schätzt die Hintergrundfarbe im CIELAB-Farbraum aus den äußeren Bildrändern.
    2. Berechnet den euklidischen Farbabstand (`Delta E`) jedes Pixels zum Hintergrund
       und kombiniert ihn mit einem Kanten-/Kontrastfilter (für Steine, die eine
       ähnliche Helligkeit wie der Tisch haben).
    3. Bereinigt die Binärmaske mit morphologischem Schließen und Öffnen.
    """
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    m = max(4, min(border_margin_px, h // 10, w // 10))

    border_pixels = np.concatenate(
        [
            lab[:m, :, :].reshape(-1, 3),
            lab[h - m :, :, :].reshape(-1, 3),
            lab[:, :m, :].reshape(-1, 3),
            lab[:, w - m :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0)

    # Gewichteter CIELAB-Abstand (Farbkanäle a/b stärker gewichten als reine Helligkeit L,
    # um unempfindlicher gegenüber leichten Schattenwürfen zu sein)
    diff_l = (lab[:, :, 0] - bg_median[0]) * 0.65
    diff_a = (lab[:, :, 1] - bg_median[1]) * 1.35
    diff_b = (lab[:, :, 2] - bg_median[2]) * 1.35
    delta_e = np.sqrt(diff_l**2 + diff_a**2 + diff_b**2)

    mask_color = (delta_e > color_diff_threshold).astype(np.uint8) * 255

    # Zusätzlich Canny-Kanten für Steine, die farblich nahe am Hintergrund liegen
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 45, 130)

    combined = cv2.bitwise_or(mask_color, edges)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open, iterations=1)

    return cleaned


def detect_and_prelabel_bricks(
    bgr_image: np.ndarray,
    forced_class_id: Optional[int] = None,
    min_area_px: int = 600,
    max_area_ratio: float = 0.35,
    color_diff_threshold: float = 28.0,
) -> List[BrickCandidate]:
    """Lokalisiert einzelne LEGO-Steine im Bild und erzeugt Vor-Annotationen.

    Args:
        bgr_image: Eingabebild im BGR-Format (H, W, 3).
        forced_class_id: Falls gesetzt (`0`, `1` oder `2`), erhalten alle gefundenen
            Steine verbindlich diese Klasse (ideal für sortenreine Aufnahmerunden 1-3!).
            Falls `None`, wird die Klasse automatisch über das Seitenverhältnis bestimmt.
        min_area_px: Minimale Konturfläche in Pixeln (filtert Bildrauschen).
        max_area_ratio: Maximale Fläche relativ zum Gesamtbild.
        color_diff_threshold: Schwellwert für die Hintergrundsegmentierung.

    Returns:
        Liste von `BrickCandidate`-Objekten, sortiert von links oben nach rechts unten.
    """
    if bgr_image is None or bgr_image.size == 0:
        return []

    img_h, img_w = bgr_image.shape[:2]
    max_area_px = float(img_h * img_w) * max_area_ratio

    fg_mask = segment_foreground_mask(
        bgr_image, color_diff_threshold=color_diff_threshold
    )
    contours, _ = cv2.findContours(
        fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates: List[BrickCandidate] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px or area > max_area_px:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        # Konturen verwerfen, die direkt am äußersten Bildrand kleben (z. B. Kabel/Gestell)
        if x <= 2 or y <= 2 or (x + bw) >= (img_w - 2) or (y + bh) >= (img_h - 2):
            continue

        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), angle = rect
        if min(rw, rh) < 6.0:
            continue

        aspect_ratio = float(max(rw, rh) / max(1e-5, min(rw, rh)))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / max(1.0, hull_area))
        rect_area = float(rw * rh)
        extent = float(area / max(1.0, rect_area))

        if forced_class_id is not None:
            class_id = int(forced_class_id)
            confidence = 1.0
        else:
            class_id, confidence = classify_by_aspect_ratio(aspect_ratio)

        class_name = CLASS_ID_TO_NAME.get(class_id, f"class_{class_id}")

        # Kleiner Sicherheitsrand (Padding) um die Kontur für saubere YOLO-Boxen
        pad = 4
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_w, x + bw + pad)
        y2 = min(img_h, y + bh + pad)

        cx_norm = ((x1 + x2) / 2.0) / float(img_w)
        cy_norm = ((y1 + y2) / 2.0) / float(img_h)
        w_norm = (x2 - x1) / float(img_w)
        h_norm = (y2 - y1) / float(img_h)

        color_name = extract_dominant_color_name(bgr_image, (x1, y1, x2, y2))

        candidates.append(
            BrickCandidate(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=(int(x1), int(y1), int(x2), int(y2)),
                yolo_xywhn=(
                    round(cx_norm, 6),
                    round(cy_norm, 6),
                    round(w_norm, 6),
                    round(h_norm, 6),
                ),
                aspect_ratio=round(aspect_ratio, 3),
                contour_area=round(area, 1),
                solidity=round(solidity, 3),
                extent=round(extent, 3),
                rotation_deg=round(float(angle), 1),
                color_name=color_name,
            )
        )

    # Sortiere deterministisch von oben nach unten, links nach rechts
    candidates.sort(key=lambda c: (c.bbox_xyxy[1] // 80, c.bbox_xyxy[0]))
    return candidates


def draw_candidates_preview(
    bgr_image: np.ndarray,
    candidates: List[BrickCandidate],
) -> np.ndarray:
    """Zeichnet erkannte Bounding Boxen, Klassen, Seitenverhältnis und Farbe ins Bild."""
    vis = bgr_image.copy()
    for idx, cand in enumerate(candidates, start=1):
        x1, y1, x2, y2 = cand.bbox_xyxy
        color = CLASS_ID_TO_COLOR_BGR.get(cand.class_id, (0, 255, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)

        label = (
            f"#{idx} {cand.class_name} ({cand.color_name}) | "
            f"AR:{cand.aspect_ratio:.1f} | {cand.confidence:.0%}"
        )
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ty1 = max(0, y1 - th - 10)
        cv2.rectangle(vis, (x1, ty1), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 4, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return vis


def save_labeled_sample(
    bgr_image: np.ndarray,
    candidates: List[BrickCandidate],
    output_dir: Path,
    scene_id: str,
    capture_mode: str,
    lighting_condition: str = "standard_ringlight",
    image_stats: Optional[Dict[str, float]] = None,
) -> Tuple[Path, Path, Path]:
    """Speichert Bild (.jpg), YOLO-Annotation (.txt) und Metadaten (.json).

    Args:
        bgr_image: Aufgenommenes BGR-Kameraframe.
        candidates: Liste der bestätigten `BrickCandidate`-Annotationen.
        output_dir: Zielverzeichnis (z. B. `data/raw` oder `data/drift_scenarios`).
        scene_id: Eindeutige Szenen-ID zur Verhinderung von Data Leakage beim Split.
        capture_mode: Aufnahmemodus (z. B. `single_2x2`, `mixed`, `background`, `drift`).
        lighting_condition: Dokumentation der Beleuchtung.
        image_stats: Optionale Helligkeits-/Kontrast-/Schärfewert-Statistiken.

    Returns:
        Tupel `(image_path, label_path, meta_path)`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{capture_mode}_{scene_id}"
    image_path = output_dir / f"{stem}.jpg"
    label_path = output_dir / f"{stem}.txt"
    meta_path = output_dir / f"{stem}.json"

    cv2.imwrite(str(image_path), bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    yolo_lines = [cand.to_yolo_line() for cand in candidates]
    label_path.write_text(
        "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
        encoding="utf-8",
    )

    metadata = {
        "stem": stem,
        "scene_id": scene_id,
        "capture_mode": capture_mode,
        "lighting_condition": lighting_condition,
        "num_bricks": len(candidates),
        "class_counts": {
            "LEGO 2x2": sum(1 for c in candidates if c.class_id == 0),
            "LEGO 4x2": sum(1 for c in candidates if c.class_id == 1),
            "LEGO 6x1": sum(1 for c in candidates if c.class_id == 2),
        },
        "colors": [c.color_name for c in candidates],
        "image_stats": image_stats or {},
        "bricks": [c.to_dict() for c in candidates],
    }
    meta_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return image_path, label_path, meta_path
