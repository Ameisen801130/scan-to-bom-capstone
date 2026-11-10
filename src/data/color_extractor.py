"""Automatische Farberkennung für erkannte LEGO-Bausteine (Zusatzattribut).

In Phase 1 erfolgt die Klassifikation der Bausteintypen (`LEGO 2x2`, `LEGO 4x2`,
`LEGO 6x1`) rein über die Geometrie. Dieses Modul bestimmt ergänzend die Farbe
jedes lokalisierten Steins im HSV-Farbraum als dokumentiertes Merkmal für
Daten-Engineering, Fairness-Analyse und Stückliste (BOM).
"""

from typing import Tuple

import cv2
import numpy as np


def extract_dominant_color_name(
    bgr_image: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    inner_crop_ratio: float = 0.55,
) -> str:
    """Bestimmt den dominanten Farbnamen innerhalb einer Bounding Box.

    Um Hintergrundpixel am Rand der Bounding Box auszublenden, wird nur der
    zentrale Bereich (`inner_crop_ratio`) des Steins im HSV-Farbraum ausgewertet.

    Args:
        bgr_image: Gesamtbild im OpenCV-BGR-Format (H, W, 3).
        bbox_xyxy: Bounding Box `(x1, y1, x2, y2)` in Pixelkoordinaten.
        inner_crop_ratio: Anteil der inneren Box-Fläche (Standard 0.55).

    Returns:
        Deutscher Farbname aus `{"rot", "orange", "gelb", "gruen", "blau",
        "weiss", "grau", "schwarz", "unbekannt"}`.
    """
    if bgr_image is None or bgr_image.size == 0:
        return "unbekannt"

    img_h, img_w = bgr_image.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img_w, int(x2)), min(img_h, int(y2))

    box_w = x2 - x1
    box_h = y2 - y1
    if box_w < 4 or box_h < 4:
        return "unbekannt"

    margin_x = int(box_w * (1.0 - inner_crop_ratio) / 2.0)
    margin_y = int(box_h * (1.0 - inner_crop_ratio) / 2.0)
    cx1 = max(x1, x1 + margin_x)
    cy1 = max(y1, y1 + margin_y)
    cx2 = min(x2, x2 - margin_x)
    cy2 = min(y2, y2 - margin_y)

    roi = bgr_image[cy1:cy2, cx1:cx2]
    if roi.size == 0:
        roi = bgr_image[y1:y2, x1:x2]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_vals = hsv[:, :, 0].astype(np.float32)
    s_vals = hsv[:, :, 1].astype(np.float32)
    v_vals = hsv[:, :, 2].astype(np.float32)

    median_s = float(np.median(s_vals))
    median_v = float(np.median(v_vals))

    # Achromatische Farben (Schwarz, Grau, Weiß) anhand von Value und Saturation
    if median_v < 50.0:
        return "schwarz"
    if median_s < 42.0:
        if median_v > 185.0:
            return "weiss"
        return "grau"

    # Chromatische Pixel filtern (verhindert Einfluss von Glanzlichtern der Ringlampe)
    chroma_mask = (s_vals >= 40.0) & (v_vals >= 45.0)
    if np.any(chroma_mask):
        h_chroma = h_vals[chroma_mask]
    else:
        h_chroma = h_vals.reshape(-1)

    # Zirkulärer Mittelwert für Hue (OpenCV Hue: 0..179 entspricht 0..358 Grad)
    angles_rad = h_chroma * (2.0 * np.pi / 180.0)
    mean_angle = float(np.arctan2(np.mean(np.sin(angles_rad)), np.mean(np.cos(angles_rad))))
    if mean_angle < 0:
        mean_angle += 2.0 * np.pi
    mean_hue = mean_angle * (180.0 / (2.0 * np.pi))

    # OpenCV Hue-Bereiche (0..179)
    if mean_hue < 10.0 or mean_hue >= 165.0:
        return "rot"
    if 10.0 <= mean_hue < 22.0:
        return "orange"
    if 22.0 <= mean_hue < 36.0:
        return "gelb"
    if 36.0 <= mean_hue < 88.0:
        return "gruen"
    if 88.0 <= mean_hue < 138.0:
        return "blau"

    return "rot"
