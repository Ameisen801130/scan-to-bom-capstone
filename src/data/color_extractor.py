"""Automatische Farberkennung für erkannte LEGO-Bausteine (Zusatzattribut).

Kalibriert auf die echten BGR-/HSV-Kamerawerte der Logitech C920 unter Ringlicht:
- `exclude_boxes`: Spart kleinere UND kürzere überlappende Nachbarsteine aus
  (z. B. wenn ein 4x2- oder 2x2-Stein mittig über einem 6x1-Stein steckt),
  sodass die Farbe des unteren Steins an seinen freien Enden gemessen wird.
- Sichere Trennung zwischen `blau` (`B - R >= 25`), `schwarz` (`V < 90`, geringer
  Blau-Überhang) und `grau` (`V >= 90`, geringer Blau-Überhang).
- Sichere Trennung zwischen `rot` (`H < 9.0` oder `H >= 160.0`), `orange`
  (`9.0 <= H < 18.0`) und `gelb` (`18.0 <= H < 35.0`, auch für umgedrehte Steine).
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np


def extract_dominant_color_name(
    bgr_image: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    inner_crop_ratio: float = 0.55,
    exclude_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
) -> str:
    """Bestimmt den dominanten Farbnamen innerhalb einer Bounding Box."""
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

    roi = bgr_image[y1:y2, x1:x2]
    valid_mask = np.zeros((box_h, box_w), dtype=bool)
    valid_mask[max(0, cy1 - y1) : min(box_h, cy2 - y1), max(0, cx1 - x1) : min(box_w, cx2 - x1)] = True
    if not np.any(valid_mask):
        valid_mask[:] = True

    # Falls andere Steine diesen Stein überlappen (z. B. ein 4x2 oder 2x2 mittig auf einem 6x1),
    # nutzen wir die gesamte Box, sparen aber alle kürzeren/kleineren überlappenden Boxen aus:
    if exclude_boxes:
        my_area = float(box_w * box_h)
        my_long = float(max(box_w, box_h))
        full_mask = np.ones((box_h, box_w), dtype=bool)
        any_excluded = False
        for ox1, oy1, ox2, oy2 in exclude_boxes:
            if (ox1, oy1, ox2, oy2) == (x1, y1, x2, y2):
                continue
            ow, oh = max(0, ox2 - ox1), max(0, oy2 - oy1)
            o_area = float(ow * oh)
            o_long = float(max(ow, oh))
            # Spart JEDE überlappende Nachbarbox aus, sofern mindestens ein sichtbarer Rand unseres Steins übrig bleibt
            ix1, iy1 = max(0, ox1 - x1), max(0, oy1 - y1)
            ix2, iy2 = min(box_w, ox2 - x1), min(box_h, oy2 - y1)
            if ix2 > ix1 and iy2 > iy1:
                trial_mask = full_mask.copy()
                trial_mask[iy1:iy2, ix1:ix2] = False
                if np.count_nonzero(trial_mask) >= 35:
                    full_mask = trial_mask
                    any_excluded = True
        if any_excluded and np.count_nonzero(full_mask) >= 40:
            # Nutze innerhalb der nicht-verdeckten Regionen bevorzugt einen leicht eingerückten Rand
            pad_x = min(6, box_w // 8)
            pad_y = min(6, box_h // 8)
            core = np.zeros((box_h, box_w), dtype=bool)
            core[pad_y : box_h - pad_y, pad_x : box_w - pad_x] = True
            if np.count_nonzero(full_mask & core) >= 35:
                valid_mask = full_mask & core
            else:
                valid_mask = full_mask

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_vals = hsv[:, :, 0].astype(np.float32)[valid_mask]
    s_vals = hsv[:, :, 1].astype(np.float32)[valid_mask]
    v_vals = hsv[:, :, 2].astype(np.float32)[valid_mask]

    b_vals = roi[:, :, 0].astype(np.float32)[valid_mask]
    g_vals = roi[:, :, 1].astype(np.float32)[valid_mask]
    r_vals = roi[:, :, 2].astype(np.float32)[valid_mask]

    # Entferne helle, farblose Tischhintergrund-Pixel (wichtig bei schräg liegenden Steinen!)
    fg_pix = (s_vals >= 36.0) | (v_vals <= 145.0)
    if np.count_nonzero(fg_pix) >= 35:
        h_vals = h_vals[fg_pix]
        s_vals = s_vals[fg_pix]
        v_vals = v_vals[fg_pix]
        b_vals = b_vals[fg_pix]
        g_vals = g_vals[fg_pix]
        r_vals = r_vals[fg_pix]

    median_s = float(np.median(s_vals))
    median_v = float(np.median(v_vals))
    p75_v = float(np.percentile(v_vals, 75))

    med_b = float(np.median(b_vals))
    med_g = float(np.median(g_vals))
    med_r = float(np.median(r_vals))
    max_channel = max(med_b, med_g, med_r)
    min_channel = min(med_b, med_g, med_r)
    channel_spread = max_channel - min_channel

    if median_v < 24.0 or (median_v < 55.0 and (channel_spread < 18.0 or median_s < 110.0)):
        return "schwarz"

    # Dunkle schwarze Steine mit Glanzlicht haben V < 88 und fast gleiche R/G/B-Kanäle (spread < 24)
    if median_v < 88.0 and channel_spread < 24.0 and median_s < 115.0:
        return "schwarz"

    if median_s < 42.0 and channel_spread < 18.0:
        if median_v > 180.0:
            return "weiss"
        if median_v < 70.0:
            return "schwarz"
        return "grau"

    chroma_mask = (s_vals >= 35.0) & (v_vals >= 22.0)
    if np.any(chroma_mask):
        h_chroma = h_vals[chroma_mask]
    else:
        h_chroma = h_vals.reshape(-1)

    angles_rad = h_chroma * (2.0 * np.pi / 180.0)
    mean_angle = float(np.arctan2(np.mean(np.sin(angles_rad)), np.mean(np.cos(angles_rad))))
    if mean_angle < 0:
        mean_angle += 2.0 * np.pi
    mean_hue = mean_angle * (180.0 / (2.0 * np.pi))

    if mean_hue < 9.0 or mean_hue >= 160.0:
        return "rot"
    if 9.0 <= mean_hue < 18.0:
        return "orange"
    if 18.0 <= mean_hue < 35.0:
        return "gelb"
    if 35.0 <= mean_hue < 92.0:
        return "gruen"
    if 92.0 <= mean_hue < 140.0:
        # Echtes Blau hat deutlichen Blau-Überhang (B - R >= 24);
        # graue oder schwarze Steine unter kühlem Licht haben Hue~105, aber B - R < 24!
        if (med_b - med_r) >= 24.0 and median_s >= 55.0:
            return "blau"
        if median_v < 88.0:
            return "schwarz"
        return "grau"

    if p75_v >= 25.0 and med_g > med_r + 8.0 and med_g > med_b + 5.0:
        return "gruen"

    return "rot"
