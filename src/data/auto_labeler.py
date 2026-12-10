"""Halbautomatisches Vor-Labeling & Baugruppen-Segmentierung (Phase 1 & Phase 2).

Unterstützt sowohl einzeln liegende Steine als auch komplexe Baugruppen
(Kante-an-Kante, gestapelte und teilweise verdeckte LEGO-Steine):
1. Beleuchtungs- und vignettierungsinvariante Vordergrundsegmentierung.
2. Farbkanal-spezifische Instanztrennung (`blau`, `gelb`, `orange`, `rot`,
   `gruen`, `grau`, `schwarz`, `weiss`), sodass sich berührende oder gestapelte
   Steine unterschiedlicher Farbe niemals zu einer Box verschmelzen.
3. Kollineare Verdeckungs-Überbrückung (z. B. wenn ein `2x2`-Stein mittig auf
   einem `6x1`-Stein steckt und diesen optisch in zwei Hälften teilt).
4. Geometrische Zerlegung gleichfarbiger, direkt aneinanderliegender Steine
   sowie 25-cm-kalibrierte Längenerkennung für teilverdeckte `4x2`-Steine
   (z. B. `3x2` sichtbare Noppen -> `LEGO 4x2`).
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


def classify_by_aspect_ratio(
    aspect_ratio: float,
    long_side_px: Optional[float] = None,
    short_side_px: Optional[float] = None,
) -> Tuple[int, float]:
    """Klassifiziert einen Stein anhand von Seitenverhältnis und kalibrierter 25-cm-Geometrie."""
    ar = max(1.0, float(aspect_ratio))

    # Kalibrierte 25-cm-Regel für teilverdeckte Steine:
    # Ein 2x2-Stein ist nahezu quadratisch (AR < 1.36).
    # Ist ein Stein >= 156 px lang, >= 96 px breit UND deutlich länglich (ar >= 1.36),
    # handelt es sich um einen (ggf. teilverdeckten) 4x2-Stein -> LEGO 4x2!
    if long_side_px is not None and short_side_px is not None:
        if long_side_px >= 270.0 and short_side_px <= 112.0 and ar >= 2.55:
            return 2, 0.94
        if short_side_px >= 96.0 and 156.0 <= long_side_px < 275.0 and ar >= 1.36:
            return 1, 0.91

    if ar < 1.38:
        dist = abs(ar - 1.0)
        conf = max(0.55, min(0.98, 1.0 - 0.5 * dist))
        return 0, round(conf, 3)
    if ar < 3.15:
        dist = abs(ar - 2.0) / 1.4
        conf = max(0.55, min(0.98, 1.0 - 0.35 * dist))
        return 1, round(conf, 3)

    dist = min(1.0, abs(ar - 6.0) / 4.0)
    conf = max(0.55, min(0.98, 1.0 - 0.25 * dist))
    return 2, round(conf, 3)


def segment_foreground_mask(
    bgr_image: np.ndarray,
    border_margin_px: int = 12,
    color_diff_threshold: float = 24.0,
) -> np.ndarray:
    """Trennt LEGO-Steine aller Farben (inkl. Grau & Orange) vom Tischhintergrund."""
    h, w = bgr_image.shape[:2]

    small = cv2.resize(bgr_image, (w // 16, h // 16), interpolation=cv2.INTER_AREA)
    bg_local_small = cv2.medianBlur(small, 15)
    bg_local_small = cv2.GaussianBlur(bg_local_small, (15, 15), 0)
    bg_local_bgr = cv2.resize(bg_local_small, (w, h), interpolation=cv2.INTER_LINEAR)

    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg_local_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    diff_l = np.abs(lab[:, :, 0] - bg_lab[:, :, 0]) * 0.95
    diff_a = np.abs(lab[:, :, 1] - bg_lab[:, :, 1]) * 1.45
    diff_b = np.abs(lab[:, :, 2] - bg_lab[:, :, 2]) * 1.45
    local_delta_e = np.sqrt(diff_l**2 + diff_a**2 + diff_b**2)

    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    mask_sat = (sat > 52).astype(np.uint8) * 255

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 95)

    mask_delta = (local_delta_e > color_diff_threshold).astype(np.uint8) * 255
    combined = cv2.bitwise_or(mask_delta, mask_sat)
    combined = cv2.bitwise_or(combined, edges)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open, iterations=1)

    return cleaned


def _boxes_distance_px(
    b1: Tuple[int, int, int, int],
    b2: Tuple[int, int, int, int],
) -> float:
    """Berechnet den minimalen Kantenabstand (in Pixeln) zwischen zwei Bounding Boxen."""
    x1_a, y1_a, x2_a, y2_a = b1
    x1_b, y1_b, x2_b, y2_b = b2
    dx = max(0, max(x1_a - x2_b, x1_b - x2_a))
    dy = max(0, max(y1_a - y2_b, y1_b - y2_a))
    return float(np.hypot(dx, dy))


def _merge_same_color_contours(
    contours: List[np.ndarray],
    max_gap_px: float = 14.0,
    allow_occlusion_bridge: bool = True,
) -> List[np.ndarray]:
    """Verschmilzt eng benachbarte oder durch Überdeckung geteilte Fragmente derselben Farbe."""
    if len(contours) <= 1:
        return contours

    bboxes = [cv2.boundingRect(c) for c in contours]
    xyxy = [(x, y, x + w, y + h) for (x, y, w, h) in bboxes]
    n = len(contours)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            dist = _boxes_distance_px(xyxy[i], xyxy[j])
            combined_pts = np.vstack([contours[i], contours[j]])
            (_, _), (rw, rh), _ = cv2.minAreaRect(combined_pts)
            long_s, short_s = float(max(rw, rh)), float(min(rw, rh))

            # Fall A: Direkte Nachbarfragmente desselben Steins (z.B. Noppen auf grauem Stein)
            should_merge = dist <= max_gap_px and (
                (long_s <= 380.0 and short_s <= 105.0)
                or (long_s <= 270.0 and short_s <= 145.0)
            )

            # Fall B: Ein 6x1-Stein wird mittig von einem andersfarbigen 2x2- oder 4x2-Stein überdeckt
            # -> Beide sichtbaren Enden liegen kollinear auf einem <= 98 px schmalen Streifen!
            if (
                not should_merge
                and allow_occlusion_bridge
                and dist <= 265.0
                and 240.0 <= long_s <= 395.0
                and short_s <= 98.0
            ):
                should_merge = True

            if should_merge:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: Dict[int, List[np.ndarray]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(contours[i])

    merged_contours: List[np.ndarray] = []
    for grp in groups.values():
        if len(grp) == 1:
            merged_contours.append(grp[0])
        else:
            all_pts = np.vstack(grp)
            merged_contours.append(cv2.convexHull(all_pts))

    return merged_contours


def _segment_color_channels(
    bgr_image: np.ndarray,
    fg_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Zerlegt die Vordergrundmaske in disjunkte Farbkanäle, um Nachbarsteine sauber zu trennen."""
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    b_ch = bgr_image[:, :, 0].astype(np.int16)
    g_ch = bgr_image[:, :, 1].astype(np.int16)
    r_ch = bgr_image[:, :, 2].astype(np.int16)
    spread = np.maximum(np.maximum(b_ch, g_ch), r_ch) - np.minimum(
        np.minimum(b_ch, g_ch), r_ch
    )

    fg = fg_mask > 0
    is_black = fg & (
        (v_ch < 26) | ((v_ch < 54) & ((spread < 18) | (s_ch < 105)))
    )
    is_achromatic = fg & (~is_black) & (s_ch < 44) & (spread < 20)
    is_white = is_achromatic & (v_ch > 182)
    is_grey = is_achromatic & (~is_white) & (v_ch >= 54)

    chroma = fg & (~is_black) & (~is_achromatic)
    is_blue = chroma & (h_ch >= 92) & (h_ch < 140)
    is_green = chroma & (h_ch >= 36) & (h_ch < 92)
    is_yellow = chroma & (h_ch >= 20) & (h_ch < 36)
    is_orange = chroma & (h_ch >= 8) & (h_ch < 20)
    is_red = chroma & ((h_ch < 8) | (h_ch >= 140))

    raw_channels = {
        "blau": is_blue,
        "gelb": is_yellow,
        "orange": is_orange,
        "rot": is_red,
        "gruen": is_green,
        "schwarz": is_black,
        "grau": is_grey,
        "weiss": is_white,
    }

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out: Dict[str, np.ndarray] = {}
    for cname, mask_bool in raw_channels.items():
        m_u8 = mask_bool.astype(np.uint8) * 255
        if cv2.countNonZero(m_u8) < 200:
            continue
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_open, iterations=1)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k_close, iterations=1)
        out[cname] = m_u8
    return out


def _candidate_from_contour(
    bgr_image: np.ndarray,
    cnt: np.ndarray,
    forced_class_id: Optional[int],
    color_hint: Optional[str] = None,
) -> Optional[BrickCandidate]:
    img_h, img_w = bgr_image.shape[:2]
    area = float(cv2.contourArea(cnt))
    x, y, bw, bh = cv2.boundingRect(cnt)
    rect = cv2.minAreaRect(cnt)
    (_, _), (rw, rh), angle = rect
    long_s, short_s = float(max(rw, rh)), float(min(rw, rh))
    if short_s < 6.0:
        return None

    aspect_ratio = float(long_s / max(1e-5, short_s))
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / max(1.0, hull_area))
    rect_area = float(rw * rh)
    extent = float(area / max(1.0, rect_area))

    if forced_class_id is not None:
        class_id = int(forced_class_id)
        confidence = 1.0
    else:
        class_id, confidence = classify_by_aspect_ratio(
            aspect_ratio, long_side_px=long_s, short_side_px=short_s
        )

    class_name = CLASS_ID_TO_NAME.get(class_id, f"class_{class_id}")

    pad = 4
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(img_w, x + bw + pad)
    y2 = min(img_h, y + bh + pad)

    cx_norm = ((x1 + x2) / 2.0) / float(img_w)
    cy_norm = ((y1 + y2) / 2.0) / float(img_h)
    w_norm = (x2 - x1) / float(img_w)
    h_norm = (y2 - y1) / float(img_h)

    color_name = color_hint or extract_dominant_color_name(
        bgr_image, (x1, y1, x2, y2)
    )

    return BrickCandidate(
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


def detect_and_prelabel_bricks(
    bgr_image: np.ndarray,
    forced_class_id: Optional[int] = None,
    min_area_px: int = 500,
    max_area_ratio: float = 0.25,
    color_diff_threshold: float = 24.0,
) -> List[BrickCandidate]:
    """Lokalisiert einzelne Steine sowie mehrfarbige/überlappende Baugruppen im Bild."""
    if bgr_image is None or bgr_image.size == 0:
        return []

    img_h, img_w = bgr_image.shape[:2]
    max_area_px = float(img_h * img_w) * max_area_ratio

    fg_mask = segment_foreground_mask(
        bgr_image, color_diff_threshold=min(24.0, color_diff_threshold)
    )
    color_channels = _segment_color_channels(bgr_image, fg_mask)

    from src.models.close_brick_splitter import (
        _decompose_merged_contour_into_parallel_bricks,
    )

    candidates: List[BrickCandidate] = []
    for cname, ch_mask in color_channels.items():
        raw_cnts, _ = cv2.findContours(
            ch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        valid_frags = [
            c
            for c in raw_cnts
            if 260.0 <= float(cv2.contourArea(c)) <= max_area_px
        ]
        if not valid_frags:
            continue

        merge_gap = 18.0 if cname in ("grau", "schwarz", "weiss") else 10.0
        merged_cnts = _merge_same_color_contours(
            valid_frags,
            max_gap_px=merge_gap,
            allow_occlusion_bridge=(forced_class_id in (None, 2)),
        )

        for cnt in merged_cnts:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px or area > max_area_px:
                continue

            # Ignoriere Bildrand-Artefakte (Stativfuß / Tischkante ganz außen)
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bx <= 8 or by <= 8 or (bx + bw) >= (img_w - 8) or (by + bh) >= (img_h - 8):
                continue

            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            long_s, short_s = float(max(rw, rh)), float(min(rw, rh))

            # Falls zwei gleichfarbige Steine direkt Kante an Kante liegen,
            # teile die Kontur geometrisch in die Einzelsteine auf:
            too_wide_for_single = (
                (long_s >= 275.0 and short_s >= 116.0) or short_s >= 158.0
            )
            if too_wide_for_single and forced_class_id is None:
                split_dets = _decompose_merged_contour_into_parallel_bricks(
                    bgr_image, cnt, base_conf=0.90
                )
                if split_dets:
                    for sd in split_dets:
                        sx1, sy1, sx2, sy2 = sd.bbox_xyxy
                        box_cnt = np.array(
                            [[[sx1, sy1]], [[sx2, sy1]], [[sx2, sy2]], [[sx1, sy2]]],
                            dtype=np.int32,
                        )
                        cand = _candidate_from_contour(
                            bgr_image,
                            box_cnt,
                            forced_class_id=sd.class_id,
                            color_hint=cname,
                        )
                        if cand is not None:
                            cand.confidence = sd.confidence
                            candidates.append(cand)
                    continue

            cand = _candidate_from_contour(
                bgr_image, cnt, forced_class_id=forced_class_id, color_hint=cname
            )
            if cand is not None:
                candidates.append(cand)

    # Deduplizierung stark überlappender Kandidaten sowie innerer Schatten-Artefakte
    # (z. B. dunkle Hohlnoppen auf der Unterseite umgedrehter Steine)
    deduped: List[BrickCandidate] = []
    for cand in sorted(
        candidates,
        key=lambda c: (c.bbox_xyxy[2] - c.bbox_xyxy[0]) * (c.bbox_xyxy[3] - c.bbox_xyxy[1]),
        reverse=True,
    ):
        cx1, cy1, cx2, cy2 = cand.bbox_xyxy
        c_box_area = max(1, (cx2 - cx1) * (cy2 - cy1))
        is_dup = False
        for kept in deduped:
            kx1, ky1, kx2, ky2 = kept.bbox_xyxy
            ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
            ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            k_box_area = max(1, (kx2 - kx1) * (ky2 - ky1))
            containment = inter / float(c_box_area)
            if containment > 0.75 and cand.color_name == kept.color_name:
                is_dup = True
                break
            # Kleines Schatten-/Unterseiten-Fragment innerhalb eines größeren Steins verwerfen
            if (
                containment > 0.72
                and c_box_area < k_box_area * 0.55
                and (cand.contour_area < 9500.0 or cand.color_name in ("grau", "schwarz", "weiss", "blau"))
            ):
                is_dup = True
                break
        if not is_dup:
            deduped.append(cand)

    deduped.sort(key=lambda c: (c.bbox_xyxy[1] // 80, c.bbox_xyxy[0]))
    return deduped


def draw_candidates_preview(
    bgr_image: np.ndarray,
    candidates: List[BrickCandidate],
) -> np.ndarray:
    """Zeichnet erkannte Bounding Boxen, Klassen, Seitenverhältnis und Farbe ins Bild."""
    vis = bgr_image.copy()
    img_h, img_w = vis.shape[:2]
    placed_banners: List[Tuple[int, int, int, int]] = []

    for idx, cand in enumerate(candidates, start=1):
        x1, y1, x2, y2 = cand.bbox_xyxy
        color = CLASS_ID_TO_COLOR_BGR.get(cand.class_id, (0, 255, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)

        label = (
            f"#{idx} {cand.class_name} ({cand.color_name}) | "
            f"AR:{cand.aspect_ratio:.1f} | {cand.confidence:.0%}"
        )
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        bx1 = x1
        by1 = max(0, y1 - th - 10)
        bx2 = min(img_w, bx1 + tw + 8)
        by2 = by1 + th + 10

        # Verhindere Überlappung von Text-Bannern bei gestapelten Steinen
        for _ in range(4):
            collision = False
            for px1, py1, px2, py2 in placed_banners:
                if not (bx2 < px1 or bx1 > px2 or by2 < py1 or by1 > py2):
                    collision = True
                    break
            if not collision:
                break
            if by1 - (th + 12) >= 0:
                by1 -= th + 12
                by2 -= th + 12
            else:
                by1 = min(img_h - th - 10, y2 + 4)
                by2 = by1 + th + 10
                break

        placed_banners.append((bx1, by1, bx2, by2))
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), color, -1)
        cv2.putText(
            vis,
            label,
            (bx1 + 4, by2 - 6),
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
    camera_view: str = "top_down",
) -> Tuple[Path, Path, Path]:
    """Speichert Bild (.jpg), YOLO-Box-Annotation (.txt), YOLO-Seg-Polygone (.seg.txt) & Metadaten (.json)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{capture_mode}_{scene_id}"
    image_path = output_dir / f"{stem}.jpg"
    label_path = output_dir / f"{stem}.txt"
    seg_label_path = output_dir / f"{stem}.seg.txt"
    meta_path = output_dir / f"{stem}.json"

    cv2.imwrite(str(image_path), bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    yolo_lines = [cand.to_yolo_line() for cand in candidates]
    label_path.write_text(
        "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
        encoding="utf-8",
    )

    # Erzeuge gleichzeitig die Polygon-Labels (.seg.txt) für YOLOv8-Segmentation
    img_h, img_w = bgr_image.shape[:2]
    fg_mask = segment_foreground_mask(bgr_image)
    color_channels = _segment_color_channels(bgr_image, fg_mask)
    seg_lines: List[str] = []
    for cand in candidates:
        bx1, by1, bx2, by2 = cand.bbox_xyxy
        ch_mask = color_channels.get(cand.color_name, fg_mask)
        roi = ch_mask[max(0, by1):min(img_h, by2), max(0, bx1):min(img_w, bx2)]
        poly_pts: Optional[np.ndarray] = None
        if roi.size > 0 and cv2.countNonZero(roi) >= 150:
            cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                all_c = np.vstack(cnts) + np.array([[[max(0, bx1), max(0, by1)]]], dtype=np.int32)
                hull = cv2.convexHull(all_c)
                peri = cv2.arcLength(hull, True)
                approx = cv2.approxPolyDP(hull, 0.004 * peri, True)
                if len(approx) >= 3:
                    poly_pts = approx.reshape(-1, 2)
        if poly_pts is None:
            poly_pts = np.array(
                [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.float32
            )
        coords_str = " ".join(
            f"{max(0.0, min(1.0, float(px) / img_w)):.6f} {max(0.0, min(1.0, float(py) / img_h)):.6f}"
            for px, py in poly_pts
        )
        seg_lines.append(f"{cand.class_id} {coords_str}")

    seg_label_path.write_text(
        "\n".join(seg_lines) + ("\n" if seg_lines else ""),
        encoding="utf-8",
    )

    metadata = {
        "stem": stem,
        "scene_id": scene_id,
        "capture_mode": capture_mode,
        "camera_view": camera_view,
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
