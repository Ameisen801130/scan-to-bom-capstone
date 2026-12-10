"""Geometrisch-physikalische Trennung eng aneinanderliegender LEGO-Steine (Problem 1 Fix).

Löst das Problem, dass zwei sehr nah beieinander liegende oder sich berührende
Steine (insbesondere zwei parallele `LEGO 6x1`-Steine) in eine gemeinsame
Bounding Box gezogen werden oder ein direkt benachbarter Stein verschluckt wird:

1. Feinsegmentierung ohne Überbrückung schmaler Spalte (`compute_fine_foreground_mask`):
   Statt des groben 13x13-Schließ-Kernels (der Spalte bis ~10 mm zuschmiert)
   wird eine hochauflösende Vordergrundmaske berechnet, die selbst 2–3 Pixel
   schmale Tischspalte sowie Schattenfugen zwischen zwei Steinen offen hält.
2. Unbeschnittene Vollkontur-Zuordnung & Kalibrierte 25-cm-Geometrie-Dekomposition:
   Bei unserem festen Arbeitsabstand (25 cm, 1920x1080) gilt:
   - `LEGO 2x2`: ~118 x 135 px (Fläche ~14.000 px²)
   - `LEGO 4x2`: ~123 x 236 px (Fläche ~27.200 px², max. Länge ~270 px)
   - `LEGO 6x1`: ~76 x 338 px (Fläche ~22.200 px², Breite ~55..105 px)
   Liegen zwei `6x1`-Steine direkt Kante an Kante (Länge >= 275 px, Breite >= 116 px)
   oder zwei `4x2`-Steine direkt nebeneinander (Breite >= 190 px, Fläche >= 41.000 px²),
   wird der Block entlang der Orientierungsachse präzise in seine Einzelsteine zerlegt.
"""

import itertools
from typing import List, Optional, Set, Tuple
import cv2
import numpy as np

from src.data.auto_labeler import CLASS_ID_TO_NAME
from src.data.color_extractor import extract_dominant_color_name
from src.models.baseline import DetectionResult


def compute_fine_foreground_mask(
    bgr_image: np.ndarray,
    color_diff_threshold: float = 23.0,
) -> np.ndarray:
    """Erzeugt eine fein aufgelöste Vordergrundmaske, die schmale Spalte zwischen Steinen erhält."""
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
    val = hsv[:, :, 2]
    bg_val_median = float(np.median(val))

    mask_sat = (sat > 52).astype(np.uint8) * 255
    mask_delta = (
        (local_delta_e > color_diff_threshold)
        & ((sat > 42) | (np.abs(val.astype(np.float32) - bg_val_median) > 22.0))
    ).astype(np.uint8) * 255

    combined = cv2.bitwise_or(mask_delta, mask_sat)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_close, iterations=1)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_open, iterations=1)

    table_gap = (sat < 38) & (local_delta_e < 19.0) & (val > 125)
    cleaned[table_gap] = 0

    return cleaned


def _classify_single_contour_by_calibrated_size(
    long_side: float,
    short_side: float,
    fallback_cls_id: int,
) -> int:
    """Klassifiziert eine einzelne Steinkontur anhand der 25-cm-Geometrie-Kalibrierung."""
    ar = long_side / max(1.0, short_side)
    if long_side >= 275.0 and short_side <= 114.0:
        return 2  # LEGO 6x1
    if ar >= 3.05:
        return 2  # LEGO 6x1
    if ar <= 1.45 and long_side <= 185.0:
        return 0  # LEGO 2x2
    if 1.45 < ar < 3.05 and long_side < 275.0:
        return 1  # LEGO 4x2
    return fallback_cls_id


def _split_oriented_rect_into_parallel_strips(
    bgr_image: np.ndarray,
    cnt: np.ndarray,
    num_strips: int,
    target_class_id: int,
    base_conf: float,
    split_along_short_axis: bool = True,
) -> List[DetectionResult]:
    """Teilt eine verschmolzene Doppel-/Dreifach-Kontur entlang ihrer Orientierungsachse auf."""
    img_h, img_w = bgr_image.shape[:2]

    pts = cnt.reshape(-1, 2).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    box_pts = cv2.boxPoints(rect)

    p0, p1, p2, p3 = box_pts
    d01 = float(np.linalg.norm(p1 - p0))
    d12 = float(np.linalg.norm(p2 - p1))

    if split_along_short_axis:
        if d01 < d12:
            axis_a_start, axis_a_end = p0, p1
            axis_b_start, axis_b_end = p3, p2
        else:
            axis_a_start, axis_a_end = p1, p2
            axis_b_start, axis_b_end = p0, p3
    else:
        if d01 >= d12:
            axis_a_start, axis_a_end = p0, p1
            axis_b_start, axis_b_end = p3, p2
        else:
            axis_a_start, axis_a_end = p1, p2
            axis_b_start, axis_b_end = p0, p3

    split_results: List[DetectionResult] = []
    for k in range(num_strips):
        t0 = float(k) / float(num_strips)
        t1 = float(k + 1) / float(num_strips)

        c0 = axis_a_start + t0 * (axis_a_end - axis_a_start)
        c1 = axis_a_start + t1 * (axis_a_end - axis_a_start)
        c2 = axis_b_start + t1 * (axis_b_end - axis_b_start)
        c3 = axis_b_start + t0 * (axis_b_end - axis_b_start)

        strip_poly = np.vstack([c0, c1, c2, c3])
        sx1 = max(0, int(np.floor(np.min(strip_poly[:, 0]))))
        sy1 = max(0, int(np.floor(np.min(strip_poly[:, 1]))))
        sx2 = min(img_w, int(np.ceil(np.max(strip_poly[:, 0]))))
        sy2 = min(img_h, int(np.ceil(np.max(strip_poly[:, 1]))))

        color_name = extract_dominant_color_name(bgr_image, (sx1, sy1, sx2, sy2))
        split_results.append(
            DetectionResult(
                class_id=target_class_id,
                class_name=CLASS_ID_TO_NAME[target_class_id],
                confidence=round(float(base_conf), 4),
                bbox_xyxy=(sx1, sy1, sx2, sy2),
                color_name=color_name,
            )
        )

    return split_results


# Kalibrierte 25-cm-Maße: (class_id, Breite_px, Länge_px)
_BRICK_DIMS_PX = {
    0: (118.1, 135.4),  # LEGO 2x2
    1: (123.5, 236.2),  # LEGO 4x2
    2: (76.6, 337.7),   # LEGO 6x1
}


def _decompose_merged_contour_into_parallel_bricks(
    bgr_image: np.ndarray,
    cnt: np.ndarray,
    base_conf: float,
) -> Optional[List[DetectionResult]]:
    """Zerlegt eine verschmolzene Kontur in parallel liegende Steine GEMISCHTER Typen.

    Die Kontur wird in ihr orientiertes Rechteck entzerrt (Längsachse horizontal).
    Für jede Hypothese (Abfolge von 2–3 Steintypen quer zur Längsachse) wird geprüft,
    ob (a) die Summe der Steinbreiten zur Konturbreite passt und (b) die tatsächlich
    gefüllte Länge jedes Streifens zur Nennlänge seines Typs passt. So wird z. B.
    ein 4x2 direkt neben einem 6x1 korrekt als `1x 4x2 + 1x 6x1` erkannt statt als
    `3x 6x1`. Passt keine Hypothese eindeutig, wird `None` zurückgegeben.
    """
    img_h, img_w = bgr_image.shape[:2]
    rect = cv2.minAreaRect(cnt.reshape(-1, 2).astype(np.float32))
    p0, p1, p2, _ = cv2.boxPoints(rect)
    d01 = float(np.linalg.norm(p1 - p0))
    d12 = float(np.linalg.norm(p2 - p1))
    if d01 < 10 or d12 < 10:
        return None

    # Silhouette der Kontur rasterisieren und in Rechteck-Koordinaten entzerren
    sil = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.drawContours(sil, [cnt], -1, 255, thickness=cv2.FILLED)
    src = np.float32([p0, p1, p2])
    dst = np.float32([[0, 0], [d01, 0], [d01, d12]])
    M = cv2.getAffineTransform(src, dst)
    W, H = int(round(d01)), int(round(d12))
    warped_base = cv2.warpAffine(sil, M, (W, H), flags=cv2.INTER_NEAREST) > 0

    best: Optional[Tuple[float, bool, List[Tuple[int, int, int, int, int]]]] = None
    for transposed in (d01 < d12, not (d01 < d12)):
        warped = warped_base.T if transposed else warped_base
        short_px, long_px = warped.shape  # Zeilen = Querachse, Spalten = Längsachse

        for n in (2, 3):
            for seq in itertools.product((0, 1, 2), repeat=n):
                widths = [_BRICK_DIMS_PX[c][0] for c in seq]
                total_w = float(sum(widths))
                w_err = abs(total_w - short_px) / short_px
                if w_err > 0.16:
                    continue
                max_len = max(_BRICK_DIMS_PX[c][1] for c in seq)
                if abs(max_len - long_px) / long_px > 0.18:
                    continue

                scale = short_px / total_w
                err = w_err
                strips: List[Tuple[int, int, int, int, int]] = []
                y_acc = 0.0
                ok = True
                for c, w in zip(seq, widths):
                    ys = int(round(y_acc))
                    y_acc += w * scale
                    ye = int(round(y_acc))
                    band = warped[ys:ye, :]
                    if band.size == 0:
                        ok = False
                        break
                    col_cov = band.mean(axis=0)
                    cols = np.where(col_cov >= 0.5)[0]
                    if cols.size == 0:
                        ok = False
                        break
                    xs, xe = int(cols[0]), int(cols[-1]) + 1
                    meas_len = float(xe - xs)
                    exp_len = _BRICK_DIMS_PX[c][1]
                    l_err = abs(meas_len - exp_len) / exp_len
                    fill = float(band[:, xs:xe].mean())
                    if l_err > 0.22 or fill < 0.75:
                        ok = False
                        break
                    err += l_err
                    strips.append((c, xs, ys, xe, ye))
                if not ok:
                    continue
                err /= float(n)
                if best is None or err < best[0]:
                    best = (err, transposed, strips)

    if best is None:
        return None

    _, best_transposed, best_strips = best
    M_inv = cv2.invertAffineTransform(M)
    results: List[DetectionResult] = []
    for c, xs, ys, xe, ye in best_strips:
        corners = np.float32([[xs, ys], [xe, ys], [xe, ye], [xs, ye]])
        if best_transposed:
            corners = corners[:, ::-1]
        pts = cv2.transform(corners.reshape(-1, 1, 2), M_inv).reshape(-1, 2)
        bx1 = max(0, int(np.floor(pts[:, 0].min())))
        by1 = max(0, int(np.floor(pts[:, 1].min())))
        bx2 = min(img_w, int(np.ceil(pts[:, 0].max())))
        by2 = min(img_h, int(np.ceil(pts[:, 1].max())))
        results.append(
            DetectionResult(
                class_id=c,
                class_name=CLASS_ID_TO_NAME[c],
                confidence=round(float(base_conf), 4),
                bbox_xyxy=(bx1, by1, bx2, by2),
                color_name=extract_dominant_color_name(bgr_image, (bx1, by1, bx2, by2)),
            )
        )
    return results


def refine_and_split_close_detections(
    bgr_image: np.ndarray,
    detections: List[DetectionResult],
) -> List[DetectionResult]:
    """Trennt zusammenhängende oder zu einer einzigen Box verschmolzene Nachbarsteine auf."""
    if not detections or bgr_image is None or bgr_image.size == 0:
        return detections

    # Hat das auf Baugruppen trainierte Modell bereits >= 2 Steine erkannt,
    # vertrauen wir direkt den gelernten Modell-Detektionen ohne Heuristik-Eingriff:
    if len(detections) >= 2:
        return detections

    img_h, img_w = bgr_image.shape[:2]
    fine_mask = compute_fine_foreground_mask(bgr_image)
    all_cnts, _ = cv2.findContours(fine_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_global_cnts = [
        c for c in all_cnts if 3200.0 <= float(cv2.contourArea(c)) <= float(img_h * img_w) * 0.25
    ]

    refined: List[DetectionResult] = []
    handled_contour_ids: Set[int] = set()

    def _overlapping_contours(det: DetectionResult) -> List[Tuple[int, np.ndarray]]:
        x1, y1, x2, y2 = det.bbox_xyxy
        bw, bh = x2 - x1, y2 - y1
        out = []
        for idx, c in enumerate(valid_global_cnts):
            cx, cy, cw, ch = cv2.boundingRect(c)
            ix1, iy1 = max(x1, cx), max(y1, cy)
            ix2, iy2 = min(x2, cx + cw), min(y2, cy + ch)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / max(1.0, float(min(bw * bh, cw * ch))) >= 0.35:
                out.append((idx, c))
        return out

    det_overlaps = [_overlapping_contours(d) for d in detections]
    # Wie viele Detektionen teilen sich dieselbe Kontur? (>= 2 => YOLO hat bereits getrennt)
    contour_det_count: dict = {}
    for ovl in det_overlaps:
        for idx, _ in ovl:
            contour_det_count[idx] = contour_det_count.get(idx, 0) + 1

    for det, overlapping_cnts in zip(detections, det_overlaps):
        x1, y1, x2, y2 = det.bbox_xyxy
        bw, bh = x2 - x1, y2 - y1
        if bw < 20 or bh < 20:
            refined.append(det)
            continue

        # Fall 1: In einer einzigen Bounding Box befinden sich >= 2 getrennte Steinkonturen!
        if len(overlapping_cnts) >= 2:
            for idx, c in overlapping_cnts:
                handled_contour_ids.add(idx)
                cx, cy, cw, ch = cv2.boundingRect(c)
                (_, _), (rw, rh), _ = cv2.minAreaRect(c)
                long_s, short_s = float(max(rw, rh)), float(min(rw, rh))
                new_cid = _classify_single_contour_by_calibrated_size(
                    long_s, short_s, det.class_id
                )
                nx1 = max(0, cx - 3)
                ny1 = max(0, cy - 3)
                nx2 = min(img_w, cx + cw + 3)
                ny2 = min(img_h, cy + ch + 3)
                col_name = extract_dominant_color_name(bgr_image, (nx1, ny1, nx2, ny2))
                refined.append(
                    DetectionResult(
                        class_id=new_cid,
                        class_name=CLASS_ID_TO_NAME[new_cid],
                        confidence=det.confidence,
                        bbox_xyxy=(nx1, ny1, nx2, ny2),
                        color_name=col_name,
                    )
                )
            continue

        # Fall 2: Steine berühren sich komplett ohne Spalt (1 verschmolzene Vollkontur)
        if len(overlapping_cnts) == 1:
            idx, main_cnt = overlapping_cnts[0]

            # 2-0) YOLO hat die Steine dieser Kontur bereits einzeln erkannt
            #      -> YOLO-Boxen unverändert übernehmen, NICHT zusätzlich zerlegen.
            if contour_det_count.get(idx, 0) >= 2:
                handled_contour_ids.add(idx)
                refined.append(det)
                continue

            (_, _), (rw, rh), _ = cv2.minAreaRect(main_cnt)
            long_s, short_s = float(max(rw, rh)), float(min(rw, rh))

            # 2a) Kontur ist zu breit/groß für einen Einzelstein -> parallele Steine
            #     (auch gemischte Typen, z. B. 4x2 neben 6x1) per Geometrie-Hypothesen zerlegen
            too_big_for_single = (long_s >= 275.0 and short_s >= 116.0) or short_s >= 160.0
            if too_big_for_single and long_s < 530.0:
                if idx in handled_contour_ids:
                    continue
                handled_contour_ids.add(idx)
                parts = _decompose_merged_contour_into_parallel_bricks(
                    bgr_image, main_cnt, det.confidence
                )
                if parts:
                    refined.extend(parts)
                else:
                    # Keine eindeutige Zerlegung -> lieber YOLO vertrauen als raten
                    refined.append(det)
                continue

            # 2b) Zwei 6x1-Steine liegen Stirn an Stirn (12x1 Noppen)
            if long_s >= 530.0 and short_s <= 115.0:
                if idx not in handled_contour_ids:
                    handled_contour_ids.add(idx)
                    strips = _split_oriented_rect_into_parallel_strips(
                        bgr_image=bgr_image,
                        cnt=main_cnt,
                        num_strips=2,
                        target_class_id=2,
                        base_conf=det.confidence,
                        split_along_short_axis=False,
                    )
                    refined.extend(strips)
                continue

            handled_contour_ids.add(idx)
            # 2d) Einzelner 6x1-Stein (Länge >= 285 px, Breite <= 105 px) sicher als 6x1 zuordnen
            if long_s >= 285.0 and short_s <= 105.0 and det.class_id != 2:
                det = DetectionResult(
                    class_id=2,
                    class_name=CLASS_ID_TO_NAME[2],
                    confidence=det.confidence,
                    bbox_xyxy=det.bbox_xyxy,
                    color_name=det.color_name,
                )

        refined.append(det)

    # Fall 3: Direkt benachbarter Stein (< 85 px Abstand zu einer erkannten Box),
    # dessen eigene YOLO-Box wegen zu großer Nähe/Überlappung unterdrückt wurde
    for idx, c in enumerate(valid_global_cnts):
        if idx in handled_contour_ids:
            continue
        area = float(cv2.contourArea(c))
        if area < 9000.0 or area > 34000.0:
            continue
        cx, cy, cw, ch = cv2.boundingRect(c)
        if cx < 90 or cy < 70 or (cx + cw) > (img_w - 90) or (cy + ch) > (img_h - 70):
            continue
        hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(c))))
        if (area / hull_area) < 0.80:
            continue

        # Prüfe ob diese Kontur unmittelbar neben einer bereits erkannten Box liegt
        near_existing = False
        for d in refined:
            dx1, dy1, dx2, dy2 = d.bbox_xyxy
            gap_x = max(0, max(cx - dx2, dx1 - (cx + cw)))
            gap_y = max(0, max(cy - dy2, dy1 - (cy + ch)))
            if float(np.hypot(gap_x, gap_y)) <= 85.0:
                near_existing = True
                break

        if near_existing:
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            long_s, short_s = float(max(rw, rh)), float(min(rw, rh))
            rec_cid = _classify_single_contour_by_calibrated_size(long_s, short_s, 2)
            nx1, ny1 = max(0, cx - 3), max(0, cy - 3)
            nx2, ny2 = min(img_w, cx + cw + 3), min(img_h, cy + ch + 3)
            col_name = extract_dominant_color_name(bgr_image, (nx1, ny1, nx2, ny2))
            refined.append(
                DetectionResult(
                    class_id=rec_cid,
                    class_name=CLASS_ID_TO_NAME[rec_cid],
                    confidence=0.82,
                    bbox_xyxy=(nx1, ny1, nx2, ny2),
                    color_name=col_name,
                )
            )

    # Deduplizierung stark überlappender Boxen (IoU > 0.65)
    final_dets: List[DetectionResult] = []
    for cand in sorted(refined, key=lambda d: d.confidence, reverse=True):
        cx1, cy1, cx2, cy2 = cand.bbox_xyxy
        c_area = max(1, (cx2 - cx1) * (cy2 - cy1))
        duplicate = False
        for kept in final_dets:
            kx1, ky1, kx2, ky2 = kept.bbox_xyxy
            ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
            ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            k_area = max(1, (kx2 - kx1) * (ky2 - ky1))
            iou = inter / float(c_area + k_area - inter)
            if iou > 0.65:
                duplicate = True
                break
        if not duplicate:
            final_dets.append(cand)

    final_dets.sort(key=lambda d: (d.bbox_xyxy[1] // 80, d.bbox_xyxy[0]))
    return final_dets
