"""Konvertiert Einzelstein-Aufnahmen aus data/raw in YOLOv8-Segmentation-Polygone.

Aus den 1080p-Rohbildern und den Bounding-Boxen der separaten Einzelsteine
wird die exakte Objektkontur (CIELAB/HSV-Segmentierung) extrahiert,
mit cv2.approxPolyDP vereinfacht und im normierten YOLO-Seg Format
`class_id x1 y1 x2 y2 ... xn yn` gespeichert.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import json
import numpy as np

from src.models.close_brick_splitter import compute_fine_foreground_mask


def extract_polygon_for_bbox(
    fine_mask: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    epsilon_ratio: float = 0.004,
) -> Optional[np.ndarray]:
    """Extrahiert ein geglättetes Polygon für einen Baustein innerhalb seiner Bounding-Box."""
    h, w = fine_mask.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    pad = 6
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)

    roi = fine_mask[ry1:ry2, rx1:rx2].copy()
    if roi.size == 0 or cv2.countNonZero(roi) < 500:
        return None

    cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    largest_cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(largest_cnt) < 1500:
        return None

    # Globalisieren
    global_cnt = largest_cnt + np.array([[[rx1, ry1]]], dtype=np.int32)
    peri = cv2.arcLength(global_cnt, True)
    approx = cv2.approxPolyDP(global_cnt, epsilon_ratio * peri, True)

    if len(approx) < 4:
        # Fallback auf konvexe Hülle oder minAreaRect
        rect = cv2.minAreaRect(global_cnt)
        approx = cv2.boxPoints(rect).astype(np.int32).reshape(-1, 1, 2)

    return approx.reshape(-1, 2)


def convert_raw_dataset_to_segmentation_labels(
    raw_dir: Path,
    overwrite: bool = True,
) -> Dict[str, int]:
    """Liest alle .json / .jpg in data/raw und generiert .seg.txt mit Polygonen."""
    raw_dir = Path(raw_dir)
    json_files = sorted(raw_dir.glob("*.json"))
    stats = {"processed": 0, "polygons_created": 0, "skipped_background": 0}

    for jf in json_files:
        img_path = jf.with_suffix(".jpg")
        seg_txt_path = jf.with_suffix(".seg.txt")
        if not img_path.exists():
            continue

        meta = json.loads(jf.read_text(encoding="utf-8"))
        bricks = meta.get("bricks", [])
        if not bricks:
            # Hintergrund / leeres Bild
            seg_txt_path.write_text("", encoding="utf-8")
            stats["skipped_background"] += 1
            stats["processed"] += 1
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        fine_mask = compute_fine_foreground_mask(bgr)

        lines: List[str] = []
        for b in bricks:
            cid = int(b["class_id"])
            bx1, by1, bx2, by2 = b["bbox_xyxy"]
            poly = extract_polygon_for_bbox(fine_mask, (bx1, by1, bx2, by2))
            if poly is None or len(poly) < 3:
                # Fallback auf Boxpunkte falls Maske im Randbereich fehlt
                poly = np.array([
                    [bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]
                ], dtype=np.float32)

            # In normierte Koordinaten (0..1) konvertieren
            norm_pts = []
            for px, py in poly:
                nx = max(0.0, min(1.0, float(px) / float(w)))
                ny = max(0.0, min(1.0, float(py) / float(h)))
                norm_pts.append(f"{nx:.6f} {ny:.6f}")

            line = f"{cid} " + " ".join(norm_pts)
            lines.append(line)
            stats["polygons_created"] += 1

        seg_txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats["processed"] += 1

    return stats


if __name__ == "__main__":
    from src.data.camera import DEFAULT_CONFIG_PATH, load_config
    cfg = load_config(DEFAULT_CONFIG_PATH)
    r_dir = Path(cfg["project"]["root_dir"]) / cfg["data"]["raw_dir"]
    res = convert_raw_dataset_to_segmentation_labels(r_dir)
    print("Segmentation labels generated:", res)
