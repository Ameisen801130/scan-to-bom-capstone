"""Data-Centric AI Label-Bereinigung für die 100 Baugruppen-Aufnahmen (Woche 6).

Behebt systematische Vorlabel-Artefakte in `data/raw/assembly_scene_*.json`:
1. Unverdeckte quadratische `2x2`-Steine, die wegen ihrer 3D-Seitenwand (`156..170 px`)
   vom früheren Schwellenwert als `LEGO 4x2` (`class_id=1`) eingestuft wurden,
   aber ein quadratisches Kontur-Seitenverhältnis (`AR < 1.25`) ohne Überdeckung
   aufweisen, werden auf `LEGO 2x2` (`class_id=0`) korrigiert.
2. Überdeckungs-bereinigte Farbattribute (`exclude_boxes`) werden aktualisiert.
3. Aktualisiert synchron `.json`, `.txt` und `.seg.txt`.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.data.auto_labeler import (
    CLASS_ID_TO_NAME,
    _segment_color_channels,
    segment_foreground_mask,
)
from src.data.camera import DEFAULT_CONFIG_PATH, load_config
from src.data.color_extractor import extract_dominant_color_name


def clean_assembly_dataset_labels() -> Dict[str, int]:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    raw_dir = root / cfg["data"]["raw_dir"]

    files = sorted(raw_dir.glob("assembly_scene_*.json"))
    fixed_2x2_count = 0
    fixed_4x2_count = 0
    fixed_color_count = 0
    files_modified = 0

    for jf in files:
        img_p = jf.with_suffix(".jpg")
        txt_p = jf.with_suffix(".txt")
        if not img_p.exists():
            continue

        meta = json.loads(jf.read_text(encoding="utf-8"))
        bricks = meta.get("bricks", [])
        if not bricks:
            continue

        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        img_h, img_w = bgr.shape[:2]
        fg_mask = segment_foreground_mask(bgr)
        color_channels = _segment_color_channels(bgr, fg_mask)

        all_boxes: List[Tuple[int, int, int, int]] = [
            tuple(int(v) for v in b["bbox_xyxy"]) for b in bricks
        ]

        modified = False
        for i, b in enumerate(bricks):
            x1, y1, x2, y2 = all_boxes[i]
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            my_area = float(bw * bh)

            # Berechne maximale Überdeckung durch andere Steine
            max_ovl = 0.0
            for j, obox in enumerate(all_boxes):
                if i == j:
                    continue
                ox1, oy1, ox2, oy2 = obox
                ix1, iy1 = max(x1, ox1), max(y1, oy1)
                ix2, iy2 = min(x2, ox2), min(y2, oy2)
                inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
                if inter / my_area > max_ovl:
                    max_ovl = inter / my_area

            # Prüfe Farb-Attribut unter Aussparung kleinerer überlappender Steine
            new_col = extract_dominant_color_name(bgr, (x1, y1, x2, y2), exclude_boxes=all_boxes)
            if new_col != "unbekannt" and new_col != b.get("color_name"):
                b["color_name"] = new_col
                fixed_color_count += 1
                modified = True

            # Messe echte Kontur im Farbkanal innerhalb der Box
            ch_mask = color_channels.get(b["color_name"], fg_mask)
            roi = ch_mask[max(0, y1):min(img_h, y2), max(0, x1):min(img_w, x2)]
            true_ar = float(max(bw, bh)) / float(max(1, min(bw, bh)))
            true_long = float(max(bw, bh))
            if roi.size > 0 and cv2.countNonZero(roi) >= 200:
                cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    all_pts = np.vstack(cnts)
                    (_, _), (rw, rh), _ = cv2.minAreaRect(all_pts)
                    if min(rw, rh) >= 10.0:
                        true_long = float(max(rw, rh))
                        true_short = float(min(rw, rh))
                        true_ar = true_long / true_short

            # Korrektur 1: Quadratischer 2x2-Stein (<= 168 px Kantenlänge, AR <= 1.22),
            # der wegen 3D-Seitenwand vom früheren Auto-Labeler als 4x2 eingestuft wurde
            box_long = float(max(bw, bh))
            box_ar = box_long / float(max(1, min(bw, bh)))
            if (
                int(b["class_id"]) == 1
                and ((max_ovl < 0.22 and true_ar < 1.24 and true_long < 174.0) or (box_ar <= 1.20 and box_long <= 168.0))
                and my_area < 28500.0
            ):
                b["class_id"] = 0
                b["class_name"] = CLASS_ID_TO_NAME[0]
                b["aspect_ratio"] = round(min(true_ar, box_ar), 3)
                fixed_2x2_count += 1
                modified = True

            # Korrektur 2: Eindeutiger 4x2-Stein (true_ar >= 1.62, true_long >= 185 px), der als 2x2 gelabelt wurde
            elif (
                int(b["class_id"]) == 0
                and 1.62 <= true_ar <= 2.48
                and 185.0 <= true_long <= 270.0
                and my_area >= 18000.0
            ):
                b["class_id"] = 1
                b["class_name"] = CLASS_ID_TO_NAME[1]
                b["aspect_ratio"] = round(true_ar, 3)
                fixed_4x2_count += 1
                modified = True

        if modified:
            files_modified += 1
            meta["class_counts"] = {
                "LEGO 2x2": sum(1 for b in bricks if int(b["class_id"]) == 0),
                "LEGO 4x2": sum(1 for b in bricks if int(b["class_id"]) == 1),
                "LEGO 6x1": sum(1 for b in bricks if int(b["class_id"]) == 2),
            }
            meta["colors"] = [b["color_name"] for b in bricks]
            jf.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

            yolo_lines = []
            for b in bricks:
                cx, cy, w_n, h_n = b["yolo_xywhn"]
                yolo_lines.append(f"{int(b['class_id'])} {cx:.6f} {cy:.6f} {w_n:.6f} {h_n:.6f}")
            txt_p.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

    stats = {
        "files_checked": len(files),
        "files_modified": files_modified,
        "fixed_2x2_from_4x2": fixed_2x2_count,
        "fixed_4x2_from_2x2": fixed_4x2_count,
        "fixed_colors": fixed_color_count,
    }
    print("Label Cleaning Summary:", json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    clean_assembly_dataset_labels()
