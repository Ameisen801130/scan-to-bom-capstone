"""Offline Data Augmentation (Spiegeln & Perspektiv-Verzerrung) für den Trainings-Split.

Wendet ausschließlich auf die Trainingsbilder (`train`-Split aus `split_manifest.json`)
folgende geometrische und photometrische Transformationen an:
1. `flip_h`: Horizontale Spiegelung (inkl. exakter Spiegelung aller Boxen & Polygone)
2. `flip_v`: Vertikale Spiegelung (inkl. exakter Spiegelung aller Boxen & Polygone)
3. `persp_tilt`: Leichte Perspektiv-Verzerrung + kleine Rotation (±5°) + Helligkeits-Shift
   mit exakter Homographie-Transformation (`cv2.perspectiveTransform`) aller Labels.

Die Validierungs- (`val`) und Test-Splits (`test`) bleiben zu 100 % unveränderte Originalbilder
(0 % Data Leakage).
"""

import json
from pathlib import Path
import random
import shutil
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.data.camera import DEFAULT_CONFIG_PATH, load_config


def _parse_yolo_boxes(txt_path: Path) -> List[Tuple[int, float, float, float, float]]:
    if not txt_path.exists():
        return []
    out = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            out.append(
                (
                    int(parts[0]),
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                )
            )
    return out


def _parse_yolo_polygons(seg_path: Path) -> List[Tuple[int, np.ndarray]]:
    if not seg_path.exists():
        return []
    out = []
    for line in seg_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
            cid = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
            out.append((cid, pts))
    return out


def _format_yolo_boxes(boxes: List[Tuple[int, float, float, float, float]]) -> str:
    lines = [
        f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        for (cid, cx, cy, bw, bh) in boxes
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _format_yolo_polygons(polys: List[Tuple[int, np.ndarray]]) -> str:
    lines = []
    for cid, pts in polys:
        coord_str = " ".join(
            f"{max(0.0, min(1.0, float(px))):.6f} {max(0.0, min(1.0, float(py))):.6f}"
            for px, py in pts
        )
        lines.append(f"{cid} {coord_str}")
    return "\n".join(lines) + ("\n" if lines else "")


def _warp_perspective_sample(
    bgr: np.ndarray,
    boxes: List[Tuple[int, float, float, float, float]],
    polys: List[Tuple[int, np.ndarray]],
    rng: random.Random,
) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]], List[Tuple[int, np.ndarray]]]:
    """Erzeugt eine dezente Perspektiv- & Rotationsverzerrung inkl. exakter Label-Projektion."""
    h, w = bgr.shape[:2]

    # 1. Kleine Rotation (-5.5° .. +5.5°) + leichter Zoom (0.96 .. 1.04)
    angle = rng.uniform(-5.5, 5.5)
    scale = rng.uniform(0.96, 1.04)
    M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M_rot_3x3 = np.vstack([M_rot, [0.0, 0.0, 1.0]])

    # 2. Sanfte Perspektiv-Neigung der 4 Bildecken (±2.5 % der Bildgröße)
    max_dx = w * 0.025
    max_dy = h * 0.025
    src_corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_corners = np.float32(
        [
            [rng.uniform(-max_dx, max_dx), rng.uniform(-max_dy, max_dy)],
            [w + rng.uniform(-max_dx, max_dx), rng.uniform(-max_dy, max_dy)],
            [w + rng.uniform(-max_dx, max_dx), h + rng.uniform(-max_dy, max_dy)],
            [rng.uniform(-max_dx, max_dx), h + rng.uniform(-max_dy, max_dy)],
        ]
    )
    M_persp = cv2.getPerspectiveTransform(src_corners, dst_corners)
    H_mat = M_persp @ M_rot_3x3

    border_col = tuple(int(x) for x in np.median(bgr.reshape(-1, 3), axis=0))
    warped_bgr = cv2.warpPerspective(
        bgr,
        H_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_col,
    )

    # Leichte Helligkeits-/Kontrast-Variation (±8 %)
    alpha = rng.uniform(0.93, 1.07)
    beta = rng.uniform(-10.0, 10.0)
    warped_bgr = np.clip(warped_bgr.astype(np.float32) * alpha + beta, 0, 255).astype(
        np.uint8
    )

    # Transformiere Polygone zuerst (und leite falls möglich die neuen Boxen daraus ab)
    new_polys: List[Tuple[int, np.ndarray]] = []
    for cid, pts_norm in polys:
        pts_px = np.column_stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h]).astype(
            np.float32
        )
        warped_px = cv2.perspectiveTransform(pts_px.reshape(-1, 1, 2), H_mat).reshape(
            -1, 2
        )
        warped_norm = np.column_stack(
            [
                np.clip(warped_px[:, 0] / float(w), 0.0, 1.0),
                np.clip(warped_px[:, 1] / float(h), 0.0, 1.0),
            ]
        )
        new_polys.append((cid, warped_norm))

    new_boxes: List[Tuple[int, float, float, float, float]] = []
    for cid, cx, cy, bw, bh in boxes:
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        corners_px = np.float32(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        ).reshape(-1, 1, 2)
        wc = cv2.perspectiveTransform(corners_px, H_mat).reshape(-1, 2)
        nx1 = float(np.clip(wc[:, 0].min() / w, 0.0, 1.0))
        ny1 = float(np.clip(wc[:, 1].min() / h, 0.0, 1.0))
        nx2 = float(np.clip(wc[:, 0].max() / w, 0.0, 1.0))
        ny2 = float(np.clip(wc[:, 1].max() / h, 0.0, 1.0))
        if (nx2 - nx1) > 0.01 and (ny2 - ny1) > 0.01:
            new_boxes.append(
                (
                    cid,
                    (nx1 + nx2) / 2.0,
                    (ny1 + ny2) / 2.0,
                    nx2 - nx1,
                    ny2 - ny1,
                )
            )

    return warped_bgr, new_boxes, new_polys


def build_augmented_yolo_and_seg_datasets(seed: int = 42) -> Dict[str, int]:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    raw_dir = root / cfg["data"]["raw_dir"]
    manifest_path = root / "reports" / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    yolo_det_root = root / "data" / "processed" / "yolo"
    yolo_seg_root = root / "data" / "processed" / "yolo_seg"

    # Bereinige und erstelle Zielordner füryolo_seg sowie vorherige aug_* Dateien in yolo
    for old_aug in (yolo_det_root / "images" / "train").glob("aug_*"):
        old_aug.unlink()
    for old_aug in (yolo_det_root / "labels" / "train").glob("aug_*"):
        old_aug.unlink()

    if yolo_seg_root.exists():
        shutil.rmtree(yolo_seg_root)
    for split in ("train", "val", "test"):
        (yolo_seg_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_seg_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Mappe scene_id -> stem in data/raw
    scene_to_stem: Dict[str, str] = {}
    for jf in raw_dir.glob("*.json"):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        scene_to_stem[meta["scene_id"]] = meta.get("stem", jf.stem)

    # 1. Kopiere alle realen Bilder & Polygon-Labels in yolo_seg (train / val / test)
    for split, s_info in manifest["splits"].items():
        for sid in s_info["scene_ids"]:
            stem = scene_to_stem.get(sid)
            if not stem:
                continue
            img_p = raw_dir / f"{stem}.jpg"
            seg_p = raw_dir / f"{stem}.seg.txt"
            txt_p = raw_dir / f"{stem}.txt"
            if not img_p.exists():
                continue
            shutil.copy2(img_p, yolo_seg_root / "images" / split / f"{stem}.jpg")
            if seg_p.exists():
                shutil.copy2(seg_p, yolo_seg_root / "labels" / split / f"{stem}.txt")
            elif txt_p.exists():
                shutil.copy2(txt_p, yolo_seg_root / "labels" / split / f"{stem}.txt")

    # 2. Offline-Augmentation (Spiegeln H, Spiegeln V, Perspektiv-Tilt) NUR auf dem Train-Split!
    rng = random.Random(seed)
    aug_created = 0
    train_sids = manifest["splits"]["train"]["scene_ids"]

    for sid in sorted(train_sids):
        stem = scene_to_stem.get(sid)
        if not stem or stem.startswith("background_"):
            continue
        img_p = raw_dir / f"{stem}.jpg"
        txt_p = raw_dir / f"{stem}.txt"
        seg_p = raw_dir / f"{stem}.seg.txt"
        if not img_p.exists() or not txt_p.exists():
            continue

        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        boxes = _parse_yolo_boxes(txt_p)
        polys = _parse_yolo_polygons(seg_p)

        # Für Baugruppen-Szenen (assembly_scene_*) erzeugen wir alle 3 Varianten
        # (Flip H, Flip V, Perspektiv-Verzerrung); für Einzelstein-Szenen Flip H + Perspektive:
        is_assembly = stem.startswith("assembly_scene_") or stem.startswith("mixed_scene_")

        # Variante A: Horizontal spiegeln (Flip H)
        img_fh = cv2.flip(bgr, 1)
        boxes_fh = [(cid, 1.0 - cx, cy, bw, bh) for (cid, cx, cy, bw, bh) in boxes]
        polys_fh = [
            (cid, np.column_stack([1.0 - pts[:, 0], pts[:, 1]])) for (cid, pts) in polys
        ]

        # Variante B: Vertikal spiegeln (Flip V)
        img_fv = cv2.flip(bgr, 0)
        boxes_fv = [(cid, cx, 1.0 - cy, bw, bh) for (cid, cx, cy, bw, bh) in boxes]
        polys_fv = [
            (cid, np.column_stack([pts[:, 0], 1.0 - pts[:, 1]])) for (cid, pts) in polys
        ]

        # Variante C: Leichte Perspektiv- & Winkelverzerrung
        img_pt, boxes_pt, polys_pt = _warp_perspective_sample(bgr, boxes, polys, rng)

        variants = [("fliph", img_fh, boxes_fh, polys_fh), ("persp", img_pt, boxes_pt, polys_pt)]
        if is_assembly:
            variants.append(("flipv", img_fv, boxes_fv, polys_fv))

        for v_tag, v_img, v_boxes, v_polys in variants:
            aug_stem = f"aug_{v_tag}_{stem}"
            # Speichere für Detection (yolo)
            cv2.imwrite(
                str(yolo_det_root / "images" / "train" / f"{aug_stem}.jpg"),
                v_img,
                [int(cv2.IMWRITE_JPEG_QUALITY), 92],
            )
            (yolo_det_root / "labels" / "train" / f"{aug_stem}.txt").write_text(
                _format_yolo_boxes(v_boxes), encoding="utf-8"
            )
            # Speichere für Segmentation (yolo_seg)
            cv2.imwrite(
                str(yolo_seg_root / "images" / "train" / f"{aug_stem}.jpg"),
                v_img,
                [int(cv2.IMWRITE_JPEG_QUALITY), 92],
            )
            (yolo_seg_root / "labels" / "train" / f"{aug_stem}.txt").write_text(
                _format_yolo_polygons(v_polys) if v_polys else _format_yolo_boxes(v_boxes),
                encoding="utf-8",
            )
            aug_created += 1

    # Schreibe dataset_seg.yaml
    yaml_seg = yolo_seg_root / "dataset_seg.yaml"
    yaml_seg.write_text(
        f"path: {yolo_seg_root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: LEGO 2x2\n"
        "  1: LEGO 4x2\n"
        "  2: LEGO 6x1\n",
        encoding="utf-8",
    )

    stats = {
        "real_train": len(train_sids),
        "augmented_added_to_train": aug_created,
        "total_train_images": len(list((yolo_det_root / "images" / "train").glob("*.jpg"))),
        "val_images": len(list((yolo_det_root / "images" / "val").glob("*.jpg"))),
        "test_images": len(list((yolo_det_root / "images" / "test").glob("*.jpg"))),
    }
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    build_augmented_yolo_and_seg_datasets()

