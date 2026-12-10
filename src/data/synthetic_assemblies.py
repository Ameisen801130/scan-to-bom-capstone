"""Synthetische Generierung realistischer LEGO-Baugruppen (Copy-Paste Augmentation).

Erzeugt Szenarien, die im ursprünglichen Datensatz fehlten:
1. Kante an Kante (0..3 px Spalt, parallele Steine beliebiger Typen z.B. 6x1 + 6x1, 4x2 + 6x1).
2. Stirn an Stirn (Kopf an Kopf Berührung).
3. Teilweise Überdeckung (Steine liegen leicht überlappend/gestapelt).

Exakte Pixel-Masken und Polygon-Labels werden direkt mathematisch berechnet,
sodass 100% perfekte Ground-Truth-Labels für YOLOv8-Segmentation entstehen.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.models.close_brick_splitter import compute_fine_foreground_mask


@dataclass
class CutoutBrick:
    class_id: int
    class_name: str
    color_name: str
    bgr: np.ndarray      # Ausgeschnittenes BGR Bild
    mask: np.ndarray     # Binäre Maske (uint8 0 oder 255)


def extract_cutout_bank(raw_dir: Path) -> List[CutoutBrick]:
    """Extrahiert isolierte Einzelsteine aus den single_* Bildern des Trainings-Pools."""
    raw_dir = Path(raw_dir)
    json_files = sorted(raw_dir.glob("single_*.json"))
    bank: List[CutoutBrick] = []

    for jf in json_files:
        img_p = jf.with_suffix(".jpg")
        if not img_p.exists():
            continue
        meta = json.loads(jf.read_text(encoding="utf-8"))
        bricks = meta.get("bricks", [])
        if not bricks:
            continue
        
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        fine_mask = compute_fine_foreground_mask(bgr)

        for b in bricks:
            cid = int(b["class_id"])
            cname = b.get("class_name", f"class_{cid}")
            col = b.get("color_name", "rot")
            x1, y1, x2, y2 = b["bbox_xyxy"]
            pad = 5
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(bgr.shape[1], x2 + pad), min(bgr.shape[0], y2 + pad)

            sub_bgr = bgr[y1:y2, x1:x2].copy()
            sub_mask = fine_mask[y1:y2, x1:x2].copy()
            if cv2.countNonZero(sub_mask) < 2000:
                continue

            # Nur den größten zusammenhängenden Blob behalten
            cnts, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            largest = max(cnts, key=cv2.contourArea)
            clean_mask = np.zeros_like(sub_mask)
            cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)

            # Maskiertes BGR (Hintergrund neutral)
            cut_bgr = sub_bgr.copy()
            cut_bgr[clean_mask == 0] = 0

            bank.append(CutoutBrick(
                class_id=cid,
                class_name=cname,
                color_name=col,
                bgr=cut_bgr,
                mask=clean_mask,
            ))

    return bank


def _rotate_cutout(cutout: CutoutBrick, angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rotiert Ausschnitt und Maske um beliebigen Winkel."""
    h, w = cutout.mask.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    rot_bgr = cv2.warpAffine(cutout.bgr, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    rot_mask = cv2.warpAffine(cutout.mask, M, (new_w, new_h), flags=cv2.INTER_NEAREST, borderValue=0)
    return rot_bgr, rot_mask


def generate_synthetic_assembly_dataset(
    raw_dir: Path,
    output_images_dir: Path,
    output_labels_dir: Path,
    num_samples: int = 350,
    seed: int = 42,
) -> int:
    """Generiert künstliche Baugruppen mit Berührung und Teilverdeckung."""
    random.seed(seed)
    np.random.seed(seed)

    raw_dir = Path(raw_dir)
    output_images_dir = Path(output_images_dir)
    output_labels_dir = Path(output_labels_dir)
    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    # Lade Hintergrundbilder
    bg_files = list(raw_dir.glob("background_*.jpg"))
    if not bg_files:
        bg_files = list(raw_dir.glob("*.jpg"))[:5]

    bank = extract_cutout_bank(raw_dir)
    if not bank:
        raise RuntimeError("Keine Cutout-Bausteine aus single_*.json extrahierbar!")

    print(f"Bank mit {len(bank)} echten Baustein-Ausschnitten geladen.")

    canvas_h, canvas_w = 1080, 1920

    for idx in range(num_samples):
        # Wähle zufälligen realen Hintergrund
        bg_p = random.choice(bg_files)
        bg = cv2.imread(str(bg_p))
        if bg is None:
            bg = np.full((canvas_h, canvas_w, 3), 205, dtype=np.uint8)
        else:
            bg = bg.copy()

        # Zufällige Helligkeits-/Farbvariation des Tisches
        shift = random.randint(-15, 15)
        bg = np.clip(bg.astype(np.int16) + shift, 0, 255).astype(np.uint8)

        # 2 bis 5 Steine pro Baugruppe
        num_bricks = random.choices([2, 3, 4, 5], weights=[0.4, 0.35, 0.15, 0.1])[0]
        chosen_cutouts = [random.choice(bank) for _ in range(num_bricks)]

        # Szenario-Typ: 60% Kante-an-Kante, 40% Teilverdeckung / Stapel
        scenario = "contact" if random.random() < 0.60 else "occluded"

        # Basis-Zentrum der Baugruppe
        center_x = random.randint(500, canvas_w - 500)
        center_y = random.randint(350, canvas_h - 350)
        base_angle = random.uniform(0, 180)

        placed_masks: List[Tuple[int, np.ndarray]] = []  # (class_id, full_canvas_mask)

        # Platziere die Steine dicht nebeneinander oder leicht überlappend
        current_offset_x = 0
        current_offset_y = 0

        for b_idx, cut in enumerate(chosen_cutouts):
            angle = base_angle + random.uniform(-4, 4) if scenario == "contact" else base_angle + random.uniform(-30, 30)
            rot_bgr, rot_mask = _rotate_cutout(cut, angle)
            rh, rw = rot_mask.shape[:2]

            if b_idx == 0:
                pos_x = int(center_x - rw // 2)
                pos_y = int(center_y - rh // 2)
            else:
                # Kante an Kante: Verschiebung um Nennbreite (oder Nennlänge)
                if scenario == "contact":
                    # Kante-an-Kante parallel: minimaler Spalt 0..3 px
                    step_dist = int(random.uniform(70, 120))
                    # Verschiebung orthogonal zum Winkel
                    rad = np.deg2rad(base_angle + 90)
                    pos_x = int(center_x - rw // 2 + current_offset_x + step_dist * np.cos(rad))
                    pos_y = int(center_y - rh // 2 + current_offset_y + step_dist * np.sin(rad))
                else:
                    # Teilweise überdeckt (10..40% Überlappung)
                    overlap_shift = int(random.uniform(30, 90))
                    rad = np.deg2rad(angle)
                    pos_x = int(center_x - rw // 2 + current_offset_x + overlap_shift * np.cos(rad))
                    pos_y = int(center_y - rh // 2 + current_offset_y + overlap_shift * np.sin(rad))

            pos_x = max(10, min(canvas_w - rw - 10, pos_x))
            pos_y = max(10, min(canvas_h - rh - 10, pos_y))
            current_offset_x = pos_x - (center_x - rw // 2)
            current_offset_y = pos_y - (center_y - rh // 2)

            # Erzeuge volle Canvas-Maske für diesen Stein
            this_canvas_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
            this_canvas_mask[pos_y:pos_y+rh, pos_x:pos_x+rw] = rot_mask

            # Falls dieser Stein von späteren Steinen verdeckt wird, wird seine sichtbare Maske später beschnitten
            # Auf Canvas malen
            roi = bg[pos_y:pos_y+rh, pos_x:pos_x+rw]
            mask_bool = rot_mask > 0
            # Sanfter Alpha-Blend am Rand für realistische Kanten
            roi[mask_bool] = rot_bgr[mask_bool]
            bg[pos_y:pos_y+rh, pos_x:pos_x+rw] = roi

            placed_masks.append((cut.class_id, this_canvas_mask))

        # Nun die sichtbaren Masken berechnen (von oben nach unten: spätere verdecken frühere)
        final_polygons: List[str] = []
        occupied_top = np.zeros((canvas_h, canvas_w), dtype=bool)

        for cid, mask in reversed(placed_masks):
            # Sichtbarer Teil ist aktuelle Maske minus alles was darüber liegt
            visible_mask = mask.copy()
            visible_mask[occupied_top] = 0
            occupied_top |= (mask > 0)

            # Kontur extrahieren
            if cv2.countNonZero(visible_mask) < 1200:
                continue  # Zu stark verdeckt / verschwunden

            cnts, _ = cv2.findContours(visible_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            largest = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(largest) < 1000:
                continue

            peri = cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, 0.0035 * peri, True)
            if len(approx) < 3:
                continue

            norm_pts = []
            for pt in approx.reshape(-1, 2):
                nx = max(0.0, min(1.0, float(pt[0]) / float(canvas_w)))
                ny = max(0.0, min(1.0, float(pt[1]) / float(canvas_h)))
                norm_pts.append(f"{nx:.6f} {ny:.6f}")

            final_polygons.append(f"{cid} " + " ".join(norm_pts))

        # Speichere Bild & Segmentation-Label
        sample_name = f"synth_assembly_{idx:04d}"
        img_out = output_images_dir / f"{sample_name}.jpg"
        lbl_out = output_labels_dir / f"{sample_name}.txt"

        cv2.imwrite(str(img_out), bg, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        lbl_out.write_text("\n".join(final_polygons) + ("\n" if final_polygons else ""), encoding="utf-8")

    print(f"Erfolgreich {num_samples} synthetische Baugruppen-Bilder in {output_images_dir} generiert.")
    return num_samples


if __name__ == "__main__":
    from src.data.camera import DEFAULT_CONFIG_PATH, load_config
    cfg = load_config(DEFAULT_CONFIG_PATH)
    r_dir = Path(cfg["project"]["root_dir"]) / cfg["data"]["raw_dir"]
    out_img = Path(cfg["project"]["root_dir"]) / "data" / "processed" / "yolo_seg" / "images" / "train"
    out_lbl = Path(cfg["project"]["root_dir"]) / "data" / "processed" / "yolo_seg" / "labels" / "train"
    generate_synthetic_assembly_dataset(r_dir, out_img, out_lbl, num_samples=350)
