"""Datenvalidierung und Qualitätsprüfung für Baustein 1 (Daten-Engineering).

Prüft alle aufgenommenen Rohdaten in `data/raw` auf:
1. Lesbarkeit und korrekte Auflösung der Bilddateien (`.jpg`).
2. Vorhandensein und Format-Integrität der zugehörigen YOLO-Labeldateien (`.txt`).
3. Gültige Klassen-IDs (`0: LEGO 2x2`, `1: LEGO 4x2`, `2: LEGO 6x1`) und normierte
   Bounding-Box-Koordinaten im Intervall `(0, 1]`.
4. Klassenverteilung (Class Imbalance Ratio) und Farb-Diversität pro Klasse.
5. Erzeugt den strukturierten Qualitätsbericht `reports/data_quality_report.json`.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from src.data.camera import DEFAULT_CONFIG_PATH, load_config

VALID_CLASS_IDS = {0, 1, 2}
CLASS_NAMES = {0: "LEGO 2x2", 1: "LEGO 4x2", 2: "LEGO 6x1"}


def parse_yolo_label_file(label_path: Path) -> Tuple[List[Tuple[int, float, float, float, float]], List[str]]:
    """Liest und validiert eine einzelne YOLO-Labeldatei (`.txt`).

    Args:
        label_path: Pfad zur `.txt`-Datei.

    Returns:
        Tupel aus `(valid_boxes, error_messages)`. Jede gültige Box hat das Format
        `(class_id, cx, cy, w, h)`.
    """
    boxes: List[Tuple[int, float, float, float, float]] = []
    errors: List[str] = []

    if not label_path.exists():
        errors.append(f"Labeldatei fehlt: {label_path.name}")
        return boxes, errors

    content = label_path.read_text(encoding="utf-8").strip()
    if not content:
        # Leere Datei ist gültig für Background-Only-Aufnahmen (0 Steine)
        return boxes, errors

    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        parts = raw_line.strip().split()
        if len(parts) != 5:
            errors.append(
                f"{label_path.name}:{line_no} Ungültige Spaltenanzahl ({len(parts)} statt 5)"
            )
            continue

        try:
            cls_id = int(parts[0])
            cx, cy, bw, bh = (
                float(parts[1]),
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
            )
        except ValueError:
            errors.append(f"{label_path.name}:{line_no} Nicht-numerische Werte")
            continue

        if cls_id not in VALID_CLASS_IDS:
            errors.append(f"{label_path.name}:{line_no} Ungültige Klassen-ID {cls_id}")
            continue

        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            errors.append(
                f"{label_path.name}:{line_no} Koordinaten außerhalb [0, 1]: "
                f"({cx}, {cy}, {bw}, {bh})"
            )
            continue

        boxes.append((cls_id, cx, cy, bw, bh))

    return boxes, errors


def validate_raw_dataset(
    raw_dir: Optional[Path] = None,
    report_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Führt eine vollständige Qualitäts- und Imbalance-Prüfung über `data/raw` durch."""
    cfg = load_config(config_path or DEFAULT_CONFIG_PATH)
    root_dir = Path(cfg["project"]["root_dir"])
    raw_dir = Path(raw_dir) if raw_dir is not None else root_dir / cfg["data"]["raw_dir"]
    report_path = (
        Path(report_path)
        if report_path is not None
        else root_dir / "reports" / "data_quality_report.json"
    )

    image_paths = sorted(raw_dir.glob("*.jpg"))
    class_counts: Dict[str, int] = {name: 0 for name in CLASS_NAMES.values()}
    color_distribution_by_class: Dict[str, Dict[str, int]] = {
        name: {} for name in CLASS_NAMES.values()
    }
    errors: List[str] = []
    valid_images = 0
    background_images = 0
    total_instances = 0
    scene_ids = set()

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            errors.append(f"Korrupte oder nicht lesbare Bilddatei: {img_path.name}")
            continue

        lbl_path = img_path.with_suffix(".txt")
        meta_path = img_path.with_suffix(".json")

        boxes, lbl_errors = parse_yolo_label_file(lbl_path)
        if lbl_errors:
            errors.extend(lbl_errors)
            continue

        valid_images += 1
        if len(boxes) == 0:
            background_images += 1

        for cls_id, _, _, _, _ in boxes:
            cls_name = CLASS_NAMES[cls_id]
            class_counts[cls_name] += 1
            total_instances += 1

        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                scene_ids.add(str(meta.get("scene_id", img_path.stem)))
                for brick in meta.get("bricks", []):
                    c_name = CLASS_NAMES.get(int(brick.get("class_id", -1)))
                    col = str(brick.get("color_name", "unbekannt"))
                    if c_name:
                        color_distribution_by_class[c_name][col] = (
                            color_distribution_by_class[c_name].get(col, 0) + 1
                        )
            except Exception:
                scene_ids.add(img_path.stem)
        else:
            scene_ids.add(img_path.stem)

    counts_nonzero = [c for c in class_counts.values() if c > 0]
    if counts_nonzero and len(counts_nonzero) == len(CLASS_NAMES):
        imbalance_ratio = round(max(counts_nonzero) / max(1, min(counts_nonzero)), 3)
    else:
        imbalance_ratio = 0.0

    report: Dict[str, Any] = {
        "raw_directory": str(raw_dir),
        "total_images_found": len(image_paths),
        "valid_images": valid_images,
        "background_only_images": background_images,
        "unique_scenes": len(scene_ids),
        "total_brick_instances": total_instances,
        "class_counts": class_counts,
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "is_balanced": 0.0 < imbalance_ratio <= 2.0,
        "color_distribution_by_class": color_distribution_by_class,
        "num_errors": len(errors),
        "errors": errors,
        "passed": len(errors) == 0,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    result = validate_raw_dataset()
    print(json.dumps(result, indent=2, ensure_ascii=False))

