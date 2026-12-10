"""Data-Leakage-freier Train/Val/Test-Split und Crop-Extraktion (Baustein 1).

Dieses Modul teilt die validierten Rohdaten aus `data/raw` nach eindeutigen
`scene_id`-Gruppen deterministisch (mit festem Seed 42 aus `configs/config.yaml`)
in `train` (70 %), `val` (15 %) und `test` (15 %) auf.

Warum Group-Split nach `scene_id`?
Wenn von derselben physischen Steine-Anordnung zwei Fotos kurz hintereinander
gemacht wurden, verhindert die Gruppierung nach `scene_id`, dass fast identische
Bilder gleichzeitig in Training und Test landen (0 % Data Leakage!).

Zusätzlich erzeugt das Skript:
1. Die YOLO-Ordnerstruktur unter `data/processed/yolo/` inkl. `dataset.yaml`.
2. Ausgeschnittene Einzelstein-Crops unter `data/processed/crops/` für das
   Training eines Klassifikators (CNN/ResNet-18) und für Grad-CAM (Baustein 5).
3. Einen nachvollziehbaren Split-Report (`reports/split_manifest.json`).
"""

import json
from pathlib import Path
import random
import shutil
from typing import Any, Dict, List, Optional, Set

import cv2
import yaml

from src.data.camera import DEFAULT_CONFIG_PATH, load_config
from src.data.validate import CLASS_NAMES, parse_yolo_label_file


def extract_scene_id(image_path: Path) -> str:
    """Liest die `scene_id` aus der zugehörigen `.json`-Metadatendatei oder dem Dateinamen."""
    meta_path = image_path.with_suffix(".json")
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "scene_id" in meta and meta["scene_id"]:
                return str(meta["scene_id"])
        except Exception:
            pass
    return image_path.stem


def split_dataset_leakage_free(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Teilt den Datensatz nach `scene_id` in Train/Val/Test und erzeugt YOLO- & Crop-Daten."""
    cfg = load_config(config_path or DEFAULT_CONFIG_PATH)
    root_dir = Path(cfg["project"]["root_dir"])
    seed = int(cfg["project"]["random_seed"])

    raw_dir = Path(raw_dir) if raw_dir is not None else root_dir / cfg["data"]["raw_dir"]
    processed_dir = (
        Path(processed_dir)
        if processed_dir is not None
        else root_dir / cfg["data"]["processed_dir"]
    )
    manifest_path = (
        Path(manifest_path)
        if manifest_path is not None
        else root_dir / "reports" / "split_manifest.json"
    )

    train_ratio = float(cfg["data"]["train_ratio"])
    val_ratio = float(cfg["data"]["val_ratio"])

    # Gruppiere alle gültigen Bilder nach ihrer eindeutigen scene_id und ihrem Aufnahmetyp
    # (Stratifizierung nach single_2x2, single_4x2, single_6x1, mixed_scene, background),
    # damit in Train (70%), Val (15%) und Test (15%) jede Steinklasse und gemischte Szenen
    # exakt proportional vertreten sind!
    scene_to_images: Dict[str, List[Path]] = {}
    stratum_to_scenes: Dict[str, List[str]] = {}
    for img_path in sorted(raw_dir.glob("*.jpg")):
        lbl_path = img_path.with_suffix(".txt")
        if not lbl_path.exists():
            continue
        _, errors = parse_yolo_label_file(lbl_path)
        if errors:
            continue
        s_id = extract_scene_id(img_path)
        scene_to_images.setdefault(s_id, []).append(img_path)
        prefix = img_path.stem.split("_s20")[0]
        if s_id not in stratum_to_scenes.get(prefix, []):
            stratum_to_scenes.setdefault(prefix, []).append(s_id)

    rng = random.Random(seed)
    train_scenes: Set[str] = set()
    val_scenes: Set[str] = set()
    test_scenes: Set[str] = set()

    for prefix in sorted(stratum_to_scenes.keys()):
        s_list = sorted(stratum_to_scenes[prefix])
        rng.shuffle(s_list)
        k = len(s_list)
        if k >= 3:
            kt = max(1, int(round(k * train_ratio)))
            kv = max(1, int(round(k * val_ratio)))
            if kt + kv >= k:
                kt = max(1, k - 2)
                kv = 1
        elif k == 2:
            kt, kv = 1, 1
        else:
            kt, kv = k, 0

        train_scenes.update(s_list[:kt])
        val_scenes.update(s_list[kt : kt + kv])
        test_scenes.update(s_list[kt + kv :])

    n_scenes = len(scene_to_images)

    # Strikte Prüfung auf 0 % Data Leakage zwischen den Splits
    assert train_scenes.isdisjoint(val_scenes), "Data Leakage zwischen Train und Val!"
    assert train_scenes.isdisjoint(test_scenes), "Data Leakage zwischen Train und Test!"
    assert val_scenes.isdisjoint(test_scenes), "Data Leakage zwischen Val und Test!"

    split_assignment: Dict[str, Set[str]] = {
        "train": train_scenes,
        "val": val_scenes,
        "test": test_scenes,
    }

    yolo_root = processed_dir / "yolo"
    crops_root = processed_dir / "crops"
    if processed_dir.exists():
        shutil.rmtree(processed_dir)

    split_stats: Dict[str, Dict[str, Any]] = {}
    for split_name, assigned_scenes in split_assignment.items():
        img_out_dir = yolo_root / "images" / split_name
        lbl_out_dir = yolo_root / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        cls_counter = {name: 0 for name in CLASS_NAMES.values()}
        num_imgs = 0
        num_crops = 0

        for s_id in sorted(assigned_scenes):
            for img_path in scene_to_images[s_id]:
                lbl_path = img_path.with_suffix(".txt")
                shutil.copy2(img_path, img_out_dir / img_path.name)
                shutil.copy2(lbl_path, lbl_out_dir / lbl_path.name)
                num_imgs += 1

                boxes, _ = parse_yolo_label_file(lbl_path)
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    continue
                img_h, img_w = bgr.shape[:2]

                for box_idx, (cls_id, cx, cy, bw, bh) in enumerate(boxes):
                    cls_name = CLASS_NAMES[cls_id]
                    cls_counter[cls_name] += 1

                    # Schneide Einzelstein-Crop für CNN/ResNet-18 & Grad-CAM aus
                    x1 = max(0, int((cx - bw / 2.0) * img_w))
                    y1 = max(0, int((cy - bh / 2.0) * img_h))
                    x2 = min(img_w, int((cx + bw / 2.0) * img_w))
                    y2 = min(img_h, int((cy + bh / 2.0) * img_h))
                    crop = bgr[y1:y2, x1:x2]
                    if crop.size > 0:
                        cls_key = cfg["classes"][cls_id]["key"]
                        crop_dir = crops_root / split_name / cls_key
                        crop_dir.mkdir(parents=True, exist_ok=True)
                        crop_file = crop_dir / f"{img_path.stem}_b{box_idx}.jpg"
                        cv2.imwrite(str(crop_file), crop)
                        num_crops += 1

        split_stats[split_name] = {
            "num_scenes": len(assigned_scenes),
            "num_images": num_imgs,
            "num_crops": num_crops,
            "class_counts": cls_counter,
            "scene_ids": sorted(assigned_scenes),
        }

    # Erzeuge Ultralytics YOLO dataset.yaml
    yolo_yaml = {
        "path": str(yolo_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "LEGO 2x2",
            1: "LEGO 4x2",
            2: "LEGO 6x1",
        },
    }
    (yolo_root / "dataset.yaml").write_text(
        yaml.safe_dump(yolo_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    manifest = {
        "random_seed": seed,
        "total_scenes": n_scenes,
        "leakage_check_passed": True,
        "yolo_dataset_yaml": str(yolo_root / "dataset.yaml"),
        "splits": split_stats,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    result = split_dataset_leakage_free()
    print(json.dumps(result, indent=2, ensure_ascii=False))

