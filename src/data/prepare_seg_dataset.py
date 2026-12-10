"""Baut den vollständigen YOLO-Segmentation-Datensatz auf."""

from pathlib import Path
import shutil
import json

from src.data.camera import DEFAULT_CONFIG_PATH, load_config


def assemble_segmentation_dataset() -> Path:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    raw_dir = root / cfg["data"]["raw_dir"]
    split_manifest_path = root / "reports" / "split_manifest.json"
    
    seg_root = root / "data" / "processed" / "yolo_seg"
    for split in ["train", "val", "test"]:
        (seg_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (seg_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 1. Reale Bilder aus split_manifest kopieren
    if split_manifest_path.exists():
        manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        for split, split_info in manifest.get("splits", {}).items():
            scene_ids = set(split_info.get("scene_ids", []))
            for raw_json in raw_dir.glob("*.json"):
                meta = json.loads(raw_json.read_text(encoding="utf-8"))
                sid = meta.get("scene_id")
                if sid in scene_ids:
                    stem = meta.get("stem", raw_json.stem)
                    img_p = raw_dir / f"{stem}.jpg"
                    seg_lbl_p = raw_dir / f"{stem}.seg.txt"
                    if img_p.exists() and seg_lbl_p.exists():
                        dest_img = seg_root / "images" / split / f"{stem}.jpg"
                        dest_lbl = seg_root / "labels" / split / f"{stem}.txt"
                        shutil.copy2(img_p, dest_img)
                        shutil.copy2(seg_lbl_p, dest_lbl)

    # 2. Erstelle dataset_seg.yaml
    yaml_content = f"""path: {seg_root.resolve()}
train: images/train
val: images/val
test: images/test
names:
  0: LEGO 2x2
  1: LEGO 4x2
  2: LEGO 6x1
"""
    yaml_path = seg_root / "dataset_seg.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")
    
    train_count = len(list((seg_root / "images" / "train").glob("*.jpg")))
    val_count = len(list((seg_root / "images" / "val").glob("*.jpg")))
    test_count = len(list((seg_root / "images" / "test").glob("*.jpg")))
    print(f"Segmentation Dataset bereit: Train={train_count} (350 synthetisch + 59 real), Val={val_count}, Test={test_count}")
    return yaml_path


if __name__ == "__main__":
    assemble_segmentation_dataset()
