"""Validierung und isolierte Speicherung gepaarter Baugruppen-Aufnahmen."""

import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import cv2
import numpy as np

from src.data.auto_labeler import CLASS_ID_TO_NAME, BrickCandidate, save_labeled_sample

VIEWS = ("top_down", "side")
VISIBILITY_STATES = {"visible", "partially_visible", "hidden"}
COLOR_NAMES = {
    "rot",
    "gelb",
    "blau",
    "gruen",
    "orange",
    "weiss",
    "grau",
    "schwarz",
}
MAX_ASSEMBLY_BRICKS = 12
MIN_ASSEMBLY_BRICKS = 1


def _validate_inventory(inventory: Any) -> Dict[str, Dict[str, Any]]:
    if (
        not isinstance(inventory, list)
        or len(inventory) < MIN_ASSEMBLY_BRICKS
        or len(inventory) > MAX_ASSEMBLY_BRICKS
    ):
        raise ValueError(
            f"Eine Baugruppe benötigt {MIN_ASSEMBLY_BRICKS} bis {MAX_ASSEMBLY_BRICKS} Bausteine."
        )

    by_id: Dict[str, Dict[str, Any]] = {}
    for item in inventory:
        if not isinstance(item, dict):
            raise ValueError("Ungültiger Baustein in der Stückliste.")
        brick_id = item.get("brick_id")
        class_id = item.get("class_id")
        color_name = item.get("color_name")
        if not isinstance(brick_id, str) or not re.fullmatch(r"B(?:[1-9]|1[0-2])", brick_id):
            raise ValueError(f"Baustein-IDs müssen zwischen B1 und B{MAX_ASSEMBLY_BRICKS} liegen.")
        if brick_id in by_id:
            raise ValueError(f"Baustein-ID {brick_id} ist doppelt.")
        if (
            isinstance(class_id, bool)
            or not isinstance(class_id, int)
            or class_id not in CLASS_ID_TO_NAME
        ):
            raise ValueError(f"Ungültige Klasse für Baustein {brick_id}.")
        if not isinstance(color_name, str) or color_name not in COLOR_NAMES:
            raise ValueError(f"Ungültige Farbe für Baustein {brick_id}.")
        normalized = {
            "brick_id": brick_id,
            "class_id": int(class_id),
            "class_name": CLASS_ID_TO_NAME[int(class_id)],
            "color_name": color_name,
        }
        by_id[brick_id] = normalized
    return by_id


def _validate_box(
    box: Any, brick_by_id: Mapping[str, Dict[str, Any]], frame: np.ndarray
) -> Tuple[Dict[str, Any], Tuple[int, int, int, int]]:
    if not isinstance(box, dict):
        raise ValueError("Ungültige Bounding Box.")
    brick_id = box.get("brick_id")
    if not isinstance(brick_id, str) or brick_id not in brick_by_id:
        raise ValueError(f"Unbekannte Baustein-ID in Bounding Box: {brick_id!r}.")

    height, width = frame.shape[:2]
    coords = []
    for key in ("x1", "y1", "x2", "y2"):
        value = box.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Ungültige Bounding-Box-Koordinate {key}.")
        if not math.isfinite(float(value)):
            raise ValueError(f"Ungültige Bounding-Box-Koordinate {key}.")
        coords.append(int(round(value)))

    x1, y1, x2, y2 = coords
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        raise ValueError(f"Bounding Box für {brick_id} liegt außerhalb des Bildes.")
    if x2 - x1 < 4 or y2 - y1 < 4:
        raise ValueError(f"Bounding Box für {brick_id} ist zu klein.")

    return {"brick_id": brick_id}, (x1, y1, x2, y2)


def _make_candidate(
    brick: Mapping[str, Any], bbox: Tuple[int, int, int, int], frame: np.ndarray
) -> BrickCandidate:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    box_width = float(x2 - x1)
    box_height = float(y2 - y1)
    return BrickCandidate(
        class_id=int(brick["class_id"]),
        class_name=str(brick["class_name"]),
        confidence=1.0,
        bbox_xyxy=bbox,
        yolo_xywhn=(
            round(((x1 + x2) / 2.0) / width, 6),
            round(((y1 + y2) / 2.0) / height, 6),
            round(box_width / width, 6),
            round(box_height / height, 6),
        ),
        aspect_ratio=round(
            max(box_width, box_height) / max(1.0, min(box_width, box_height)), 3
        ),
        contour_area=round(box_width * box_height, 1),
        solidity=0.95,
        extent=0.90,
        rotation_deg=0.0,
        color_name=str(brick["color_name"]),
    )


def _validate_view(
    view_name: str,
    view_data: Any,
    frame: np.ndarray,
    brick_by_id: Mapping[str, Dict[str, Any]],
) -> Tuple[List[BrickCandidate], Dict[str, str], List[Dict[str, Any]]]:
    if not isinstance(view_data, dict):
        raise ValueError(f"Ungültige Daten für Ansicht {view_name}.")
    visibility = view_data.get("visibility")
    boxes = view_data.get("bricks")
    expected_ids = set(brick_by_id)
    if not isinstance(visibility, dict) or set(visibility) != expected_ids:
        raise ValueError(f"Sichtbarkeit für Ansicht {view_name} ist unvollständig.")
    if not isinstance(boxes, list):
        raise ValueError(f"Bounding Boxes für Ansicht {view_name} fehlen.")

    normalized_visibility: Dict[str, str] = {}
    for brick_id, state in visibility.items():
        if not isinstance(state, str) or state not in VISIBILITY_STATES:
            raise ValueError(f"Ungültiger Sichtbarkeitsstatus für {brick_id}.")
        normalized_visibility[brick_id] = state

    candidates: List[BrickCandidate] = []
    labeled_bricks: List[Dict[str, Any]] = []
    seen_ids = set()
    for box in boxes:
        normalized_box, bbox = _validate_box(box, brick_by_id, frame)
        brick_id = normalized_box["brick_id"]
        if brick_id in seen_ids:
            raise ValueError(f"Baustein {brick_id} hat in {view_name} mehr als eine Box.")
        if normalized_visibility[brick_id] == "hidden":
            raise ValueError(f"Verdeckter Baustein {brick_id} darf keine Box haben.")
        seen_ids.add(brick_id)
        candidate = _make_candidate(brick_by_id[brick_id], bbox, frame)
        candidates.append(candidate)
        labeled_bricks.append(
            {
                **brick_by_id[brick_id],
                "bbox_xyxy": list(bbox),
                "visibility": normalized_visibility[brick_id],
            }
        )

    for brick_id, state in normalized_visibility.items():
        if state != "hidden" and brick_id not in seen_ids:
            raise ValueError(
                f"{brick_id} ist in {view_name} als sichtbar markiert, hat aber keine Box."
            )

    return candidates, normalized_visibility, labeled_bricks


def count_assembly_scenes(dataset_dir: Path) -> int:
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        return 0
    return sum(
        1
        for scene_dir in dataset_dir.iterdir()
        if scene_dir.is_dir() and (scene_dir / "scene.json").is_file()
    )


def list_assembly_scenes(dataset_dir: Path) -> List[str]:
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        return []
    return sorted(
        scene_dir.name
        for scene_dir in dataset_dir.iterdir()
        if scene_dir.is_dir()
        and re.fullmatch(r"s\d{8}_\d{6}_\d{3}", scene_dir.name)
        and (scene_dir / "scene.json").is_file()
    )


def load_assembly_pair(
    dataset_dir: Path, scene_id: str
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    if not isinstance(scene_id, str) or not re.fullmatch(
        r"s\d{8}_\d{6}_\d{3}", scene_id
    ):
        raise ValueError("Ungültige Szenen-ID.")

    scene_dir = Path(dataset_dir) / scene_id
    manifest_path = scene_dir / "scene.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Gespeicherte Szene nicht gefunden: {scene_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Ungültiges Szenenmanifest.")
    if manifest.get("scene_id") != scene_id:
        raise ValueError("Szenen-ID im Manifest stimmt nicht mit dem Ordner überein.")

    frames: Dict[str, np.ndarray] = {}
    views = manifest.get("views")
    if not isinstance(views, dict) or set(views) != set(VIEWS):
        raise ValueError("Manifest benötigt Drauf- und Seitenansicht.")
    for view_name in VIEWS:
        if not isinstance(views[view_name], dict):
            raise ValueError(f"Ungültige Metadaten für Ansicht {view_name}.")
        image_name = views[view_name].get("image")
        if not isinstance(image_name, str) or Path(image_name).name != image_name:
            raise ValueError(f"Ungültiger Bildpfad für Ansicht {view_name}.")
        image_path = scene_dir / image_name
        if not image_path.is_file():
            raise FileNotFoundError(f"Bilddatei fehlt: {image_name}")
        frame = cv2.imread(str(image_path))
        if frame is None or frame.size == 0:
            raise ValueError(f"Bilddatei kann nicht gelesen werden: {image_name}")
        frames[view_name] = frame
    return frames, manifest


def save_assembly_pair(
    dataset_dir: Path,
    scene_id: str,
    frames: Mapping[str, np.ndarray],
    inventory: Any,
    views: Any,
) -> Dict[str, Any]:
    """Validiert und speichert zwei Ansichten samt gemeinsamer Stückliste atomar."""
    if not isinstance(scene_id, str) or not re.fullmatch(
        r"s\d{8}_\d{6}_\d{3}", scene_id
    ):
        raise ValueError("Ungültige Szenen-ID.")
    if not isinstance(frames, Mapping) or set(frames) != set(VIEWS):
        raise ValueError("Es werden Drauf- und Seitenansicht benötigt.")
    if not isinstance(views, dict) or set(views) != set(VIEWS):
        raise ValueError("Labels für Drauf- und Seitenansicht werden benötigt.")

    brick_by_id = _validate_inventory(inventory)
    validated_views: Dict[str, Tuple[List[BrickCandidate], Dict[str, str], List[Dict[str, Any]]]] = {}
    for view_name in VIEWS:
        frame = frames[view_name]
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.size == 0
        ):
            raise ValueError(f"Ungültiges Kamerabild für Ansicht {view_name}.")
        validated_views[view_name] = _validate_view(
            view_name, views[view_name], frame, brick_by_id
        )

    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    final_dir = dataset_dir / scene_id
    if final_dir.exists():
        raise FileExistsError(f"Aufnahme existiert bereits: {scene_id}")
    staging_root = dataset_dir / ".staging"
    staging_root.mkdir(exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f"{scene_id}-", dir=staging_root))

    try:
        view_manifest: Dict[str, Dict[str, Any]] = {}
        for view_name in VIEWS:
            candidates, visibility, labeled_bricks = validated_views[view_name]
            image_path, label_path, metadata_path = save_labeled_sample(
                bgr_image=frames[view_name],
                candidates=candidates,
                output_dir=staging_dir,
                scene_id=scene_id,
                capture_mode=f"assembly_{view_name}",
                lighting_condition="standard_ringlight",
                camera_view=view_name,
            )

            image_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            image_metadata["bricks"] = labeled_bricks
            image_metadata["visibility"] = visibility
            metadata_path.write_text(
                json.dumps(image_metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            view_manifest[view_name] = {
                "image": image_path.name,
                "label": label_path.name,
                "visibility": visibility,
                "bricks": labeled_bricks,
            }

        scene_metadata = {
            "scene_id": scene_id,
            "capture_mode": "assembly_scene",
            "inventory": list(brick_by_id.values()),
            "views": view_manifest,
        }
        (staging_dir / "scene.json").write_text(
            json.dumps(scene_metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        staging_dir.rename(final_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    return {
        "scene_id": scene_id,
        "scene_dir": str(final_dir),
        "scene_count": count_assembly_scenes(dataset_dir),
    }


def update_assembly_pair(
    dataset_dir: Path,
    scene_id: str,
    inventory: Any,
    views: Any,
) -> Dict[str, Any]:
    """Validiert geänderte Labels und tauscht eine gespeicherte Szene atomar aus."""
    frames, scene_metadata = load_assembly_pair(dataset_dir, scene_id)
    if not isinstance(views, dict) or set(views) != set(VIEWS):
        raise ValueError("Labels für Drauf- und Seitenansicht werden benötigt.")

    brick_by_id = _validate_inventory(inventory)
    validated_views: Dict[
        str, Tuple[List[BrickCandidate], Dict[str, str], List[Dict[str, Any]]]
    ] = {}
    for view_name in VIEWS:
        validated_views[view_name] = _validate_view(
            view_name, views[view_name], frames[view_name], brick_by_id
        )

    dataset_dir = Path(dataset_dir)
    scene_dir = dataset_dir / scene_id
    staging_root = dataset_dir / ".staging"
    staging_root.mkdir(exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f"{scene_id}-review-", dir=staging_root))
    backup_root = Path(tempfile.mkdtemp(prefix=f"{scene_id}-backup-", dir=staging_root))
    backup_dir = backup_root / "scene"

    try:
        staging_dir.rmdir()
        shutil.copytree(scene_dir, staging_dir)
        view_manifest: Dict[str, Dict[str, Any]] = {}
        for view_name in VIEWS:
            candidates, visibility, labeled_bricks = validated_views[view_name]
            old_view = scene_metadata["views"][view_name]
            image_name = old_view["image"]
            original_image = scene_dir / image_name
            image_path, _, metadata_path = save_labeled_sample(
                bgr_image=frames[view_name],
                candidates=candidates,
                output_dir=staging_dir,
                scene_id=scene_id,
                capture_mode=f"assembly_{view_name}",
                lighting_condition="standard_ringlight",
                camera_view=view_name,
            )
            shutil.copy2(original_image, staging_dir / image_path.name)

            old_metadata_path = scene_dir / Path(image_name).with_suffix(".json").name
            old_image_metadata = json.loads(
                old_metadata_path.read_text(encoding="utf-8")
            )
            image_metadata = {
                **old_image_metadata,
                **json.loads(metadata_path.read_text(encoding="utf-8")),
            }
            image_metadata["image_stats"] = old_image_metadata.get("image_stats", {})
            image_metadata["bricks"] = labeled_bricks
            image_metadata["visibility"] = visibility
            metadata_path.write_text(
                json.dumps(image_metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            view_manifest[view_name] = {
                **old_view,
                "image": image_path.name,
                "label": image_path.with_suffix(".txt").name,
                "visibility": visibility,
                "bricks": labeled_bricks,
            }

        updated_manifest = {
            **scene_metadata,
            "inventory": list(brick_by_id.values()),
            "views": view_manifest,
        }
        (staging_dir / "scene.json").write_text(
            json.dumps(updated_manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        scene_dir.rename(backup_dir)
        try:
            staging_dir.rename(scene_dir)
        except OSError:
            backup_dir.rename(scene_dir)
            raise
        shutil.rmtree(backup_root)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        if backup_root.exists() and not backup_dir.exists():
            shutil.rmtree(backup_root)

    return {
        "scene_id": scene_id,
        "scene_count": count_assembly_scenes(dataset_dir),
    }
