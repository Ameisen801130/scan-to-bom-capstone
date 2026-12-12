"""Train sequential top/side YOLO PILOT models; never evaluates the TEST split."""

import json
import shutil
import time
from pathlib import Path

import mlflow
import torch
import yaml

from src.models.torchvision_nms_patch import apply_torchvision_nms_patch
from ultralytics import YOLO


def train_one(view_name: str, root: Path) -> dict:
    apply_torchvision_nms_patch()
    dataset_yaml = root / "data" / "processed_pilot" / view_name / "dataset.yaml"
    run_dir = root / "logs" / "yolo_runs" / f"pilot_{view_name}"
    pilot_dir = root / "models" / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((root / "configs" / "config.yaml").read_text(encoding="utf-8"))
    aug = cfg["training"]["augmentation"]
    weights = root / "models" / "yolov8n.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)

    mlflow.set_tracking_uri((root / "mlruns").resolve().as_uri())
    mlflow.set_experiment("STB_Pilot")

    started = time.perf_counter()
    with mlflow.start_run(run_name=f"pilot_{view_name}") as active_run:
        mlflow.log_params({
            "view": view_name,
            "pretrained_weights": str(weights),
            "epochs": 100,
            "patience": 20,
            "imgsz": 640,
            "batch": 4,
            "workers": 0,
            "seed": 42,
            "deterministic": True,
            "hsv_h": float(aug["hsv_h"]),
            "hsv_s": float(aug["hsv_s"]),
            "hsv_v": float(aug["hsv_v"]),
            "degrees": float(aug["degrees"]),
            "flipud": float(aug["flipud"]),
            "fliplr": float(aug["fliplr"]),
        })

        model = YOLO(str(weights))
        model.train(
            data=str(dataset_yaml),
            epochs=100,
            patience=20,
            imgsz=640,
            batch=4,
            workers=0,
            seed=42,
            deterministic=True,
            device=0 if torch.cuda.is_available() else "cpu",
            project=str(root / "logs" / "yolo_runs"),
            name=f"pilot_{view_name}",
            exist_ok=False,
            hsv_h=float(aug["hsv_h"]),
            hsv_s=float(aug["hsv_s"]),
            hsv_v=float(aug["hsv_v"]),
            degrees=float(aug["degrees"]),
            flipud=float(aug["flipud"]),
            fliplr=float(aug["fliplr"]),
            mosaic=0.5,
            erasing=0.0,
            amp=False,
            plots=True,
            verbose=True,
        )

        duration = time.perf_counter() - started
        actual_run_dir = Path(model.trainer.save_dir)
        best_pt = actual_run_dir / "weights" / "best.pt"
        if not best_pt.is_file():
            raise RuntimeError(f"Missing best.pt in {actual_run_dir}")

        target_pt = pilot_dir / f"{view_name}_best.pt"
        shutil.copy2(best_pt, target_pt)

        val_metrics = model.val(
            data=str(dataset_yaml),
            split="val",
            imgsz=640,
            batch=4,
            workers=0,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )
        precision = float(val_metrics.box.mp)
        recall = float(val_metrics.box.mr)
        map50 = float(val_metrics.box.map50)
        map50_95 = float(val_metrics.box.map)
        mlflow.log_metrics({
            "val_precision": precision,
            "val_recall": recall,
            "val_map50": map50,
            "val_map50_95": map50_95,
            "training_duration_seconds": duration,
        })
        mlflow.log_artifact(str(actual_run_dir / "results.csv"))

        results_csv = actual_run_dir / "results.csv"
        epochs_completed = 100
        best_epoch = 100
        if results_csv.is_file():
            import pandas as pd
            results = pd.read_csv(results_csv)
            epochs_completed = len(results)
            map_col = next(
                (
                    column
                    for column in results.columns
                    if "mAP50-95" in str(column)
                ),
                None,
            )
            if map_col is None:
                raise RuntimeError("results.csv has no mAP50-95 column")
            best_epoch = int(results[map_col].astype(float).idxmax()) + 1

        summary = {
            "view": view_name,
            "started_weight": str(weights),
            "target_weight": str(target_pt),
            "epochs_requested": 100,
            "epochs_completed": epochs_completed,
            "patience": 20,
            "best_epoch": best_epoch,
            "training_duration_seconds": round(duration, 2),
            "seconds_per_epoch": round(duration / max(1, epochs_completed), 2),
            "val_precision": precision,
            "val_recall": recall,
            "val_map50": map50,
            "val_map50_95": map50_95,
            "test_split_used": False,
            "mlflow_run_id": active_run.info.run_id,
        }
        mlflow.log_metric("stopped_epoch", epochs_completed)
        mlflow.log_metric("best_epoch", best_epoch)
        summary_path = root / "reports" / f"pilot_{view_name}_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    print(json.dumps({"side": train_one("side", root)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
