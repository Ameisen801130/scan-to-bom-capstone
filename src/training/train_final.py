"""Train sequential Top/Side FINAL candidate YOLOv8n models with Early Stopping.

Never evaluates or uses the TEST split. Never modifies models/production/ or models/pilot/.
"""

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import mlflow
import pandas as pd
import torch
import yaml

from src.models.torchvision_nms_patch import apply_torchvision_nms_patch
from src.training.plot_learning_curves import plot_learning_curves
from ultralytics import YOLO


def train_one(view_name: str, root: Path) -> dict:
    apply_torchvision_nms_patch()
    dataset_yaml = root / "data" / "processed_final" / view_name / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Missing dataset.yaml: {dataset_yaml}")

    candidate_dir = root / "models" / "candidate"
    candidate_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((root / "configs" / "config.yaml").read_text(encoding="utf-8"))
    aug = cfg["training"]["augmentation"]
    weights = root / "models" / "yolov8n.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)

    train_images_count = len(
        list((root / "data" / "processed_final" / view_name / "images" / "train").glob("*.jpg"))
    )

    mlflow.set_tracking_uri((root / "mlruns").resolve().as_uri())
    mlflow.set_experiment("STB_Final")

    run_name = f"final_{view_name}"
    started = time.perf_counter()
    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.log_params(
            {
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
                "mosaic": 0.5,
                "erasing": 0.0,
                "train_images": train_images_count,
            }
        )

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
            name=run_name,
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

        target_pt = candidate_dir / f"{view_name}_best.pt"
        shutil.copy2(best_pt, target_pt)

        # Evaluate best checkpoint on VAL only (never test)
        best_model = YOLO(str(target_pt))
        val_metrics = best_model.val(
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

        results_csv = actual_run_dir / "results.csv"
        epochs_completed = 100
        best_epoch = 100
        curve_info = {}
        if results_csv.is_file():
            results = pd.read_csv(results_csv)
            epochs_completed = len(results)
            map_col = next(
                (col for col in results.columns if "mAP50-95" in str(col)),
                None,
            )
            if map_col is None:
                raise RuntimeError("results.csv has no mAP50-95 column")
            best_epoch = int(results[map_col].astype(float).idxmax()) + 1

            curve_path = root / "reports" / "figures" / f"final_{view_name}_learning_curves.png"
            curve_info = plot_learning_curves(
                results_csv=results_csv,
                view_name=f"FINAL {view_name.upper()}",
                image_count=train_images_count,
                output_path=curve_path,
            )
            mlflow.log_artifact(str(results_csv))
            if curve_path.is_file():
                mlflow.log_artifact(str(curve_path))

        mlflow.log_metrics(
            {
                "val_precision": precision,
                "val_recall": recall,
                "val_map50": map50,
                "val_map50_95": map50_95,
                "training_duration_seconds": duration,
                "stopped_epoch": epochs_completed,
                "best_epoch": best_epoch,
            }
        )

        summary = {
            "view": view_name,
            "run_dir": str(actual_run_dir),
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
            "curve_assessment": curve_info,
            "test_split_used": False,
            "mlflow_experiment": "STB_Final",
            "mlflow_run_id": active_run.info.run_id,
        }
        summary_path = root / "reports" / f"final_{view_name}_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )

    del model, best_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=("top", "side", "both"), default="both")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    views = ("top", "side") if args.view == "both" else (args.view,)
    out = {}
    for v in views:
        print(f"=== Starte FINAL Training: {v} ===", flush=True)
        out[v] = train_one(v, root)
        print(json.dumps({v: out[v]}, indent=2), flush=True)
    print("=== FINAL Training abgeschlossen ===", flush=True)


if __name__ == "__main__":
    main()
