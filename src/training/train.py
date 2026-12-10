"""Vollständige Trainings-, Evaluations- und MLflow-Pipeline für Baustein 2.

Dieses Skript führt reproduzierbar drei Modellexperimente durch und protokolliert
alle Hyperparameter, Metriken und Modellartefakte zentral in MLflow:
1. Run 1 (`baseline_geometry_rf`):
   Klassische OpenCV-Vordergrundsegmentierung + 5 rotationsinvariante Geometrie-Features
   + Scikit-Learn RandomForestClassifier.
2. Run 2 (`two_stage_crop_cnn`):
   OpenCV-Vordergrundsegmentierung + farbinvariantes `LegoGeometryCNN` auf
   quadratisch letterboxten Einzelstein-Crops (liefert zudem die Gewichte für Grad-CAM!).
3. Run 3 (`yolov8n_end_to_end`):
   Transfer Learning mit `YOLOv8n` auf der NVIDIA Orin GPU (`CUDA`) mit starker
   Farbton-Augmentierung (`hsv_h=0.5`), damit das Modell nach der Geometrie
   klassifiziert. Exportiert `models/production/best.pt` und `models/production/best.onnx`.

Zusätzlich wird die Vergleichstabelle `reports/model_comparison.json` sowie die
Visualisierung `reports/figures/model_comparison.png` erzeugt.
"""

import gc
import json
from pathlib import Path
import shutil
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import src.models.torchvision_nms_patch  # noqa: F401
from ultralytics import YOLO, settings as yolo_settings

from src.data.camera import DEFAULT_CONFIG_PATH, load_config
from src.models.baseline import GeometricBaselineDetector
from src.models.crop_cnn import TwoStageCropCNNDetector, train_crop_cnn
from src.models.detector import YOLOv8Detector
from src.training.metrics import evaluate_detector_on_split


def _log_eval_metrics_to_mlflow(prefix: str, eval_res: Dict[str, Any]) -> None:
    """Schreibt alle Gesamt- und Klassenmetriken sauber nach MLflow."""
    mlflow.log_metrics(
        {
            f"{prefix}_precision": eval_res["precision"],
            f"{prefix}_recall": eval_res["recall"],
            f"{prefix}_f1_score": eval_res["f1_score"],
            f"{prefix}_mean_iou": eval_res["mean_iou"],
            f"{prefix}_exact_bom_match_rate": eval_res["exact_bom_match_rate"],
            f"{prefix}_count_mae": eval_res["count_mae_per_image"],
            f"{prefix}_inference_ms": eval_res["mean_inference_time_ms"],
        }
    )
    for cls_name, cls_m in eval_res["per_class"].items():
        safe_cls = cls_name.lower().replace(" ", "_")
        mlflow.log_metrics(
            {
                f"{prefix}_{safe_cls}_f1": cls_m["f1_score"],
                f"{prefix}_{safe_cls}_precision": cls_m["precision"],
                f"{prefix}_{safe_cls}_recall": cls_m["recall"],
            }
        )


def _plot_model_comparison(
    comparison: Dict[str, Any],
    output_fig_path: Path,
) -> None:
    """Erstellt ein übersichtliches Balkendiagramm des Modellvergleichs auf dem Testset."""
    models = ["Baseline\n(OpenCV + RF)", "2-Stage CNN\n(LegoGeometryCNN)", "YOLOv8n\n(Detection)"]
    keys = ["baseline_geometry_rf", "two_stage_crop_cnn", "yolov8n_end_to_end"]
    if "yolov8n_seg_end_to_end" in comparison.get("models", {}):
        models.append("YOLOv8n-seg\n(Segmentation)")
        keys.append("yolov8n_seg_end_to_end")

    f1_scores = [comparison["models"][k]["test_metrics"]["f1_score"] * 100 for k in keys]
    bom_rates = [
        comparison["models"][k]["test_metrics"]["exact_bom_match_rate"] * 100
        for k in keys
    ]
    precisions = [comparison["models"][k]["test_metrics"]["precision"] * 100 for k in keys]
    recalls = [comparison["models"][k]["test_metrics"]["recall"] * 100 for k in keys]

    x = np.arange(len(models))
    width = 0.20

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    b1 = ax.bar(x - 1.5 * width, precisions, width, label="Precision (%)", color="#4C78A8")
    b2 = ax.bar(x - 0.5 * width, recalls, width, label="Recall (%)", color="#72B7B2")
    b3 = ax.bar(x + 0.5 * width, f1_scores, width, label="F1-Score (%)", color="#F58518")
    b4 = ax.bar(
        x + 1.5 * width,
        bom_rates,
        width,
        label="Exakte Stücklisten-Rate / BOM Match (%)",
        color="#54A24B",
    )

    ax.set_ylabel("Prozent (%)")
    ax.set_title("Scan-to-BOM (Phase 1): Modellvergleich auf ungesehenem Test-Split")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    output_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_fig_path)
    plt.close(fig)


def run_all_experiments() -> Dict[str, Any]:
    """Führt alle 3 Experimente aus, trackt sie in MLflow und speichert die Produktionsmodelle."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root_dir = Path(cfg["project"]["root_dir"])
    seed = int(cfg["project"]["random_seed"])

    yolo_dir = root_dir / cfg["data"]["processed_dir"] / "yolo"
    crops_dir = root_dir / cfg["data"]["processed_dir"] / "crops"
    dataset_yaml = yolo_dir / "dataset.yaml"

    train_img_dir = yolo_dir / "images" / "train"
    train_lbl_dir = yolo_dir / "labels" / "train"
    val_img_dir = yolo_dir / "images" / "val"
    val_lbl_dir = yolo_dir / "labels" / "val"
    test_img_dir = yolo_dir / "images" / "test"
    test_lbl_dir = yolo_dir / "labels" / "test"

    mlruns_dir = root_dir / "mlruns"
    mlflow.set_tracking_uri(f"file://{mlruns_dir}")
    mlflow.set_experiment("STB_Phase1_LEGO_Detection")

    comparison_report: Dict[str, Any] = {
        "random_seed": seed,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "models": {},
    }

    # =========================================================================
    # 1. EXPERIMENT: GEOMETRISCHE BASELINE (OpenCV + Random Forest)
    # =========================================================================
    print("\n--- [1/3] Trainiere & evaluiere Geometrie-Baseline (OpenCV + Random Forest) ---")
    baseline_model_path = root_dir / "models" / "baseline" / "geometric_rf_baseline.joblib"
    with mlflow.start_run(run_name="baseline_geometry_rf"):
        mlflow.log_params(
            {
                "model_type": "OpenCV_Contour_RandomForest",
                "n_estimators": 100,
                "max_depth": 6,
                "random_seed": seed,
                "color_invariant": True,
            }
        )
        baseline = GeometricBaselineDetector(random_seed=seed, n_estimators=100)
        fit_info = baseline.fit_on_yolo_split(train_img_dir, train_lbl_dir)
        baseline.save(baseline_model_path)

        val_eval_base = evaluate_detector_on_split(
            baseline.predict_image, val_img_dir, val_lbl_dir
        )
        test_eval_base = evaluate_detector_on_split(
            baseline.predict_image, test_img_dir, test_lbl_dir
        )
        _log_eval_metrics_to_mlflow("val", val_eval_base)
        _log_eval_metrics_to_mlflow("test", test_eval_base)
        mlflow.log_artifact(str(baseline_model_path))

        comparison_report["models"]["baseline_geometry_rf"] = {
            "description": "Klassische OpenCV-Segmentierung + 5 Geometrie-Features + Random Forest",
            "weights_path": str(baseline_model_path),
            "fit_info": fit_info,
            "val_metrics": val_eval_base,
            "test_metrics": test_eval_base,
        }
        print(
            f"Baseline Test F1: {test_eval_base['f1_score']:.4f} | "
            f"Exact BOM Match: {test_eval_base['exact_bom_match_rate']:.2%} | "
            f"Time: {test_eval_base['mean_inference_time_ms']:.1f} ms"
        )

    # =========================================================================
    # 2. EXPERIMENT: ZWEISTUFIGES CROP-CNN (LegoGeometryCNN für XAI / Grad-CAM)
    # =========================================================================
    print("\n--- [2/3] Trainiere & evaluiere Farbinvariantes Crop-CNN (LegoGeometryCNN) ---")
    crop_cnn_path = root_dir / "models" / "baseline" / "lego_geometry_cnn.pt"
    with mlflow.start_run(run_name="two_stage_crop_cnn"):
        mlflow.log_params(
            {
                "model_type": "TwoStage_OpenCV_LegoGeometryCNN",
                "input_size": 96,
                "epochs": 25,
                "batch_size": 16,
                "lr": 1e-3,
                "random_seed": seed,
                "grayscale_and_channel_swap_aug": True,
            }
        )
        cnn_model, cnn_train_info = train_crop_cnn(
            crops_root=crops_dir,
            output_model_path=crop_cnn_path,
            epochs=25,
            batch_size=16,
            lr=1e-3,
            seed=seed,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        two_stage_det = TwoStageCropCNNDetector(cnn_model, device=device)

        val_eval_cnn = evaluate_detector_on_split(
            two_stage_det.predict_image, val_img_dir, val_lbl_dir
        )
        test_eval_cnn = evaluate_detector_on_split(
            two_stage_det.predict_image, test_img_dir, test_lbl_dir
        )
        mlflow.log_metrics(
            {
                "val_crop_accuracy": cnn_train_info["val_crop_accuracy"],
                "test_crop_accuracy": cnn_train_info["test_crop_accuracy"],
            }
        )
        _log_eval_metrics_to_mlflow("val", val_eval_cnn)
        _log_eval_metrics_to_mlflow("test", test_eval_cnn)
        mlflow.log_artifact(str(crop_cnn_path))

        comparison_report["models"]["two_stage_crop_cnn"] = {
            "description": "OpenCV-Segmentierung + Letterboxed 3-Layer CNN mit Farbtausch-Augmentierung",
            "weights_path": str(crop_cnn_path),
            "crop_classification_info": cnn_train_info,
            "val_metrics": val_eval_cnn,
            "test_metrics": test_eval_cnn,
        }
        print(
            f"Crop-CNN Test Crop-Acc: {cnn_train_info['test_crop_accuracy']:.2%} | "
            f"End-to-End Test F1: {test_eval_cnn['f1_score']:.4f} | "
            f"Exact BOM Match: {test_eval_cnn['exact_bom_match_rate']:.2%}"
        )
        del cnn_model, two_stage_det
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # =========================================================================
    # 3. EXPERIMENT: HAUPTMODELL YOLOv8n (Transfer Learning + Farb-Invarianz)
    # =========================================================================
    print("\n--- [3/3] Trainiere & evaluiere Hauptmodell YOLOv8n (CUDA Transfer Learning) ---")
    # Deaktiviere Ultralytics' internes MLflow-Callback, da wir sauber über unser
    # eigenes MLflow-Schema tracken
    yolo_settings.update({"mlflow": False})

    yolo_epochs = 22
    yolo_batch = 8
    yolo_imgsz = int(cfg["training"].get("image_size", 640))
    aug_cfg = cfg["training"].get("augmentation", {})

    prod_dir = root_dir / "models" / "production"
    prod_dir.mkdir(parents=True, exist_ok=True)
    prod_pt_path = prod_dir / "best.pt"
    prod_seg_pt_path = prod_dir / "best_seg.pt"
    prod_onnx_path = prod_dir / "best.onnx"

    # Starte für schnelles Fine-Tuning auf dem erweiterten Baugruppen-Datensatz von best.pt (falls vorhanden)
    init_det_weights = prod_pt_path if prod_pt_path.exists() else (root_dir / "models" / "yolov8n.pt")

    with mlflow.start_run(run_name="yolov8n_end_to_end"):
        mlflow.log_params(
            {
                "model_type": "YOLOv8n_TransferLearning",
                "pretrained_weights": init_det_weights.name,
                "imgsz": yolo_imgsz,
                "epochs": yolo_epochs,
                "batch_size": yolo_batch,
                "hsv_h": aug_cfg.get("hsv_h", 0.5),
                "hsv_s": aug_cfg.get("hsv_s", 0.7),
                "degrees": aug_cfg.get("degrees", 180.0),
                "random_seed": seed,
            }
        )

        yolo_model = YOLO(str(init_det_weights) if init_det_weights.exists() else "yolov8n.pt")
        yolo_runs_dir = root_dir / "logs" / "yolo_runs"

        yolo_model.train(
            data=str(dataset_yaml),
            epochs=yolo_epochs,
            imgsz=yolo_imgsz,
            batch=yolo_batch,
            workers=int(cfg["training"].get("workers", 2)),
            device=0 if torch.cuda.is_available() else "cpu",
            seed=seed,
            project=str(yolo_runs_dir),
            name="stb_yolov8n",
            exist_ok=True,
            hsv_h=float(aug_cfg.get("hsv_h", 0.5)),
            hsv_s=float(aug_cfg.get("hsv_s", 0.7)),
            hsv_v=float(aug_cfg.get("hsv_v", 0.4)),
            degrees=float(aug_cfg.get("degrees", 0.0)),
            flipud=float(aug_cfg.get("flipud", 0.5)),
            fliplr=float(aug_cfg.get("fliplr", 0.5)),
            mosaic=0.5,
            erasing=0.0,
            amp=False,  # Deaktiviere AMP auf Jetson GTX/Orin mit Torch 2.1 nv23.06 für maximale Stabilität
            plots=True,
            verbose=True,
        )

        best_run_pt = yolo_runs_dir / "stb_yolov8n" / "weights" / "best.pt"
        if not best_run_pt.exists():
            best_run_pt = yolo_runs_dir / "stb_yolov8n" / "weights" / "last.pt"
        shutil.copy2(best_run_pt, prod_pt_path)

        # Exportiere zusätzlich nach ONNX/TorchScript für plattformunabhängiges Deployment
        export_model = YOLO(str(prod_pt_path))
        try:
            exported_onnx = export_model.export(format="onnx", imgsz=yolo_imgsz)
            if exported_onnx and Path(exported_onnx).exists() and Path(exported_onnx) != prod_onnx_path:
                shutil.copy2(exported_onnx, prod_onnx_path)
        except Exception as exc:
            print(f"[Hinweis] ONNX-Export übersprungen ({exc}); exportiere TorchScript als Fallback.")
            exported_ts = export_model.export(format="torchscript", imgsz=yolo_imgsz)
            prod_ts_path = prod_dir / "best.torchscript"
            if exported_ts and Path(exported_ts).exists() and Path(exported_ts) != prod_ts_path:
                shutil.copy2(exported_ts, prod_ts_path)

        # Offizielle YOLO mAP@50 und mAP@50-95 auf dem unabhängigen Test-Split berechnen
        test_metrics_yolo = export_model.val(
            data=str(dataset_yaml),
            split="test",
            imgsz=yolo_imgsz,
            batch=yolo_batch,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )
        map50 = float(test_metrics_yolo.box.map50)
        map50_95 = float(test_metrics_yolo.box.map)

        # Einheitliche Detektions- & BOM-Evaluation mit unserem YOLOv8Detector
        yolo_det = YOLOv8Detector(
            weights_path=prod_pt_path,
            confidence_threshold=float(cfg["api"].get("confidence_threshold", 0.50)),
            iou_threshold=float(cfg["api"].get("iou_threshold", 0.45)),
            imgsz=yolo_imgsz,
        )
        val_eval_yolo = evaluate_detector_on_split(
            yolo_det.predict_image, val_img_dir, val_lbl_dir
        )
        test_eval_yolo = evaluate_detector_on_split(
            yolo_det.predict_image, test_img_dir, test_lbl_dir
        )
        test_eval_yolo["mAP50"] = round(map50, 4)
        test_eval_yolo["mAP50_95"] = round(map50_95, 4)

        mlflow.log_metrics(
            {
                "test_mAP50": round(map50, 4),
                "test_mAP50_95": round(map50_95, 4),
            }
        )
        _log_eval_metrics_to_mlflow("val", val_eval_yolo)
        _log_eval_metrics_to_mlflow("test", test_eval_yolo)
        mlflow.log_artifact(str(prod_pt_path))

        comparison_report["models"]["yolov8n_end_to_end"] = {
            "description": "YOLOv8n Transfer Learning (End-to-End Objektdetektion mit HSV-Farbinvarianz)",
            "weights_path": str(prod_pt_path),
            "onnx_path": str(prod_onnx_path),
            "val_metrics": val_eval_yolo,
            "test_metrics": test_eval_yolo,
        }
        print(
            f"YOLOv8n Test mAP@50: {map50:.4f} | mAP@50-95: {map50_95:.4f} | "
            f"F1: {test_eval_yolo['f1_score']:.4f} | "
            f"Exact BOM Match: {test_eval_yolo['exact_bom_match_rate']:.2%} | "
            f"Time: {test_eval_yolo['mean_inference_time_ms']:.1f} ms"
        )
        del yolo_model, export_model, yolo_det
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # =========================================================================
    # 4. EXPERIMENT: YOLOv8n-SEG (Instance Segmentation für Baugruppen & Verdeckung)
    # =========================================================================
    seg_yaml = root_dir / "data" / "processed" / "yolo_seg" / "dataset_seg.yaml"
    seg_base_weights = root_dir / "models" / "yolov8n-seg.pt"
    if seg_yaml.exists() and seg_base_weights.exists():
        print("\n--- [4/4] Trainiere & evaluiere YOLOv8n-seg (Instance Segmentation) ---")
        with mlflow.start_run(run_name="yolov8n_seg_end_to_end"):
            mlflow.log_params(
                {
                    "model_type": "YOLOv8n_Seg_InstanceSegmentation",
                    "pretrained_weights": "yolov8n-seg.pt",
                    "imgsz": yolo_imgsz,
                    "epochs": yolo_epochs,
                    "batch_size": yolo_batch,
                    "random_seed": seed,
                }
            )
            seg_model = YOLO(str(seg_base_weights))
            yolo_runs_dir = root_dir / "logs" / "yolo_runs"
            seg_model.train(
                data=str(seg_yaml),
                epochs=yolo_epochs,
                imgsz=yolo_imgsz,
                batch=yolo_batch,
                workers=int(cfg["training"].get("workers", 2)),
                device=0 if torch.cuda.is_available() else "cpu",
                seed=seed,
                project=str(yolo_runs_dir),
                name="stb_yolov8n_seg",
                exist_ok=True,
                hsv_h=float(aug_cfg.get("hsv_h", 0.5)),
                hsv_s=float(aug_cfg.get("hsv_s", 0.7)),
                hsv_v=float(aug_cfg.get("hsv_v", 0.4)),
                degrees=float(aug_cfg.get("degrees", 0.0)),
                flipud=float(aug_cfg.get("flipud", 0.5)),
                fliplr=float(aug_cfg.get("fliplr", 0.5)),
                mosaic=0.5,
                erasing=0.0,
                amp=False,
                plots=True,
                verbose=True,
            )

            best_seg_run = yolo_runs_dir / "stb_yolov8n_seg" / "weights" / "best.pt"
            if not best_seg_run.exists():
                best_seg_run = yolo_runs_dir / "stb_yolov8n_seg" / "weights" / "last.pt"
            shutil.copy2(best_seg_run, prod_seg_pt_path)

            seg_val_model = YOLO(str(prod_seg_pt_path))
            test_metrics_seg = seg_val_model.val(
                data=str(seg_yaml),
                split="test",
                imgsz=yolo_imgsz,
                batch=yolo_batch,
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False,
            )
            seg_box_map50 = float(test_metrics_seg.box.map50)
            seg_box_map = float(test_metrics_seg.box.map)
            seg_mask_map50 = float(getattr(test_metrics_seg.seg, "map50", seg_box_map50))

            seg_det = YOLOv8Detector(
                weights_path=prod_seg_pt_path,
                confidence_threshold=float(cfg["api"].get("confidence_threshold", 0.50)),
                iou_threshold=float(cfg["api"].get("iou_threshold", 0.45)),
                imgsz=yolo_imgsz,
            )
            val_eval_seg = evaluate_detector_on_split(
                seg_det.predict_image, val_img_dir, val_lbl_dir
            )
            test_eval_seg = evaluate_detector_on_split(
                seg_det.predict_image, test_img_dir, test_lbl_dir
            )
            test_eval_seg["mAP50"] = round(seg_box_map50, 4)
            test_eval_seg["mAP50_95"] = round(seg_box_map, 4)
            test_eval_seg["mask_mAP50"] = round(seg_mask_map50, 4)

            mlflow.log_metrics(
                {
                    "test_mAP50": round(seg_box_map50, 4),
                    "test_mAP50_95": round(seg_box_map, 4),
                    "test_mask_mAP50": round(seg_mask_map50, 4),
                }
            )
            _log_eval_metrics_to_mlflow("val", val_eval_seg)
            _log_eval_metrics_to_mlflow("test", test_eval_seg)
            mlflow.log_artifact(str(prod_seg_pt_path))

            comparison_report["models"]["yolov8n_seg_end_to_end"] = {
                "description": "YOLOv8n-seg Instance Segmentation (Baugruppen & Teilverdeckung)",
                "weights_path": str(prod_seg_pt_path),
                "val_metrics": val_eval_seg,
                "test_metrics": test_eval_seg,
            }

            # Falls YOLOv8n-seg auf dem Baugruppen-Testset besseren/gleichen F1 erreicht,
            # setze es auch als primäres Produktionsmodell best.pt ein:
            if test_eval_seg["f1_score"] >= test_eval_yolo["f1_score"]:
                shutil.copy2(prod_seg_pt_path, prod_pt_path)

            print(
                f"YOLOv8n-seg Test Box-mAP@50: {seg_box_map50:.4f} | Mask-mAP@50: {seg_mask_map50:.4f} | "
                f"F1: {test_eval_seg['f1_score']:.4f} | "
                f"Exact BOM Match: {test_eval_seg['exact_bom_match_rate']:.2%} | "
                f"Time: {test_eval_seg['mean_inference_time_ms']:.1f} ms"
            )

    report_out = root_dir / "reports" / "model_comparison.json"
    report_out.write_text(
        json.dumps(comparison_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fig_out = root_dir / "reports" / "figures" / "model_comparison.png"
    _plot_model_comparison(comparison_report, fig_out)
    return comparison_report


if __name__ == "__main__":
    run_all_experiments()

