"""Trainiert YOLOv8n-seg speicherschonend und finalisiert den 4-Modell-Vergleich."""

import gc
import json
from pathlib import Path
import shutil

import mlflow
import torch
import src.models.torchvision_nms_patch  # noqa: F401
from ultralytics import YOLO, settings as yolo_settings

from src.data.camera import DEFAULT_CONFIG_PATH, load_config
from src.models.baseline import GeometricBaselineDetector
from src.models.crop_cnn import LegoGeometryCNN, TwoStageCropCNNDetector
from src.models.detector import YOLOv8Detector
from src.training.metrics import evaluate_detector_on_split
from src.training.train import _log_eval_metrics_to_mlflow, _plot_model_comparison


def main() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root_dir = Path(cfg["project"]["root_dir"])
    seed = int(cfg["project"].get("random_seed", 42))
    exp_name = "STB_Phase1_LEGO_Detection"

    yolo_settings.update({"mlflow": False})
    mlflow_dir = root_dir / "mlruns"
    mlflow.set_tracking_uri(f"file://{mlflow_dir.resolve()}")
    mlflow.set_experiment(exp_name)

    val_img_dir = root_dir / "data" / "processed" / "yolo" / "images" / "val"
    val_lbl_dir = root_dir / "data" / "processed" / "yolo" / "labels" / "val"
    test_img_dir = root_dir / "data" / "processed" / "yolo" / "images" / "test"
    test_lbl_dir = root_dir / "data" / "processed" / "yolo" / "labels" / "test"
    dataset_yaml = root_dir / "data" / "processed" / "yolo" / "dataset.yaml"
    seg_yaml = root_dir / "data" / "processed" / "yolo_seg" / "dataset_seg.yaml"

    prod_dir = root_dir / "models" / "production"
    prod_pt_path = prod_dir / "best.pt"
    prod_seg_pt_path = prod_dir / "best_seg.pt"
    prod_onnx_path = prod_dir / "best.onnx"

    # 1. Trainiere YOLOv8n-seg mit speicherschonendem batch=2, mosaic=0.0 (verhindert OOM auf 8GB Orin NX)
    seg_base_weights = root_dir / "models" / "yolov8n-seg.pt"
    yolo_runs_dir = root_dir / "logs" / "yolo_runs"

    print("\n--- [1/2] Trainiere YOLOv8n-seg (batch=2, 16 Epochen) ---")
    seg_model = YOLO(str(seg_base_weights))
    seg_model.train(
        data=str(seg_yaml),
        epochs=16,
        imgsz=640,
        batch=2,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        seed=seed,
        project=str(yolo_runs_dir),
        name="stb_yolov8n_seg",
        exist_ok=True,
        hsv_h=0.5,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.5,
        fliplr=0.5,
        mosaic=0.0,
        erasing=0.0,
        amp=False,
        plots=False,
        verbose=True,
    )

    best_seg_run = yolo_runs_dir / "stb_yolov8n_seg" / "weights" / "best.pt"
    if not best_seg_run.exists():
        best_seg_run = yolo_runs_dir / "stb_yolov8n_seg" / "weights" / "last.pt"
    shutil.copy2(best_seg_run, prod_seg_pt_path)

    del seg_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Evaluiere alle 4 bereits trainierten Modelle für reports/model_comparison.json
    print("\n--- [2/2] Evaluiere alle 4 Modelle auf Val & Test ---")
    comparison_report = {
        "experiment_name": exp_name,
        "random_seed": seed,
        "models": {},
    }

    # 2a) Baseline RF
    rf_path = root_dir / "models" / "baseline" / "geometric_rf_baseline.joblib"
    base_det = GeometricBaselineDetector.load(rf_path)
    val_base = evaluate_detector_on_split(base_det.predict_image, val_img_dir, val_lbl_dir)
    test_base = evaluate_detector_on_split(base_det.predict_image, test_img_dir, test_lbl_dir)
    comparison_report["models"]["baseline_geometry_rf"] = {
        "description": "Klassische Bildverarbeitung (OpenCV) + 5 Geometrie-Features + Random Forest",
        "model_path": str(rf_path),
        "val_metrics": val_base,
        "test_metrics": test_base,
    }
    del base_det

    # 2b) Two-Stage Crop-CNN
    cnn_path = root_dir / "models" / "baseline" / "lego_geometry_cnn.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_net = LegoGeometryCNN(num_classes=3)
    ckpt = torch.load(str(cnn_path), map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        cnn_net.load_state_dict(ckpt["model_state_dict"])
    else:
        cnn_net.load_state_dict(ckpt)
    cnn_det = TwoStageCropCNNDetector(cnn_net, device=device)
    val_cnn = evaluate_detector_on_split(cnn_det.predict_image, val_img_dir, val_lbl_dir)
    test_cnn = evaluate_detector_on_split(cnn_det.predict_image, test_img_dir, test_lbl_dir)
    comparison_report["models"]["two_stage_crop_cnn"] = {
        "description": "Zweistufiger Detektor: OpenCV-Vorschläge + Farbinvariantes LegoGeometryCNN",
        "model_path": str(cnn_path),
        "val_metrics": val_cnn,
        "test_metrics": test_cnn,
    }
    del cnn_net, cnn_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2c) YOLOv8n (Detection)
    yolo_raw = YOLO(str(prod_pt_path))
    m_det = yolo_raw.val(
        data=str(dataset_yaml),
        split="test",
        imgsz=640,
        batch=2,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )
    det_map50 = float(m_det.box.map50)
    det_map = float(m_det.box.map)
    del yolo_raw

    yolo_det = YOLOv8Detector(weights_path=prod_pt_path, confidence_threshold=0.45, iou_threshold=0.45)
    val_yolo = evaluate_detector_on_split(yolo_det.predict_image, val_img_dir, val_lbl_dir)
    test_yolo = evaluate_detector_on_split(yolo_det.predict_image, test_img_dir, test_lbl_dir)
    test_yolo["mAP50"] = round(det_map50, 4)
    test_yolo["mAP50_95"] = round(det_map, 4)
    comparison_report["models"]["yolov8n_end_to_end"] = {
        "description": "YOLOv8n Transfer Learning (End-to-End Objektdetektion auf Baugruppen)",
        "weights_path": str(prod_pt_path),
        "onnx_path": str(prod_onnx_path),
        "val_metrics": val_yolo,
        "test_metrics": test_yolo,
    }
    del yolo_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2d) YOLOv8n-seg (Instance Segmentation)
    seg_raw = YOLO(str(prod_seg_pt_path))
    m_seg = seg_raw.val(
        data=str(seg_yaml),
        split="test",
        imgsz=640,
        batch=2,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )
    seg_box_map50 = float(m_seg.box.map50)
    seg_box_map = float(m_seg.box.map)
    seg_mask_map50 = float(getattr(m_seg.seg, "map50", seg_box_map50))
    del seg_raw

    seg_det = YOLOv8Detector(weights_path=prod_seg_pt_path, confidence_threshold=0.45, iou_threshold=0.45)
    val_seg = evaluate_detector_on_split(seg_det.predict_image, val_img_dir, val_lbl_dir)
    test_seg = evaluate_detector_on_split(seg_det.predict_image, test_img_dir, test_lbl_dir)
    test_seg["mAP50"] = round(seg_box_map50, 4)
    test_seg["mAP50_95"] = round(seg_box_map, 4)
    test_seg["mask_mAP50"] = round(seg_mask_map50, 4)

    with mlflow.start_run(run_name="yolov8n_seg_end_to_end"):
        mlflow.log_params(
            {
                "model_type": "YOLOv8n_Seg_InstanceSegmentation",
                "pretrained_weights": "yolov8n-seg.pt",
                "imgsz": 640,
                "epochs": 16,
                "batch_size": 2,
                "random_seed": seed,
            }
        )
        mlflow.log_metrics(
            {
                "test_mAP50": round(seg_box_map50, 4),
                "test_mAP50_95": round(seg_box_map, 4),
                "test_mask_mAP50": round(seg_mask_map50, 4),
            }
        )
        _log_eval_metrics_to_mlflow("val", val_seg)
        _log_eval_metrics_to_mlflow("test", test_seg)
        mlflow.log_artifact(str(prod_seg_pt_path))

    comparison_report["models"]["yolov8n_seg_end_to_end"] = {
        "description": "YOLOv8n-seg Instance Segmentation (Baugruppen & Teilverdeckung)",
        "weights_path": str(prod_seg_pt_path),
        "val_metrics": val_seg,
        "test_metrics": test_seg,
    }

    report_out = root_dir / "reports" / "model_comparison.json"
    report_out.write_text(
        json.dumps(comparison_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fig_out = root_dir / "reports" / "figures" / "model_comparison.png"
    _plot_model_comparison(comparison_report, fig_out)

    print("\n=== MODELLVERGLEICH ABGESCHLOSSEN ===")
    for k, v in comparison_report["models"].items():
        tm = v["test_metrics"]
        print(
            f"{k}: F1={tm['f1_score']:.2%} | P={tm['precision']:.2%} | R={tm['recall']:.2%} | "
            f"BOM={tm['exact_bom_match_rate']:.2%} | mAP50={tm.get('mAP50', 0.0):.2%} | "
            f"Time={tm['mean_inference_time_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
