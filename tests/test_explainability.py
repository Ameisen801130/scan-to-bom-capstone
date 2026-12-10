"""Automatisierte Tests für Baustein 5: Grad-CAM und TreeSHAP-Erklärbarkeit."""

from pathlib import Path
import numpy as np
import torch

from src.data.camera import DEFAULT_CONFIG_PATH, load_config
from src.explainability.gradcam import GradCAMExtractor
from src.models.crop_cnn import LegoGeometryCNN


def test_gradcam_extractor_produces_normalized_heatmap() -> None:
    """Prüft, ob GradCAMExtractor eine gültige 96x96 Heatmap im Wertebereich [0, 1] erzeugt."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    cnn_weights = root / "models" / "baseline" / "lego_geometry_cnn.pt"
    assert cnn_weights.exists()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LegoGeometryCNN(num_classes=3).to(device)
    model.load_state_dict(torch.load(cnn_weights, map_location=device))
    model.eval()
    extractor = GradCAMExtractor(model, model.target_conv_layer)

    dummy_crop = np.full((60, 120, 3), 180, dtype=np.uint8)
    dummy_crop[15:45, 20:100] = (30, 80, 220)

    heatmap, pred_cls, pred_conf = extractor.compute_heatmap(dummy_crop)
    extractor.close()

    assert heatmap.shape == (96, 96)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0001
    assert pred_cls in (0, 1, 2)
    assert 0.0 <= pred_conf <= 1.0

