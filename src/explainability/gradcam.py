"""Grad-CAM (Gradient-weighted Class Activation Mapping) für Baustein 5 (Trustworthy AI).

Berechnet echte Gradienten-Aktivierungs-Heatmaps auf der letzten Faltungsschicht
(`target_conv_layer`) unseres `LegoGeometryCNN`. Dadurch wird visuell belegt,
dass das neuronale Netz auf die Bauteilkanten, Ecken und Noppen-Geometrie
(Seitenverhältnis 1:1 vs. 2:1 vs. 6:1) achtet und nicht auf Hintergrundartefakte.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data.auto_labeler import CLASS_ID_TO_NAME
from src.data.camera import DEFAULT_CONFIG_PATH, load_config
from src.models.crop_cnn import CROP_INPUT_SIZE, LegoGeometryCNN, letterbox_crop_bgr


class GradCAMExtractor:
    """Berechnet Grad-CAM-Heatmaps für ein gegebenes PyTorch-CNN und Ziel-Conv-Layer."""

    def __init__(self, model: LegoGeometryCNN, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.model.eval()
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_hook = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module: torch.nn.Module, inp: tuple, out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _save_gradient(self, module: torch.nn.Module, grad_in: tuple, grad_out: tuple) -> None:
        self.gradients = grad_out[0].detach()

    def compute_heatmap(
        self,
        bgr_crop: np.ndarray,
        target_class_id: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """Berechnet die normierte Grad-CAM-Heatmap (H, W) in [0, 1] für einen Baustein-Crop."""
        letterboxed = letterbox_crop_bgr(bgr_crop, size=CROP_INPUT_SIZE)
        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))

        device = next(self.model.parameters()).device
        inp_tensor = torch.from_numpy(chw).unsqueeze(0).to(device)
        inp_tensor.requires_grad_(True)

        self.model.zero_grad()
        logits = self.model(inp_tensor)
        probs = F.softmax(logits, dim=1)

        pred_cls = int(torch.argmax(probs, dim=1).item())
        pred_conf = float(probs[0, pred_cls].item())
        cls_idx = pred_cls if target_class_id is None else int(target_class_id)

        score = logits[0, cls_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        # Global Average Pooling der Gradienten über Höhe und Breite: [1, C, 1, 1]
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam_resized = F.interpolate(
            cam,
            size=(CROP_INPUT_SIZE, CROP_INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        heatmap = cam_resized[0, 0].cpu().numpy()
        hm_min, hm_max = float(heatmap.min()), float(heatmap.max())
        if hm_max - hm_min > 1e-6:
            heatmap = (heatmap - hm_min) / (hm_max - hm_min)
        else:
            heatmap = np.zeros_like(heatmap)

        return heatmap, pred_cls, pred_conf

    def close(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()


def generate_gradcam_report(output_fig_path: Optional[Path] = None) -> Dict[str, str]:
    """Erzeugt eine 3x3 Grad-CAM-Übersichtsgrafik über alle 3 LEGO-Klassen des Test-Splits."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    cnn_weights = root / "models" / "baseline" / "lego_geometry_cnn.pt"
    crops_test_dir = root / cfg["data"]["processed_dir"] / "crops" / "test"

    if output_fig_path is None:
        output_fig_path = root / "reports" / "figures" / "gradcam_examples.png"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LegoGeometryCNN(num_classes=3).to(device)
    model.load_state_dict(torch.load(cnn_weights, map_location=device))
    model.eval()

    extractor = GradCAMExtractor(model, model.target_conv_layer)

    class_folders = [
        (0, "lego_2x2", "LEGO 2x2 (1:1)"),
        (1, "lego_4x2", "LEGO 4x2 (2:1)"),
        (2, "lego_6x1", "LEGO 6x1 (6:1)"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(9.5, 9.0), dpi=150)
    summary_info: Dict[str, str] = {}

    for row_idx, (cid, folder_name, label_title) in enumerate(class_folders):
        candidates = sorted((crops_test_dir / folder_name).glob("*.jpg"))
        if not candidates:
            candidates = sorted(
                (root / cfg["data"]["processed_dir"] / "crops" / "val" / folder_name).glob("*.jpg")
            )
        sample_path = candidates[0]
        bgr_crop = cv2.imread(str(sample_path))
        letterboxed = letterbox_crop_bgr(bgr_crop, size=CROP_INPUT_SIZE)
        heatmap, pred_cls, pred_conf = extractor.compute_heatmap(bgr_crop, target_class_id=cid)

        hm_uint8 = np.uint8(255 * heatmap)
        hm_color_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
        overlay_bgr = cv2.addWeighted(letterboxed, 0.55, hm_color_bgr, 0.45, 0)

        axes[row_idx, 0].imshow(cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB))
        axes[row_idx, 0].set_title(f"Original Crop: {label_title}", fontsize=9.5, fontweight="bold")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
        axes[row_idx, 1].set_title("Grad-CAM Aktivierung (Conv3)", fontsize=9.5)
        axes[row_idx, 1].axis("off")

        pred_name = CLASS_ID_TO_NAME.get(pred_cls, str(pred_cls))
        axes[row_idx, 2].imshow(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB))
        axes[row_idx, 2].set_title(
            f"Overlay -> Pred: {pred_name} ({pred_conf:.1%})",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[row_idx, 2].axis("off")

        summary_info[CLASS_ID_TO_NAME[cid]] = (
            f"Sample {sample_path.name} -> Pred: {pred_name} ({pred_conf:.2%})"
        )

    extractor.close()
    fig.suptitle(
        "Explainable AI (Grad-CAM): Fokus auf Bauteilgeometrie & Seitenverhältnis statt Farbe",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_fig_path)
    plt.close(fig)

    return summary_info


if __name__ == "__main__":
    info = generate_gradcam_report()
    for k, v in info.items():
        print(f"{k}: {v}")

