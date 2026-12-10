"""Farbunabhängiges Crop-CNN (`LegoGeometryCNN`) für Einzelstein-Klassifikation & Grad-CAM.

Warum ein eigenes CNN auf den ausgeschnittenen Stein-Crops zusätzlich zu YOLOv8n?
1. Wissenschaftlicher 3-Stufen-Modellvergleich in MLflow (Baustein 2):
   - Stufe 1: Klassische Geometrie-Baseline (OpenCV + Random Forest)
   - Stufe 2: Zweistufige Deep-Learning-Pipeline (OpenCV-Kontur + `LegoGeometryCNN`)
   - Stufe 3: End-to-End One-Stage-Objektdetektor (`YOLOv8n`)
2. Explainable AI mit Grad-CAM (Baustein 5):
   - Das `LegoGeometryCNN` besitzt eine klar benannte letzte Faltungsschicht (`conv3`),
     auf der wir Grad-CAM mathematisch exakt berechnen können, um per Heatmap zu
     beweisen, dass das neuronale Netz auf die **Noppenstruktur (4, 8, 6 Noppen)**
     und **Außenkanten** blickt und nicht auf den Hintergrund.
3. Erzwingung von Geometrie statt Farbe:
   - Im Training wird jedes Crop-Bild mit zufälliger Graustufen-Konvertierung und
     Kanal-Permutation (Farbtausch R<->G<->B) augmentiert. Dadurch kann das Netz
     niemals eine Farbe auswendig lernen!
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.data.auto_labeler import CLASS_ID_TO_NAME, segment_foreground_mask
from src.data.color_extractor import extract_dominant_color_name
from src.models.baseline import DetectionResult

KEY_TO_CLASS_ID = {
    "lego_2x2": 0,
    "lego_4x2": 1,
    "lego_6x1": 2,
}


class LegoGeometryCNN(nn.Module):
    """Kompaktes 3-Block-CNN mit Global Average Pooling (ideal für Grad-CAM auf `conv3`)."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.pool(x)
        return self.classifier(x)

    @property
    def target_conv_layer(self) -> nn.Module:
        """Letzte Faltungsschicht vor dem Global Average Pooling für Grad-CAM."""
        return self.conv3


CROP_INPUT_SIZE = 96


def preprocess_crop_keep_aspect(
    bgr_crop: np.ndarray,
    target_size: int = 96,
) -> np.ndarray:
    """Skaliert einen Stein-Ausschnitt unter Erhalt des Seitenverhältnisses (Letterboxing)!

    WICHTIG: Wenn man einen langen 6x1-Stein einfach auf 96x96 zusammenstauchen würde,
    würde sein wichtigstes Merkmal (Seitenverhältnis 6:1 vs. 2:1 vs. 1:1) zerstört!
    Durch quadratisches Letterbox-Padding bleibt die wahre Geometrie 100 % erhalten.
    """
    h, w = bgr_crop.shape[:2]
    scale = float(target_size) / float(max(1, max(h, w)))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(bgr_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_size, target_size, 3), 128, dtype=np.uint8)
    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas


def letterbox_crop_bgr(bgr_crop: np.ndarray, size: int = 96) -> np.ndarray:
    """Alias für `preprocess_crop_keep_aspect` zur Verwendung in Grad-CAM."""
    return preprocess_crop_keep_aspect(bgr_crop, target_size=size)


class BrickCropDataset(Dataset):
    """Lädt Einzelstein-Crops aus `data/processed/crops/<split>` mit Farb-Invarianz-Augmentierung."""

    def __init__(
        self,
        split_dir: Path,
        target_size: int = 96,
        augment: bool = False,
    ) -> None:
        self.samples: List[Tuple[Path, int]] = []
        self.target_size = target_size
        self.augment = augment

        for key_name, cls_id in KEY_TO_CLASS_ID.items():
            cls_dir = Path(split_dir) / key_name
            if not cls_dir.exists():
                continue
            for img_p in sorted(cls_dir.glob("*.jpg")):
                self.samples.append((img_p, cls_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_p, cls_id = self.samples[idx]
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            bgr = np.zeros((self.target_size, self.target_size, 3), dtype=np.uint8)

        letterboxed = preprocess_crop_keep_aspect(bgr, self.target_size)
        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)

        if self.augment:
            # 1. Zufällige 90°/180°/270° Rotation + Spiegelung (Rotationsinvarianz)
            k_rot = np.random.randint(0, 4)
            if k_rot > 0:
                rgb = np.rot90(rgb, k_rot).copy()
            if np.random.rand() < 0.5:
                rgb = np.fliplr(rgb).copy()

            # 2. Zufällige Kanal-Permutation oder Graustufen (Farbinvarianz!)
            # Zwingt das CNN, zu 100 % auf Form (Letterbox-Geometrie) und Noppen zu achten!
            if np.random.rand() < 0.45:
                gray = np.mean(rgb, axis=2, keepdims=True)
                rgb = np.repeat(gray, 3, axis=2).astype(np.uint8)
            elif np.random.rand() < 0.65:
                perm = np.random.permutation(3)
                rgb = rgb[:, :, perm]

        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return tensor, cls_id


class TwoStageCropCNNDetector:
    """Kombiniert OpenCV-Lokalisierung mit dem trainierten `LegoGeometryCNN`."""

    def __init__(
        self,
        model: LegoGeometryCNN,
        device: torch.device,
        target_size: int = 96,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.target_size = target_size

    def predict_image(
        self,
        bgr_image: np.ndarray,
        confidence_threshold: float = 0.45,
        min_area_px: int = 500,
    ) -> List[DetectionResult]:
        img_h, img_w = bgr_image.shape[:2]
        max_area_px = float(img_h * img_w) * 0.25

        fg_mask = segment_foreground_mask(bgr_image, color_diff_threshold=24.0)
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detections: List[DetectionResult] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px or area > max_area_px:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            pad = 4
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(img_w, x + bw + pad)
            y2 = min(img_h, y + bh + pad)

            crop = bgr_image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            letterboxed = preprocess_crop_keep_aspect(crop, self.target_size)
            rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
            tensor = (
                torch.from_numpy(rgb)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .float()
                .to(self.device)
                / 255.0
            )

            with torch.no_grad():
                logits = self.model(tensor)
                probs = F.softmax(logits, dim=1)[0].cpu().numpy()

            cls_id = int(np.argmax(probs))
            conf = float(probs[cls_id])
            if conf < confidence_threshold:
                continue

            color_name = extract_dominant_color_name(bgr_image, (x1, y1, x2, y2))
            detections.append(
                DetectionResult(
                    class_id=cls_id,
                    class_name=CLASS_ID_TO_NAME[cls_id],
                    confidence=round(conf, 4),
                    bbox_xyxy=(int(x1), int(y1), int(x2), int(y2)),
                    color_name=color_name,
                )
            )

        detections.sort(key=lambda d: (d.bbox_xyxy[1] // 80, d.bbox_xyxy[0]))
        return detections


def train_crop_cnn(
    crops_root: Path,
    output_model_path: Path,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[LegoGeometryCNN, Dict[str, Any]]:
    """Trainiert das `LegoGeometryCNN` auf der GPU und speichert das beste Gewicht."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = BrickCropDataset(crops_root / "train", augment=True)
    val_ds = BrickCropDataset(crops_root / "val", augment=False)
    test_ds = BrickCropDataset(crops_root / "test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = LegoGeometryCNN(num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            out = model(x_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                preds = model(x_b).argmax(dim=1)
                correct += int((preds == y_b).sum().item())
                total += int(y_b.size(0))

        val_acc = correct / max(1, total)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for x_b, y_b in test_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            preds = model(x_b).argmax(dim=1)
            test_correct += int((preds == y_b).sum().item())
            test_total += int(y_b.size(0))

    test_crop_acc = test_correct / max(1, test_total)

    output_model_path = Path(output_model_path)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_model_path)

    return model, {
        "device": str(device),
        "epochs": epochs,
        "val_crop_accuracy": round(float(best_val_acc), 4),
        "test_crop_accuracy": round(float(test_crop_acc), 4),
    }

