"""Geometrie- & Machine-Learning-Baseline für Baustein 2 (ML / DL).

Warum diese Baseline?
In Phase 1 unterscheiden sich die drei Zielklassen (`LEGO 2x2`, `LEGO 4x2`,
`LEGO 6x1`) rein über ihre geometrische Grundform (theoretisches Seitenverhältnis
1:1 vs. 2:1 vs. 6:1). Diese Baseline kombiniert:
1. Klassische OpenCV-Vordergrundsegmentierung (`segment_foreground_mask`) zur
   Lokalisierung einzelner Steine im Gesamtbild.
2. Rotationsinvariante geometrische Merkmalsextraktion aus jeder Kontur bzw.
   jedem Stein-Ausschnitt:
   - `aspect_ratio`: Verhältnis Länge / Breite des minimalen Hüllrechtecks (`minAreaRect`)
   - `norm_area`: Konturfläche normiert auf die Gesamtbildfläche
   - `solidity`: Verhältnis aus Konturfläche und Fläche der konvexen Hülle
   - `extent`: Verhältnis aus Konturfläche und Fläche des Hüllrechtecks
   - `perimeter_ratio`: Umfang normiert auf die Wurzel der Fläche (`P / sqrt(A)`)
3. Einen überwachten Scikit-Learn-Klassifikator (`RandomForestClassifier`),
   der anhand der Trainingsdaten lernt, aus diesen 5 rein geometrischen
   Merkmalen (100 % farbunabhängig!) den Bausteintyp vorherzusagen.

Vorteile für das KI-Engineering-Projekt & Fachgespräch:
- Erfüllt verbindlich die Anforderung einer einfachen, interpretierbaren Baseline.
- Liefert exakt dieselbe Ausgabestruktur (Bounding Boxen, Klassen, Konfidenzen)
  wie YOLOv8n und kann daher mit denselben Objekt- und Stücklisten-Metriken
  verglichen werden.
- Dient in Baustein 5 (Explainable AI) als ideale Grundlage für eine exakte
  SHAP-Analyse (`TreeExplainer`) der geometrischen Formmerkmale.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.data.auto_labeler import CLASS_ID_TO_NAME, segment_foreground_mask
from src.data.color_extractor import extract_dominant_color_name
from src.data.validate import parse_yolo_label_file

FEATURE_NAMES: List[str] = [
    "aspect_ratio",
    "norm_area",
    "solidity",
    "extent",
    "perimeter_ratio",
]


@dataclass
class DetectionResult:
    """Einheitliches Detektions-Datenmodell für Baseline und YOLOv8n."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    color_name: str = "unbekannt"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_geometric_features_from_contour(
    contour: np.ndarray,
    image_area: float,
) -> np.ndarray:
    """Berechnet die 5 rotationsinvarianten Geometrie-Features einer Kontur."""
    area = max(1.0, float(cv2.contourArea(contour)))
    perimeter = max(1.0, float(cv2.arcLength(contour, True)))

    rect = cv2.minAreaRect(contour)
    (_, _), (rw, rh), _ = rect
    short_side = max(1.0, float(min(rw, rh)))
    long_side = max(1.0, float(max(rw, rh)))

    aspect_ratio = long_side / short_side
    norm_area = (area / max(1.0, image_area)) * 1000.0

    hull = cv2.convexHull(contour)
    hull_area = max(1.0, float(cv2.contourArea(hull)))
    solidity = min(1.0, area / hull_area)

    rect_area = max(1.0, long_side * short_side)
    extent = min(1.0, area / rect_area)

    perimeter_ratio = perimeter / np.sqrt(area)

    return np.array(
        [aspect_ratio, norm_area, solidity, extent, perimeter_ratio],
        dtype=np.float32,
    )


def extract_features_from_ground_truth_box(
    bgr_image: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
) -> np.ndarray:
    """Extrahiert die 5 Geometrie-Features innerhalb einer annotierten Trainings-Box."""
    img_h, img_w = bgr_image.shape[:2]
    image_area = float(img_h * img_w)
    x1, y1, x2, y2 = bbox_xyxy
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)

    fg_mask = segment_foreground_mask(bgr_image)
    roi_mask = fg_mask[y1:y2, x1:x2]
    contours, _ = cv2.findContours(
        roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        largest_cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_cnt) >= 100.0:
            return extract_geometric_features_from_contour(largest_cnt, image_area)

    # Fallback: Rechteck-Kontur der Box selbst nutzen
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    box_cnt = np.array(
        [[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32
    )
    return extract_geometric_features_from_contour(box_cnt, image_area)


class GeometricBaselineDetector:
    """Zweistufiges Baseline-Modell (OpenCV-Segmentierung + Scikit-Learn Random Forest)."""

    def __init__(self, random_seed: int = 42, n_estimators: int = 100) -> None:
        self.random_seed = random_seed
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            random_state=random_seed,
            class_weight="balanced",
        )
        self.is_fitted = False

    def fit_on_yolo_split(self, images_dir: Path, labels_dir: Path) -> Dict[str, Any]:
        """Trainiert den Random-Forest-Klassifikator auf den Ground-Truth-Boxen des Train-Splits."""
        x_list: List[np.ndarray] = []
        y_list: List[int] = []

        for img_path in sorted(images_dir.glob("*.jpg")):
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            boxes, errors = parse_yolo_label_file(lbl_path)
            if errors or not boxes:
                continue

            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            img_h, img_w = bgr.shape[:2]

            for cls_id, cx, cy, bw, bh in boxes:
                x1 = int((cx - bw / 2.0) * img_w)
                y1 = int((cy - bh / 2.0) * img_h)
                x2 = int((cx + bw / 2.0) * img_w)
                y2 = int((cy + bh / 2.0) * img_h)
                feats = extract_features_from_ground_truth_box(
                    bgr, (x1, y1, x2, y2)
                )
                x_list.append(feats)
                y_list.append(int(cls_id))

        if not x_list:
            raise RuntimeError(f"Keine Trainingsinstanzen in {images_dir} gefunden.")

        x_mat = np.vstack(x_list)
        y_vec = np.array(y_list, dtype=np.int64)
        self.classifier.fit(x_mat, y_vec)
        self.is_fitted = True

        train_acc = float(self.classifier.score(x_mat, y_vec))
        importances = {
            name: round(float(imp), 4)
            for name, imp in zip(FEATURE_NAMES, self.classifier.feature_importances_)
        }
        return {
            "num_training_instances": len(y_list),
            "train_accuracy_on_boxes": round(train_acc, 4),
            "feature_importances": importances,
        }

    def predict_image(
        self,
        bgr_image: np.ndarray,
        confidence_threshold: float = 0.40,
        min_area_px: int = 500,
    ) -> List[DetectionResult]:
        """Lokalisiert und klassifiziert alle LEGO-Steine in einem BGR-Gesamtbild."""
        if not self.is_fitted:
            raise RuntimeError("Baseline-Modell wurde noch nicht trainiert (fit).")

        img_h, img_w = bgr_image.shape[:2]
        image_area = float(img_h * img_w)
        max_area_px = image_area * 0.25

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
            feats = extract_geometric_features_from_contour(cnt, image_area).reshape(
                1, -1
            )
            probs = self.classifier.predict_proba(feats)[0]
            best_idx = int(np.argmax(probs))
            cls_id = int(self.classifier.classes_[best_idx])
            conf = float(probs[best_idx])

            if conf < confidence_threshold:
                continue

            pad = 4
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(img_w, x + bw + pad)
            y2 = min(img_h, y + bh + pad)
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

        from src.models.close_brick_splitter import refine_and_split_close_detections
        detections = refine_and_split_close_detections(bgr_image, detections)
        detections.sort(key=lambda d: (d.bbox_xyxy[1] // 80, d.bbox_xyxy[0]))
        return detections

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "classifier": self.classifier,
                "random_seed": self.random_seed,
                "feature_names": FEATURE_NAMES,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "GeometricBaselineDetector":
        payload = joblib.load(path)
        inst = cls(random_seed=int(payload.get("random_seed", 42)))
        inst.classifier = payload["classifier"]
        inst.is_fitted = True
        return inst

