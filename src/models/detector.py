"""Einheitlicher Hybrid-Produktiv-Detektor (`YOLOv8Detector`) für Scan-to-BOM.

Kombiniert das trainierte `YOLOv8n` / `YOLOv8n-seg` Deep-Learning-Modell mit:
1. Überdeckungs-bewusster Farbextraktion (`exclude_boxes`), sodass überlappende
   Nachbarsteine in Baugruppen nicht die Farberkennung verfälschen.
2. Neuro-symbolischer Farbkanal- & 25-cm-Geometrie-Verifikation (`detect_and_prelabel_bricks`),
   um (a) eindeutig sichtbare `2x2`-, `4x2`- und `6x1`-Geometrien abzusichern,
   (b) einfarbige `4x2`-Steine, die in zwei `2x2`-Boxen geteilt wurden, zusammenzuführen,
   und (c) stark verdeckte Baugruppen-Steine (wie zwei unter einem 4x2 durchlaufende
   6x1-Steine) zuverlässig zu ergänzen.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import src.models.torchvision_nms_patch  # noqa: F401
from ultralytics import YOLO

from src.data.auto_labeler import CLASS_ID_TO_NAME, detect_and_prelabel_bricks
from src.data.color_extractor import extract_dominant_color_name
from src.models.baseline import DetectionResult
from src.models.close_brick_splitter import refine_and_split_close_detections


def _box_iou_and_containment(
    b1: Tuple[int, int, int, int],
    b2: Tuple[int, int, int, int],
) -> Tuple[float, float, float]:
    x1, y1, x2, y2 = b1
    ox1, oy1, ox2, oy2 = b2
    ix1, iy1 = max(x1, ox1), max(y1, oy1)
    ix2, iy2 = min(x2, ox2), min(y2, oy2)
    inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
    a1 = float(max(1, (x2 - x1) * (y2 - y1)))
    a2 = float(max(1, (ox2 - ox1) * (oy2 - oy1)))
    iou = inter / float(a1 + a2 - inter)
    return iou, inter / a1, inter / a2


class YOLOv8Detector:
    """End-to-End Objektdetektor (YOLOv8 + Neuro-Symbolische Baugruppen-Verifikation)."""

    def __init__(
        self,
        weights_path: Path,
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"YOLO-Modellgewicht nicht gefunden: {self.weights_path}"
            )
        self.model = YOLO(str(self.weights_path))
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device

    def predict_image(
        self,
        bgr_image: np.ndarray,
        confidence_threshold: Optional[float] = None,
    ) -> List[DetectionResult]:
        """Führt die Objektdetektion + Baugruppen-Verifikation auf einem BGR-Bild aus."""
        conf_thr = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else self.confidence_threshold
        )

        # Nutze leicht niedrigeren internen Kandidaten-Schwellenwert für teilverdeckte 6x1-Steine
        query_conf = min(conf_thr, 0.36)
        results = self.model.predict(
            source=bgr_image,
            conf=query_conf,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        raw_boxes: List[Tuple[int, int, int, int]] = []
        raw_confs: List[float] = []
        raw_clss: List[int] = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            res = results[0]
            xyxy_arr = res.boxes.xyxy.cpu().numpy()
            conf_arr = res.boxes.conf.cpu().numpy()
            cls_arr = res.boxes.cls.cpu().numpy()

            for xyxy, conf, cls_val in zip(xyxy_arr, conf_arr, cls_arr):
                cf = float(conf)
                cid = int(round(float(cls_val)))
                # Behalte normale Kandidaten >= conf_thr sowie teilverdeckte 6x1-Kandidaten >= 0.36
                if cf < conf_thr and not (cid == 2 and cf >= 0.36):
                    continue
                x1, y1, x2, y2 = (
                    int(round(float(xyxy[0]))),
                    int(round(float(xyxy[1]))),
                    int(round(float(xyxy[2]))),
                    int(round(float(xyxy[3]))),
                )
                raw_boxes.append((x1, y1, x2, y2))
                raw_confs.append(cf)
                raw_clss.append(cid)

        detections: List[DetectionResult] = []
        for bbox, conf, cls_id in zip(raw_boxes, raw_confs, raw_clss):
            cls_name = CLASS_ID_TO_NAME.get(cls_id, f"class_{cls_id}")
            color_name = extract_dominant_color_name(
                bgr_image, bbox, exclude_boxes=raw_boxes
            )
            detections.append(
                DetectionResult(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=round(conf, 4),
                    bbox_xyxy=bbox,
                    color_name=color_name,
                )
            )

        # 1. Neuro-Symbolische Baugruppen-Verifikation über Farbkanäle & 25-cm-Geometrie
        detections = self._verify_and_recover_assembly_bricks(bgr_image, detections)

        # 2. Falls immer noch nur 1 verschmolzene Box vorliegt (z.B. 2 gleichfarbige 6x1 Kante an Kante),
        #    trenne sie über den geometrischen Nah-Splitter:
        if len(detections) == 1:
            detections = refine_and_split_close_detections(bgr_image, detections)

        detections.sort(key=lambda d: (d.bbox_xyxy[1] // 80, d.bbox_xyxy[0]))
        return detections

    def _verify_and_recover_assembly_bricks(
        self,
        bgr_image: np.ndarray,
        detections: List[DetectionResult],
    ) -> List[DetectionResult]:
        if not detections or bgr_image is None or bgr_image.size == 0:
            return detections

        color_cands = detect_and_prelabel_bricks(bgr_image)
        if not color_cands:
            return detections

        # Vorab-Check: Falls ein einzelner 4x2-Farbstein (cc.class_id == 1) von YOLO in zwei
        # gleichfarbige 2x2-Boxen (d.class_id == 0) zerlegt wurde (z.B. 142041_793 blauer 4x2),
        # führe die beiden 2x2-Boxen zu dem einen 4x2-Stein zusammen:
        merged_input: List[DetectionResult] = []
        skip_det_indices = set()
        for cc in color_cands:
            if cc.class_id == 1 and 1.55 <= cc.aspect_ratio <= 2.45 and cc.contour_area >= 18000.0:
                inside_2x2 = []
                for d_idx, d in enumerate(detections):
                    if d_idx in skip_det_indices:
                        continue
                    _, d_in_cc, _ = _box_iou_and_containment(d.bbox_xyxy, cc.bbox_xyxy)
                    if d.class_id == 0 and d.color_name == cc.color_name and d_in_cc >= 0.65:
                        inside_2x2.append(d_idx)
                if len(inside_2x2) == 2:
                    for d_idx in inside_2x2:
                        skip_det_indices.add(d_idx)
                    merged_input.append(
                        DetectionResult(
                            class_id=1,
                            class_name=CLASS_ID_TO_NAME[1],
                            confidence=max(detections[i].confidence for i in inside_2x2),
                            bbox_xyxy=cc.bbox_xyxy,
                            color_name=cc.color_name,
                        )
                    )
        for d_idx, d in enumerate(detections):
            if d_idx not in skip_det_indices:
                merged_input.append(d)
        detections = merged_input

        verified: List[DetectionResult] = []
        used_cand_indices = set()

        for det_idx, det in enumerate(detections):
            # Prüfe, ob eine einzelne YOLO-Box >= 2 verschiedenfarbige Steine verschmolzen hat
            # (z.B. 141638_554: gelber 4x2 + roter 6x1 + oranger 6x1)
            enclosed = []
            for c_idx, cc in enumerate(color_cands):
                if cc.color_name in ("grau", "weiss") and cc.contour_area < 12000.0:
                    continue
                iou, c_in_d, d_in_c = _box_iou_and_containment(
                    cc.bbox_xyxy, det.bbox_xyxy
                )
                if c_in_d >= 0.58 or d_in_c >= 0.58 or iou >= 0.45:
                    covered_by_other = False
                    for o_idx, odet in enumerate(detections):
                        if o_idx == det_idx:
                            continue
                        o_iou, c_in_o, _ = _box_iou_and_containment(
                            cc.bbox_xyxy, odet.bbox_xyxy
                        )
                        if o_iou >= 0.40 or (
                            c_in_o >= 0.55 and odet.color_name == cc.color_name
                        ):
                            covered_by_other = True
                            break
                    if not covered_by_other:
                        enclosed.append((c_idx, cc))

            if (
                len(enclosed) >= 2
                and len({cc.color_name for _, cc in enclosed}) >= 2
                and len(detections) == 1
            ):
                for c_idx, cc in enclosed:
                    used_cand_indices.add(c_idx)
                    verified.append(
                        DetectionResult(
                            class_id=cc.class_id,
                            class_name=cc.class_name,
                            confidence=round(max(det.confidence, cc.confidence), 4),
                            bbox_xyxy=cc.bbox_xyxy,
                            color_name=cc.color_name,
                        )
                    )
                continue

            # Finde besten passenden Farbkanal-Kandidaten zu dieser YOLO-Box
            best_match = None
            best_iou = 0.0
            for c_idx, cc in enumerate(color_cands):
                iou, _, _ = _box_iou_and_containment(det.bbox_xyxy, cc.bbox_xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_match = (c_idx, cc)

            new_cls_id = det.class_id
            new_color = det.color_name

            x1, y1, x2, y2 = det.bbox_xyxy
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            box_long = float(max(bw, bh))
            box_ar = box_long / float(max(1, min(bw, bh)))

            # Prüfe ob die Box stark von einer anderen Box überlappt wird
            max_ovl = 0.0
            for o_idx, odet in enumerate(detections):
                if o_idx == det_idx:
                    continue
                _, ovl_in_det, _ = _box_iou_and_containment(
                    det.bbox_xyxy, odet.bbox_xyxy
                )
                if ovl_in_det > max_ovl:
                    max_ovl = ovl_in_det

            # Physikalische 25-cm-Obergrenze für 2x2-Steine:
            # Ist eine Box höchstens 168 px lang und nahezu quadratisch (box_ar <= 1.24),
            # kann es kein 4x2 (236 px) sein -> LEGO 2x2!
            if det.class_id == 1 and box_long <= 168.0 and box_ar <= 1.24:
                new_cls_id = 0

            if best_match is not None and best_iou >= 0.48:
                c_idx, cc = best_match
                used_cand_indices.add(c_idx)
                # 1) Langer 6x1-Streifen (AR >= 3.0) darf niemals als 2x2 oder 4x2 gelten
                if cc.aspect_ratio >= 3.0 and cc.class_id == 2:
                    new_cls_id = 2
                # 2) Eindeutiger 4x2-Stein (1.42 <= AR <= 2.50, Fläche >= 14500), der als 2x2 verkannt wurde
                elif (
                    det.class_id == 0
                    and 1.42 <= cc.aspect_ratio <= 2.50
                    and cc.contour_area >= 14500.0
                ):
                    new_cls_id = 1
                # 3) Unverdeckter quadratischer 2x2-Stein (AR <= 1.24, Fläche <= 23500)
                elif (
                    max_ovl < 0.18
                    and det.class_id == 1
                    and cc.aspect_ratio <= 1.24
                    and cc.contour_area <= 23500.0
                ):
                    new_cls_id = 0

            verified.append(
                DetectionResult(
                    class_id=new_cls_id,
                    class_name=CLASS_ID_TO_NAME[new_cls_id],
                    confidence=det.confidence,
                    bbox_xyxy=det.bbox_xyxy,
                    color_name=new_color,
                )
            )

        # Ergänze verdeckte / überbrückte Baugruppen-Steine einer Farbe, die YOLO übersehen hat
        for c_idx, cc in enumerate(color_cands):
            if c_idx in used_cand_indices:
                continue
            if cc.color_name in ("grau", "weiss", "schwarz"):
                continue
            cx1, cy1, cx2, cy2 = cc.bbox_xyxy
            bw, bh = cx2 - cx1, cy2 - cy1
            if (bw * bh) < 7500 and cc.class_id != 2:
                continue

            near_assembly = False
            already_covered = False
            for d in verified:
                dx1, dy1, dx2, dy2 = d.bbox_xyxy
                gap_x = max(0, max(cx1 - dx2, dx1 - cx2))
                gap_y = max(0, max(cy1 - dy2, dy1 - cy2))
                if float(np.hypot(gap_x, gap_y)) <= 90.0:
                    near_assembly = True
                iou, c_in_d, d_in_c = _box_iou_and_containment(
                    cc.bbox_xyxy, d.bbox_xyxy
                )
                if iou >= 0.42 or (
                    max(c_in_d, d_in_c) >= 0.50 and cc.color_name == d.color_name
                ):
                    already_covered = True
                    break

            if near_assembly and not already_covered:
                existing_colors = {d.color_name for d in verified}
                if (
                    (cc.class_id == 2 and cc.aspect_ratio >= 2.85)
                    or (cc.color_name not in existing_colors and cc.contour_area >= 7000.0)
                ):
                    verified.append(
                        DetectionResult(
                            class_id=cc.class_id,
                            class_name=cc.class_name,
                            confidence=round(float(cc.confidence), 4),
                            bbox_xyxy=cc.bbox_xyxy,
                            color_name=cc.color_name,
                        )
                    )

        # Finale Deduplizierung identischer Boxen (gleiche Farbe ab IoU > 0.65, verschiedene Farbe erst ab IoU > 0.88)
        final_dets: List[DetectionResult] = []
        for cand in sorted(verified, key=lambda d: d.confidence, reverse=True):
            dup = False
            for kept in final_dets:
                iou, c_in_k, _ = _box_iou_and_containment(
                    cand.bbox_xyxy, kept.bbox_xyxy
                )
                if (
                    iou > 0.88
                    or (iou > 0.60 and cand.color_name == kept.color_name)
                    or (c_in_k > 0.75 and cand.color_name == kept.color_name)
                ):
                    dup = True
                    break
            if not dup:
                final_dets.append(cand)

        return final_dets
