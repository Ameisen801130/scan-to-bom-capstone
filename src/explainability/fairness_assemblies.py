"""Robustheits- & Subgruppen-Auswertung auf den 16 Baugruppen-TEST-Szenen.

Wertet die finalen Produktionsmodelle (`models/production/top_best.pt` und
`models/production/side_best.pt`) inkl. 2-Kamera-Fusion auf dem TEST-Split aus:
- Recall & Zählfehler je Steinklasse (`LEGO 2x2`, `LEGO 4x2`, `LEGO 6x1`)
- Recall & Zählfehler je Steinfarbe
- Recall aufgeschlüsselt nach Sichtbarkeit (`sichtbar` / `teilweise verdeckt` / `verdeckt`)
- Maximale Recall-Differenzen zwischen Klassen & zwischen Farben
- Explizite Analyse der Farbe-Klasse-Kopplung im Datensatz

Speichert:
- `reports/fairness_assemblies.json`
- `reports/figures/fairness_assemblies.png`
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

from src.bom.fusion import fuse_bom_max
from src.models.torchvision_nms_patch import apply_torchvision_nms_patch

SEED = 42
CLASS_IDS = (0, 1, 2)
CLASS_NAMES = {0: "LEGO 2x2", 1: "LEGO 4x2", 2: "LEGO 6x1"}


def _iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def _yolo_line_to_xyxy(
    cx: float, cy: float, bw: float, bh: float, img_w: int, img_h: int
) -> Tuple[float, float, float, float]:
    x1 = (cx - bw / 2.0) * img_w
    y1 = (cy - bh / 2.0) * img_h
    x2 = (cx + bw / 2.0) * img_w
    y2 = (cy + bh / 2.0) * img_h
    return (x1, y1, x2, y2)


def _normalize_visibility(vis_raw: str, is_hidden: bool = False) -> str:
    if is_hidden:
        return "verdeckt"
    v = str(vis_raw or "").strip().lower()
    if "hidden" in v or v == "verdeckt":
        return "verdeckt"
    if "part" in v or "teil" in v or "occlud" in v:
        return "teilweise verdeckt"
    return "sichtbar"


def _match_predictions_to_gt(
    gt_boxes: List[Dict[str, Any]],
    pred_boxes: List[Dict[str, Any]],
    iou_thr: float = 0.50,
) -> List[bool]:
    """Greedy-Matching je Klasse mit IoU >= 0,50 (liefert pro GT-Box True/False)."""
    matched_gt = [False] * len(gt_boxes)
    used_pred = [False] * len(pred_boxes)

    # Nach Konfidenz absteigend matchen
    pred_order = sorted(range(len(pred_boxes)), key=lambda i: -pred_boxes[i]["conf"])
    for pi in pred_order:
        pb = pred_boxes[pi]
        best_gi = -1
        best_iou = iou_thr
        for gi, gb in enumerate(gt_boxes):
            if matched_gt[gi] or gb["class_id"] != pb["class_id"]:
                continue
            ov = _iou_xyxy(gb["xyxy"], pb["xyxy"])
            if ov >= best_iou:
                best_iou = ov
                best_gi = gi
        if best_gi >= 0:
            matched_gt[best_gi] = True
            used_pred[pi] = True

    return matched_gt


def run_fairness_assemblies(conf: float = 0.25, iou_thr: float = 0.50) -> Dict[str, Any]:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    apply_torchvision_nms_patch()

    root = Path(__file__).resolve().parents[2]
    raw_dir = root / "data" / "raw_assemblies"
    manifest = json.loads(
        (root / "reports" / "final_split_manifest.json").read_text(encoding="utf-8")
    )
    test_sids = list(manifest["splits"]["test"])

    top_model = YOLO(str(root / "models" / "production" / "top_best.pt"))
    side_model = YOLO(str(root / "models" / "production" / "side_best.pt"))

    # Zähler pro Ansicht (top, side)
    view_stats: Dict[str, Dict[str, Dict[str, Counter]]] = {
        v: {
            "by_class": defaultdict(Counter),
            "by_color": defaultdict(Counter),
            "by_visibility": defaultdict(Counter),
        }
        for v in ("top", "side")
    }
    view_count_err = {v: defaultdict(int) for v in ("top", "side")}

    # Zähler für Fusion (Stückzahl-Ebene je Klasse)
    fusion_by_class = defaultdict(Counter)
    color_class_matrix: Dict[str, Counter] = defaultdict(Counter)

    for sid in test_sids:
        sdir = raw_dir / sid
        sc = json.loads((sdir / "scene.json").read_text(encoding="utf-8"))

        # Inventar & Zuordnung component_id -> (class_id, color_name)
        inv_by_id: Dict[str, Dict[str, Any]] = {}
        expected_class_counts = Counter()
        for item in sc.get("inventory", []):
            cid = int(item["class_id"])
            col = str(item.get("color_name", "unbekannt")).strip().lower()
            qty = int(item.get("quantity", 1))
            expected_class_counts[cid] += qty
            color_class_matrix[col][CLASS_NAMES[cid]] += qty
            comp_id = item.get("component_id")
            if comp_id is not None:
                inv_by_id[str(comp_id)] = {"class_id": cid, "color": col}

        pred_counts_per_view: Dict[str, Dict[int, int]] = {}

        for view_key, short_v, model_obj in (
            ("top_down", "top", top_model),
            ("side", "side", side_model),
        ):
            vinfo = sc["views"][view_key]
            img_p = sdir / vinfo["image"]
            lbl_p = sdir / vinfo["label"]
            img = cv2.imread(str(img_p))
            img_h, img_w = img.shape[:2]

            # GT-Boxen aus scene.json + .txt lesen
            gt_boxes: List[Dict[str, Any]] = []
            txt_lines = [
                ln.strip().split()
                for ln in lbl_p.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            bricks_meta = vinfo.get("bricks", [])
            for bi, parts in enumerate(txt_lines):
                cid = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                bmeta = bricks_meta[bi] if bi < len(bricks_meta) else {}
                comp_id = str(bmeta.get("component_id", ""))
                col = str(
                    bmeta.get("color_name")
                    or inv_by_id.get(comp_id, {}).get("color", "unbekannt")
                ).strip().lower()
                vis = _normalize_visibility(bmeta.get("visibility", "visible"), is_hidden=False)
                gt_boxes.append(
                    {
                        "class_id": cid,
                        "color": col,
                        "visibility": vis,
                        "xyxy": _yolo_line_to_xyxy(cx, cy, bw, bh, img_w, img_h),
                    }
                )

            # Verdeckte Komponenten (ohne Box in dieser Ansicht) für Sichtbarkeits-Statistik erfassen
            for hid in vinfo.get("hidden_component_ids", []):
                hinfo = inv_by_id.get(str(hid))
                if hinfo:
                    view_stats[short_v]["by_visibility"]["verdeckt"]["gt"] += 1

            # Vorhersagen holen
            res = model_obj.predict(
                source=str(img_p),
                imgsz=640,
                conf=conf,
                iou=0.45,
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False,
            )[0]
            pred_boxes: List[Dict[str, Any]] = []
            pred_cls_counts = Counter()
            if res.boxes is not None and len(res.boxes) > 0:
                for xyxy, cf, cl in zip(
                    res.boxes.xyxy.cpu().numpy(),
                    res.boxes.conf.cpu().numpy(),
                    res.boxes.cls.cpu().numpy(),
                ):
                    cid = int(round(float(cl)))
                    if cid not in CLASS_NAMES:
                        continue
                    pred_cls_counts[cid] += 1
                    pred_boxes.append(
                        {
                            "class_id": cid,
                            "conf": float(cf),
                            "xyxy": tuple(float(x) for x in xyxy),
                        }
                    )
            pred_counts_per_view[short_v] = {cid: pred_cls_counts[cid] for cid in CLASS_IDS}

            # IoU-Matching
            matched = _match_predictions_to_gt(gt_boxes, pred_boxes, iou_thr=iou_thr)
            gt_cls_counts = Counter()
            for gb, is_tp in zip(gt_boxes, matched):
                cname = CLASS_NAMES[gb["class_id"]]
                gt_cls_counts[gb["class_id"]] += 1
                view_stats[short_v]["by_class"][cname]["gt"] += 1
                view_stats[short_v]["by_class"][cname]["tp"] += int(is_tp)
                view_stats[short_v]["by_color"][gb["color"]]["gt"] += 1
                view_stats[short_v]["by_color"][gb["color"]]["tp"] += int(is_tp)
                view_stats[short_v]["by_visibility"][gb["visibility"]]["gt"] += 1
                view_stats[short_v]["by_visibility"][gb["visibility"]]["tp"] += int(is_tp)

            for cid in CLASS_IDS:
                cname = CLASS_NAMES[cid]
                view_count_err[short_v][cname] += abs(pred_cls_counts[cid] - gt_cls_counts[cid])

        # Fusion auf Stückzahl-Ebene je Klasse
        fused = fuse_bom_max(pred_counts_per_view["top"], pred_counts_per_view["side"])
        for cid in CLASS_IDS:
            cname = CLASS_NAMES[cid]
            exp_n = expected_class_counts[cid]
            pred_n = int(fused[cid])
            fusion_by_class[cname]["gt"] += exp_n
            fusion_by_class[cname]["found"] += min(exp_n, pred_n)
            fusion_by_class[cname]["count_error"] += abs(pred_n - exp_n)

    def _finalize_group(group_dict: Dict[str, Counter], err_dict: Dict[str, int] = None) -> Dict[str, Any]:
        out = {}
        for key in sorted(group_dict.keys()):
            gt_n = int(group_dict[key]["gt"])
            tp_n = int(group_dict[key].get("tp", group_dict[key].get("found", 0)))
            rec = round(tp_n / float(gt_n), 4) if gt_n > 0 else 0.0
            row = {"gt_bricks": gt_n, "found": tp_n, "recall": rec}
            if err_dict is not None:
                row["count_error_total"] = int(err_dict.get(key, 0))
                row["count_mae_per_scene"] = round(int(err_dict.get(key, 0)) / float(len(test_sids)), 4)
            elif "count_error" in group_dict[key]:
                ce = int(group_dict[key]["count_error"])
                row["count_error_total"] = ce
                row["count_mae_per_scene"] = round(ce / float(len(test_sids)), 4)
            out[key] = row
        return out

    top_cls = _finalize_group(view_stats["top"]["by_class"], view_count_err["top"])
    side_cls = _finalize_group(view_stats["side"]["by_class"], view_count_err["side"])
    fusion_cls = _finalize_group(fusion_by_class)

    top_col = _finalize_group(view_stats["top"]["by_color"])
    side_col = _finalize_group(view_stats["side"]["by_color"])

    top_vis = _finalize_group(view_stats["top"]["by_visibility"])
    side_vis = _finalize_group(view_stats["side"]["by_visibility"])

    def _max_recall_diff(d: Dict[str, Any]) -> float:
        vals = [v["recall"] for v in d.values() if v["gt_bricks"] > 0]
        return round(max(vals) - min(vals), 4) if len(vals) >= 2 else 0.0

    # Farbe-Klasse-Kopplung explizit dokumentieren
    coupled_colors = {}
    for col, c_counts in sorted(color_class_matrix.items()):
        classes_present = {k: int(v) for k, v in sorted(c_counts.items()) if v > 0}
        if len(classes_present) == 1:
            only_cls = next(iter(classes_present.keys()))
            coupled_colors[col] = {
                "only_class": only_cls,
                "count": classes_present[only_cls],
                "note": f"Farbe '{col}' kommt im Test-Split ausschließlich bei {only_cls} vor – Farbeffekt nicht vom Klasseneffekt trennbar.",
            }

    report = {
        "seed": SEED,
        "split": "test",
        "scene_count": len(test_sids),
        "iou_threshold": iou_thr,
        "eval_conf": conf,
        "models": {
            "top": "models/production/top_best.pt",
            "side": "models/production/side_best.pt",
        },
        "by_class": {
            "top": top_cls,
            "side": side_cls,
            "fusion": fusion_cls,
        },
        "by_color": {
            "top": top_col,
            "side": side_col,
        },
        "by_visibility": {
            "top": top_vis,
            "side": side_vis,
        },
        "max_recall_diff": {
            "classes_top": _max_recall_diff(top_cls),
            "classes_side": _max_recall_diff(side_cls),
            "classes_fusion": _max_recall_diff(fusion_cls),
            "colors_top": _max_recall_diff(top_col),
            "colors_side": _max_recall_diff(side_col),
        },
        "color_class_coupling": {
            "matrix": {col: dict(sorted(cnts.items())) for col, cnts in sorted(color_class_matrix.items())},
            "strictly_coupled_colors": coupled_colors,
            "warning": (
                "Bei Farben, die nur mit einer einzigen Steinklasse auftreten, lassen sich "
                "Farb- und Klasseneffekte statistisch nicht voneinander trennen."
            ),
        },
    }

    # Grafik erzeugen (3 Panels: Klasse, Farbe, Sichtbarkeit)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)

    # Panel 1: Recall je Klasse (Top, Side, Fusion)
    cls_labels = [CLASS_NAMES[c] for c in CLASS_IDS]
    x1 = np.arange(len(cls_labels))
    w = 0.26
    axes[0].bar(x1 - w, [top_cls.get(c, {}).get("recall", 0) * 100 for c in cls_labels], w, label="Top", color="#4C78A8")
    axes[0].bar(x1, [side_cls.get(c, {}).get("recall", 0) * 100 for c in cls_labels], w, label="Side", color="#F58518")
    axes[0].bar(x1 + w, [fusion_cls.get(c, {}).get("recall", 0) * 100 for c in cls_labels], w, label="Fusion", color="#1d1d1f")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(cls_labels)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Recall (%)")
    axes[0].set_title("Recall je Steinklasse (TEST)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    # Panel 2: Recall je Farbe (Top & Side)
    all_colors = sorted(set(top_col.keys()) | set(side_col.keys()))
    x2 = np.arange(len(all_colors))
    w2 = 0.36
    axes[1].bar(x2 - w2 / 2, [top_col.get(c, {}).get("recall", 0) * 100 for c in all_colors], w2, label="Top", color="#4C78A8")
    axes[1].bar(x2 + w2 / 2, [side_col.get(c, {}).get("recall", 0) * 100 for c in all_colors], w2, label="Side", color="#F58518")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(all_colors, rotation=30, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Recall (%)")
    axes[1].set_title("Recall je Farbe (Top & Side)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8)

    # Panel 3: Recall nach Sichtbarkeit
    vis_order = [v for v in ("sichtbar", "teilweise verdeckt", "verdeckt") if v in top_vis or v in side_vis]
    x3 = np.arange(len(vis_order))
    axes[2].bar(x3 - w2 / 2, [top_vis.get(v, {}).get("recall", 0) * 100 for v in vis_order], w2, label="Top", color="#4C78A8")
    axes[2].bar(x3 + w2 / 2, [side_vis.get(v, {}).get("recall", 0) * 100 for v in vis_order], w2, label="Side", color="#F58518")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(vis_order, fontsize=8.5)
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Recall (%)")
    axes[2].set_title("Recall nach Sichtbarkeit")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=8)

    fig.suptitle(f"Robustheit & Subgruppen-Analyse · 16 Baugruppen-TEST-Szenen (Seed {SEED})", fontweight="bold")
    fig.tight_layout()
    out_fig = root / "reports" / "figures" / "fairness_assemblies.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig)
    plt.close(fig)

    out_json = root / "reports" / "fairness_assemblies.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_fairness_assemblies(), indent=2, ensure_ascii=False))
