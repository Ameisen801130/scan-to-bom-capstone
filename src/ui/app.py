"""Produktive Streamlit-Applikation im minimalistischen Apple-Monochrom-Design.

Highlights:
- Schwarz/Weiß Apple-Cupertino-Designsystem (Frosted Glass Bento-Cards,
  San-Francisco/Helvetica-Typografie, subtile Lichtkanten).
- Interaktive Micro-Animationen: Alle Buttons und Bento-Cards vergrößern sich
  beim Drüberfahren mit der Maus (`cubic-bezier(0.16, 1, 0.3, 1)` Hover-Zoom
  mit sanftem Ambient-Glow).
- Marken-Integration: genau eine Logo-Vorlage (`assets/brand_logo.png`)
  im App-Header und auf der visuellen Stückliste (UI & PDF).
- Echtzeit-60-Hz-MJPEG-Kamerastream (Port 8504) + präzise Trennung eng
  aneinanderliegender `6x1`-Bausteine (`close_brick_splitter.py`).
"""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

import gc
import importlib
import src.data.auto_labeler as _al_mod
import src.data.camera as _cam_mod
import src.data.color_extractor as _ce_mod
import src.data.shared_camera_hub as _hub_mod
import src.models.detector as _det_mod
import src.visualization.exploded_view as _exp_mod
import src.visualization.pdf_export as _pdf_mod

importlib.reload(_cam_mod)
importlib.reload(_ce_mod)
importlib.reload(_al_mod)
importlib.reload(_hub_mod)
importlib.reload(_det_mod)
importlib.reload(_exp_mod)
importlib.reload(_pdf_mod)

from src.bom.generator import draw_detections_overlay, generate_bom
from src.data.camera import (
    DEFAULT_CONFIG_PATH,
    load_config,
)
from src.data.litra_glow import LitraGlowController
from src.data.shared_camera_hub import SHARED_CAMERA_PORT, SharedCameraHub
from src.models.baseline import GeometricBaselineDetector
from src.models.detector import YOLOv8Detector
from src.monitoring.logger import log_prediction_event, read_prediction_logs
from src.visualization.brand_assets import get_brand_logo_path
from src.visualization.exploded_view import render_bw_exploded_view
from src.visualization.pdf_export import export_bom_to_pdf

_STB_ICON_PATH = Path("/home/phwt/Desktop/STB/assets/stb_app_icon.png")

st.set_page_config(
    page_title="Scan-to-BOM",
    page_icon=str(_STB_ICON_PATH) if _STB_ICON_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

LIVE_MJPEG_PORT = SHARED_CAMERA_PORT


def _img_to_base64(path: Optional[Path]) -> str:
    if path is None or not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _flatten_html(html: str) -> str:
    """Entfernt Einrückungen/Zeilenumbrüche, damit Markdown das HTML nicht als Codeblock rendert."""
    return "".join(line.strip() for line in html.splitlines())


def _logo_img_tag(logo_b64: str, height_px: int) -> str:
    """Erzeugt das <img>-Tag für die einzige Logo-Vorlage (leer, falls nicht vorhanden)."""
    if not logo_b64:
        return ""
    return (
        f'<img src="data:image/png;base64,{logo_b64}" alt="Logo" '
        f'style="height:{height_px}px; width:auto; object-fit:contain; border-radius:10px;" />'
    )


def _inject_apple_monochrome_css() -> None:
    """Injiziert das helle, minimalistische Apple-Monochrom-Design inkl. Button-Hover-Scale."""
    st.markdown(
        """
        <style>
        /* Grundlegendes Apple Light Monochrome Theme */
        .stApp {
            background: linear-gradient(180deg, #ffffff 0%, #f5f5f7 100%) !important;
            color: #1d1d1f !important;
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", Arial, sans-serif !important;
        }

        [data-testid="stSidebar"] {
            background: rgba(255, 255, 255, 0.92) !important;
            backdrop-filter: blur(24px) !important;
            border-right: 1px solid rgba(0, 0, 0, 0.08) !important;
        }

        [data-testid="stSidebar"] * {
            color: #1d1d1f;
        }

        /* Alle primären & sekundären Buttons im Apple Pill-Design mit Hover-Zoom! */
        div.stButton > button,
        div.stDownloadButton > button {
            border-radius: 980px !important;
            padding: 0.65rem 1.4rem !important;
            font-weight: 600 !important;
            font-size: 0.94rem !important;
            letter-spacing: -0.01em !important;
            transition: transform 0.28s cubic-bezier(0.16, 1, 0.3, 1),
                        box-shadow 0.28s cubic-bezier(0.16, 1, 0.3, 1),
                        background-color 0.22s ease !important;
        }

        /* Primäre / aktive Buttons: Tiefschwarz mit weißer Schrift */
        div.stButton > button[kind="primary"],
        div.stButton > button[data-testid="stBaseButton-primary"],
        div.stDownloadButton > button {
            background: #1d1d1f !important;
            color: #ffffff !important;
            border: 1.5px solid #1d1d1f !important;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.16) !important;
        }

        div.stButton > button[kind="primary"] p,
        div.stButton > button[data-testid="stBaseButton-primary"] p,
        div.stDownloadButton > button p {
            color: #ffffff !important;
        }

        div.stButton > button[kind="primary"]:hover,
        div.stButton > button[data-testid="stBaseButton-primary"]:hover,
        div.stDownloadButton > button:hover {
            transform: scale(1.045) translateY(-2px) !important;
            background: #000000 !important;
            color: #ffffff !important;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.24) !important;
        }

        /* Sekundäre / inaktive Buttons: Helles Weiß mit feinem Rahmen */
        div.stButton > button[kind="secondary"],
        div.stButton > button[data-testid="stBaseButton-secondary"] {
            background: #ffffff !important;
            color: #6e6e73 !important;
            border: 1.5px solid rgba(0, 0, 0, 0.14) !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04) !important;
        }

        div.stButton > button[kind="secondary"] p,
        div.stButton > button[data-testid="stBaseButton-secondary"] p {
            color: #6e6e73 !important;
        }

        div.stButton > button[kind="secondary"]:hover,
        div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
            transform: scale(1.045) translateY(-2px) !important;
            background: #f5f5f7 !important;
            color: #1d1d1f !important;
            border-color: rgba(0, 0, 0, 0.30) !important;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.09) !important;
        }

        div.stButton > button[kind="secondary"]:hover p,
        div.stButton > button[data-testid="stBaseButton-secondary"]:hover p {
            color: #1d1d1f !important;
        }

        div.stButton > button:active,
        div.stDownloadButton > button:active {
            transform: scale(0.98) translateY(0px) !important;
        }

        /* Bento Metric Cards im hellen Apple-Design mit Hover-Zoom */
        [data-testid="stMetric"] {
            background: #ffffff !important;
            border: 1px solid rgba(0, 0, 0, 0.08) !important;
            border-radius: 18px !important;
            padding: 18px 22px !important;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.04) !important;
            transition: transform 0.32s cubic-bezier(0.16, 1, 0.3, 1),
                        border-color 0.32s ease,
                        box-shadow 0.32s ease !important;
        }

        [data-testid="stMetric"]:hover {
            transform: scale(1.03) translateY(-3px) !important;
            border-color: rgba(0, 0, 0, 0.22) !important;
            box-shadow: 0 14px 30px rgba(0, 0, 0, 0.10) !important;
        }

        [data-testid="stMetricLabel"] {
            color: #6e6e73 !important;
            font-size: 0.78rem !important;
            text-transform: uppercase !important;
            letter-spacing: 0.08em !important;
            font-weight: 600 !important;
        }

        [data-testid="stMetricValue"] {
            color: #1d1d1f !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
        }

        /* Tabs im hellen Apple Segmented-Control Stil */
        .stTabs [data-baseweb="tab-list"] {
            background: rgba(0, 0, 0, 0.05) !important;
            border: 1px solid rgba(0, 0, 0, 0.07) !important;
            border-radius: 980px !important;
            padding: 5px 6px !important;
            gap: 6px !important;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 980px !important;
            color: #6e6e73 !important;
            font-weight: 500 !important;
            padding: 8px 18px !important;
            transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
        }

        .stTabs [data-baseweb="tab"]:hover {
            transform: scale(1.03) !important;
            color: #1d1d1f !important;
        }

        .stTabs [aria-selected="true"] {
            background: #ffffff !important;
            color: #1d1d1f !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.10) !important;
        }

        /* Helle Apple-Style Stücklisten-Karte (BOM Sheet) */
        .apple-bom-card {
            background: #ffffff;
            border: 1px solid rgba(0, 0, 0, 0.10);
            border-radius: 22px;
            padding: 24px 26px;
            box-shadow: 0 12px 36px rgba(0, 0, 0, 0.07);
            margin-bottom: 18px;
        }

        .apple-bom-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid rgba(0, 0, 0, 0.10);
            padding-bottom: 16px;
            margin-bottom: 18px;
        }

        .apple-bom-header img {
            height: 44px;
            width: auto;
            object-fit: contain;
            transition: transform 0.3s ease;
        }

        .apple-bom-header img:hover {
            transform: scale(1.05);
        }

        .apple-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.88rem;
            margin-top: 8px;
            margin-bottom: 18px;
        }

        .apple-table th {
            text-align: left;
            color: #6e6e73;
            font-size: 0.73rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            padding: 10px 12px;
            border-bottom: 1px solid rgba(0, 0, 0, 0.12);
        }

        .apple-table td {
            padding: 12px 12px;
            color: #1d1d1f;
            border-bottom: 1px solid rgba(0, 0, 0, 0.06);
            transition: background-color 0.2s ease, transform 0.2s ease;
        }

        .apple-table tr:hover td {
            background: rgba(0, 0, 0, 0.03);
        }

        .apple-pill {
            display: inline-block;
            background: #1d1d1f;
            color: #ffffff;
            font-weight: 700;
            border-radius: 980px;
            padding: 2px 11px;
            font-size: 0.80rem;
        }

        .apple-pill-outline {
            display: inline-block;
            background: #f5f5f7;
            color: #1d1d1f;
            border: 1px solid rgba(0, 0, 0, 0.16);
            border-radius: 980px;
            padding: 2px 10px;
            font-size: 0.78rem;
        }

        div[role="radiogroup"] {
            flex-wrap: nowrap !important;
            gap: 1.5rem !important;
        }

        /* Radio-Buttons (Signalquelle etc.): Text & ausgewählter Punkt immer Tiefschwarz */
        [data-testid="stRadio"] label,
        [data-testid="stRadio"] label p,
        [data-testid="stRadio"] label span,
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        div[role="radiogroup"] label,
        div[role="radiogroup"] label p,
        div[role="radiogroup"] label span {
            color: #1d1d1f !important;
        }

        [data-testid="stRadio"] input[type="radio"] {
            accent-color: #1d1d1f !important;
        }

        div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {
            border-color: #1d1d1f !important;
            background-color: #ffffff !important;
        }

        div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) > div:first-child {
            border-color: #1d1d1f !important;
            background-color: #1d1d1f !important;
        }

        div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) > div:first-child > div {
            background-color: #ffffff !important;
        }

        /* Selectbox (Aktive KI-Pipeline etc.): Heller Hintergrund + dunkle Schrift auch bei Browser-Dark-Mode */
        [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            background-color: #ffffff !important;
            color: #1d1d1f !important;
            border: 1px solid rgba(0, 0, 0, 0.16) !important;
            border-radius: 12px !important;
        }

        [data-testid="stSelectbox"] [data-baseweb="select"] * {
            color: #1d1d1f !important;
        }

        [data-testid="stSelectbox"] svg {
            fill: #1d1d1f !important;
        }

        [data-baseweb="popover"] [data-baseweb="menu"],
        [data-baseweb="popover"] ul[role="listbox"] {
            background-color: #ffffff !important;
            border: 1px solid rgba(0, 0, 0, 0.12) !important;
        }

        [data-baseweb="popover"] li[role="option"] {
            background-color: #ffffff !important;
            color: #1d1d1f !important;
        }

        [data-baseweb="popover"] li[role="option"]:hover,
        [data-baseweb="popover"] li[role="option"][aria-selected="true"] {
            background-color: #f5f5f7 !important;
            color: #1d1d1f !important;
        }

        /* Slider (Beleuchtung etc.): Regler, aktiver Balken & Wert immer Schwarz statt Orange */
        [data-testid="stSlider"] [role="slider"] {
            background-color: #1d1d1f !important;
            border-color: #1d1d1f !important;
        }

        [data-testid="stSlider"] [data-testid="stThumbValue"] {
            color: #1d1d1f !important;
        }

        [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
            background-color: #1d1d1f !important;
        }

        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"] {
            color: #515154 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _check_occlusion_or_uncertainty_warnings(detections: List[Any]) -> List[str]:
    """Prüft, ob Steine stark verdeckt sind oder eine unsichere Konfidenz aufweisen."""
    nominal_areas = {0: 13940.0, 1: 27199.0, 2: 22178.0}
    warnings: List[str] = []

    for i, d in enumerate(detections):
        x1, y1, x2, y2 = d.bbox_xyxy
        area_i = max(1.0, float((x2 - x1) * (y2 - y1)))

        # Berechne maximale Überdeckung durch andere Steine in der Baugruppe
        max_overlap_ratio = 0.0
        for j, other in enumerate(detections):
            if i == j:
                continue
            ox1, oy1, ox2, oy2 = other.bbox_xyxy
            ix1, iy1 = max(x1, ox1), max(y1, oy1)
            ix2, iy2 = min(x2, ox2), min(y2, oy2)
            inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
            overlap_ratio = inter / area_i
            if overlap_ratio > max_overlap_ratio:
                max_overlap_ratio = overlap_ratio

        nom_area = nominal_areas.get(int(d.class_id), 20000.0)
        vis_ratio = area_i / nom_area

        if float(d.confidence) < 0.78 or max_overlap_ratio >= 0.28 or vis_ratio < 0.62:
            reason = (
                f"Konfidenz {float(d.confidence) * 100:.0f}%"
                if float(d.confidence) < 0.78
                else f"zu ~{max(int(max_overlap_ratio * 100), int((1.0 - min(1.0, vis_ratio)) * 100))}% verdeckt"
            )
            warnings.append(
                f"<b>Stein #{i + 1} ({d.class_name} · {d.color_name})</b> ist {reason}. "
                f"Bitte die Baugruppe gedreht oder gewendet aufnehmen, damit "
                f"<b>Stein #{i + 1}</b> besser sichtbar ist."
            )
    return warnings


def _render_apple_bom_html(
    bom: Dict[str, Any],
    logo_b64: str,
) -> str:
    """Rendert die Stückliste als helle Bento-Card mit den Spalten Pos-Nr., Bauteil, Nennmaß, Farbe, Menge, Konfidenz."""
    rows = bom.get("positions_by_variant") or bom.get("positions_by_geometry", [])
    rows_html = ""
    for row in rows:
        color_val = str(row.get("color") or row.get("color_summary") or "-").upper()
        rows_html += (
            f"<tr>"
            f"<td>{int(row['pos']):02d}</td>"
            f"<td style='font-weight:600; color:#1d1d1f;'>{row['class_name']}</td>"
            f"<td style='color:#6e6e73;'>{row.get('dimensions_mm', '-')}</td>"
            f"<td><span class='apple-pill-outline'>{color_val}</span></td>"
            f"<td style='white-space:nowrap; font-weight:600; color:#1d1d1f;'>{row['quantity']} {row.get('unit', 'Stk.')}</td>"
            f"<td style='color:#515154;'>{row.get('mean_confidence', 0.0) * 100:.1f}%</td>"
            f"</tr>"
        )

    if not rows_html:
        rows_html = (
            "<tr><td colspan='6' style='text-align:center; color:#6e6e73; padding:18px;'>"
            "Keine Bauteile im aktuellen Sichtfeld erkannt."
            "</td></tr>"
        )

    return _flatten_html(f"""
    <div class="apple-bom-card">
        <div class="apple-bom-header" style="justify-content:center;">
            <div style="text-align:center; width:100%; font-size:1.05rem; font-weight:700; color:#000000; letter-spacing:-0.01em;">
                {bom.get('bom_id', 'BOM')}
            </div>
        </div>

        <table class="apple-table">
            <thead>
                <tr>
                    <th>Pos-Nr.</th>
                    <th>Bauteil</th>
                    <th>Nennmaß</th>
                    <th>Farbe</th>
                    <th>Menge</th>
                    <th>Konfidenz</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>

        <div style="display:flex; justify-content:space-between; font-size:0.74rem; color:#6e6e73; padding-top:6px;">
            <span>DEEFHOLFT FUTURE ROBOTICS · EDGE AI VERIFIED</span>
            <span>SCAN-TO-BOM</span>
        </div>
    </div>
    """)


@st.cache_resource
def get_live_camera_service(hub_version: int = 7) -> SharedCameraHub:
    """Verbindet mit dem gemeinsamen Dual-Kamera-Hub (Port 8503) und führt bei Update Hot-Reload aus."""
    _ = hub_version
    for obj in gc.get_objects():
        if type(obj).__name__ == "SharedCameraHub":
            try:
                obj.running = False
                if getattr(obj, "cam", None) is not None and getattr(obj.cam, "cap", None) is not None:
                    obj.cam.cap.release()
                if getattr(obj, "cap2", None) is not None:
                    obj.cap2.release()
                if getattr(obj, "server", None) is not None:
                    obj.server.shutdown()
                    obj.server.server_close()
            except Exception:
                pass
    time.sleep(0.25)
    return SharedCameraHub(port=LIVE_MJPEG_PORT)


@st.cache_resource
def load_production_models(weights_mtime: float = 0.0) -> Dict[str, Any]:
    """Lädt YOLOv8n, YOLOv8n-seg und die Geometrie-Baseline in den GPU-/RAM-Speicher."""
    _ = weights_mtime
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    models: Dict[str, Any] = {}

    yolo_pt = root / "models" / "production" / "best.pt"
    if yolo_pt.exists():
        models["yolov8n"] = YOLOv8Detector(
            weights_path=yolo_pt,
            confidence_threshold=float(cfg["api"].get("confidence_threshold", 0.50)),
            iou_threshold=float(cfg["api"].get("iou_threshold", 0.45)),
        )

    yolo_seg_pt = root / "models" / "production" / "best_seg.pt"
    if yolo_seg_pt.exists():
        models["yolov8n_seg"] = YOLOv8Detector(
            weights_path=yolo_seg_pt,
            confidence_threshold=float(cfg["api"].get("confidence_threshold", 0.50)),
            iou_threshold=float(cfg["api"].get("iou_threshold", 0.45)),
        )

    base_joblib = root / "models" / "baseline" / "geometric_rf_baseline.joblib"
    if base_joblib.exists():
        models["baseline_rf"] = GeometricBaselineDetector.load(base_joblib)

    return models


def main() -> None:
    _inject_apple_monochrome_css()
    if _STB_ICON_PATH.exists():
        icon_b64 = _img_to_base64(_STB_ICON_PATH)
        components.html(
            f"""
            <script>
            (function() {{
                try {{
                    const doc = window.parent.document;
                    const href = "data:image/png;base64,{icon_b64}";
                    ["icon", "shortcut icon", "apple-touch-icon"].forEach((rel) => {{
                        let el = doc.querySelector("link[rel='" + rel + "']");
                        if (!el) {{
                            el = doc.createElement("link");
                            el.rel = rel;
                            doc.head.appendChild(el);
                        }}
                        el.type = "image/png";
                        el.href = href;
                    }});
                }} catch (e) {{}}
            }})();
            </script>
            """,
            height=0,
        )

    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    yolo_pt = root / "models" / "production" / "best.pt"
    det_py = root / "src" / "models" / "detector.py"
    mtime = (yolo_pt.stat().st_mtime if yolo_pt.exists() else 0.0) + (
        det_py.stat().st_mtime if det_py.exists() else 0.0
    )
    models = load_production_models(weights_mtime=mtime)

    logo_b64 = _img_to_base64(get_brand_logo_path())
    deef_b64 = _img_to_base64(root / "assets" / "logo_deefholt.png")
    stb_b64 = _img_to_base64(root / "assets" / "logo_scan_to_bom.png")
    phwt_b64 = _img_to_base64(root / "assets" / "logo_phwt.png")

    # Top Hero Header: Deefholt links, Scan-to-BOM groß in der Mitte, PHWT rechts
    if deef_b64 and stb_b64 and phwt_b64:
        hero_inner_html = f"""
            <div style="display:flex; justify-content:flex-start; align-items:center;">
                <img src="data:image/png;base64,{deef_b64}" alt="Deefholt Future Robotics"
                     style="height:76px; width:auto; object-fit:contain; display:block;" />
            </div>
            <div style="display:flex; justify-content:center; align-items:center;">
                <img src="data:image/png;base64,{stb_b64}" alt="Scan-to-BOM"
                     style="height:98px; max-width:100%; width:auto; object-fit:contain; display:block;" />
            </div>
            <div style="display:flex; justify-content:flex-end; align-items:center;">
                <img src="data:image/png;base64,{phwt_b64}" alt="PHWT"
                     style="height:70px; width:auto; object-fit:contain; display:block;" />
            </div>
        """
        header_layout = "display:grid; grid-template-columns: 1fr 2fr 1fr; align-items:center; gap:20px;"
    else:
        hero_inner_html = (
            f'<img src="data:image/png;base64,{logo_b64}" alt="Logo" '
            'style="max-height:118px; max-width:100%; width:auto; height:auto; object-fit:contain; display:block;" />'
            if logo_b64
            else ""
        )
        header_layout = "display:flex; justify-content:center; align-items:center;"

    st.markdown(
        _flatten_html(f"""
        <div style="{header_layout}
                    background:#ffffff; border:1px solid rgba(0,0,0,0.08);
                    border-radius:24px; padding:20px 36px; margin-bottom:22px;
                    box-shadow:0 6px 24px rgba(0,0,0,0.05);">
            {hero_inner_html}
        </div>
        """),
        unsafe_allow_html=True,
    )

    default_conf = float(cfg["api"].get("confidence_threshold", 0.45))

    with st.sidebar:
        st.markdown("### Engine Parameter")
        model_choice = st.selectbox(
            "Aktive KI-Pipeline:",
            options=["yolov8n", "yolov8n_seg", "baseline_rf"],
            format_func=lambda k: {
                "yolov8n": "YOLOv8n Neural Engine (Detection · CUDA)",
                "yolov8n_seg": "YOLOv8n-seg Neural Engine (Segmentation · CUDA)",
                "baseline_rf": "Geometrie-Baseline (OpenCV + RF)",
            }.get(k, k),
        )

        st.divider()
        st.markdown("### Beleuchtung")
        litra = LitraGlowController()
        lighting_state_file = root / "configs" / "lighting_state.json"

        def _save_lighting_state(is_on_val: bool, bright_val: int, temp_val: int) -> None:
            try:
                lighting_state_file.parent.mkdir(parents=True, exist_ok=True)
                lighting_state_file.write_text(
                    json.dumps(
                        {
                            "is_on": bool(is_on_val),
                            "brightness": int(bright_val),
                            "temperature": int(temp_val),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass

        if "litra_state_loaded" not in st.session_state:
            saved_on, saved_bright, saved_temp = True, 75, 5000
            if lighting_state_file.exists():
                try:
                    _ls = json.loads(lighting_state_file.read_text(encoding="utf-8"))
                    saved_on = bool(_ls.get("is_on", True))
                    saved_bright = max(0, min(100, int(_ls.get("brightness", 75))))
                    saved_temp = max(2700, min(6500, int(_ls.get("temperature", 5000))))
                except Exception:
                    pass
            st.session_state["litra_is_on"] = saved_on
            st.session_state["litra_brightness"] = saved_bright
            st.session_state["litra_temp"] = saved_temp
            st.session_state["litra_state_loaded"] = True
            if litra.is_available():
                try:
                    litra.set_brightness(saved_bright)
                    litra.set_temperature(saved_temp)
                except Exception:
                    pass

        if litra.is_available():
            is_on = bool(st.session_state.get("litra_is_on", True))
            lcol1, lcol2 = st.columns(2)
            with lcol1:
                if st.button(
                    "Licht EIN",
                    type="primary" if is_on else "secondary",
                    use_container_width=True,
                    key="litra_on_btn",
                ):
                    try:
                        litra.turn_on()
                        st.session_state["litra_is_on"] = True
                        _save_lighting_state(
                            True,
                            int(st.session_state.get("litra_brightness", 75)),
                            int(st.session_state.get("litra_temp", 5000)),
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Litra Fehler: {exc}")
            with lcol2:
                if st.button(
                    "Licht AUS",
                    type="primary" if not is_on else "secondary",
                    use_container_width=True,
                    key="litra_off_btn",
                ):
                    try:
                        litra.turn_off()
                        st.session_state["litra_is_on"] = False
                        _save_lighting_state(
                            False,
                            int(st.session_state.get("litra_brightness", 75)),
                            int(st.session_state.get("litra_temp", 5000)),
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Litra Fehler: {exc}")

            litra_bright = st.slider(
                "Helligkeit (%)",
                min_value=0,
                max_value=100,
                value=int(st.session_state.get("litra_brightness", 75)),
                step=5,
                key="litra_bright_slider",
            )
            if litra_bright != st.session_state.get("litra_brightness"):
                st.session_state["litra_brightness"] = litra_bright
                _save_lighting_state(
                    bool(st.session_state.get("litra_is_on", True)),
                    litra_bright,
                    int(st.session_state.get("litra_temp", 5000)),
                )
                try:
                    litra.set_brightness(litra_bright)
                except Exception as exc:
                    st.error(f"Litra Helligkeit Fehler: {exc}")

            litra_temp = st.slider(
                "Farbtemperatur (K)",
                min_value=2700,
                max_value=6500,
                value=int(st.session_state.get("litra_temp", 5000)),
                step=100,
                key="litra_temp_slider",
            )
            if litra_temp != st.session_state.get("litra_temp"):
                st.session_state["litra_temp"] = litra_temp
                _save_lighting_state(
                    bool(st.session_state.get("litra_is_on", True)),
                    int(st.session_state.get("litra_brightness", 75)),
                    litra_temp,
                )
                try:
                    litra.set_temperature(litra_temp)
                except Exception as exc:
                    st.error(f"Litra Temperatur Fehler: {exc}")
        else:
            st.caption("Beleuchtung nicht angeschlossen.")

    tab_scan, tab_models, tab_drift, tab_xai = st.tabs(
        [
            "01 · Live-Scanner & Stückliste",
            "02 · Modellvergleich (MLflow)",
            "03 · Monitoring & Drift",
            "04 · Trustworthy AI (XAI)",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE-SCANNER & STÜCKLISTE
    # =========================================================================
    with tab_scan:
        source_mode = st.radio(
            "Signalquelle:",
            options=[
                "Live-Kamera",
                "Drift-Datensatz",
                "Bilddatei importieren (JPEG / PNG)",
            ],
            horizontal=True,
        )

        selected_bgr: Optional[np.ndarray] = None
        source_label = "demo"

        if source_mode.startswith("Live-Kamera"):
            cam_service = get_live_camera_service()
            col_live, col_action = st.columns([1.65, 0.85])
            with col_live:
                st.markdown("##### DUAL LIVE VIEWPORT")
                default_zoom1 = int(
                    cfg.get("camera", {}).get("controls", {}).get("zoom_absolute", 185)
                )
                default_zoom2 = 100
                default_bright1 = 100
                default_bright2 = 100
                zoom_state_file = root / "configs" / "camera_zoom_state.json"
                if zoom_state_file.exists():
                    try:
                        _zs = json.loads(zoom_state_file.read_text(encoding="utf-8"))
                        default_zoom1 = max(100, min(400, int(_zs.get("cam1", default_zoom1))))
                        default_zoom2 = max(100, min(400, int(_zs.get("cam2", default_zoom2))))
                        default_bright1 = max(50, min(150, int(_zs.get("cam1_bright", 100))))
                        default_bright2 = max(50, min(150, int(_zs.get("cam2_bright", 100))))
                    except Exception:
                        pass
                components.html(
                    f"""
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; width:100%; align-items:start;">
                        <!-- KAMERA 1: TOP-DOWN + ECHTZEIT-ZOOMREGLER -->
                        <div style="display:flex; flex-direction:column; gap:8px; width:100%;">
                            <div style="position:relative; width:100%; background:#000000; border-radius:16px; overflow:hidden;
                                        border:1px solid rgba(255,255,255,0.18); box-shadow:0 12px 32px rgba(0,0,0,0.65);">
                                <div style="position:absolute; top:8px; left:10px; z-index:5; background:rgba(10,10,12,0.82);
                                            color:#4ade80; font-family:-apple-system,sans-serif; font-size:11px; font-weight:700;
                                            padding:3px 9px; border-radius:999px; border:1px solid rgba(255,255,255,0.2);">
                                    ● KAMERA 1 · TOP-DOWN (C920)
                                </div>
                                <img id="mjpeg_live1" src="" style="width:100%; height:auto; display:block;" alt="Kamera 1 Live-Stream..." />
                            </div>
                            <div style="display:flex; flex-direction:column; gap:6px; padding:8px 12px; box-sizing:border-box; width:100%;
                                        background:#ffffff; border:1px solid rgba(0,0,0,0.10); border-radius:12px;
                                        font-family:-apple-system,BlinkMacSystemFont,sans-serif;">
                                <div style="display:flex; align-items:center; gap:10px; width:100%;">
                                    <span style="font-size:12px; font-weight:600; color:#1d1d1f; min-width:64px;">Zoom</span>
                                    <input id="cam1_zoom_slider" type="range" min="100" max="400" step="5" value="{default_zoom1}"
                                           style="flex:1; accent-color:#1d1d1f; cursor:pointer; margin:0;" />
                                    <span id="cam1_zoom_label" style="font-size:12px; font-weight:600; color:#515154; min-width:36px; text-align:right;">{default_zoom1}%</span>
                                </div>
                                <div style="display:flex; align-items:center; gap:10px; width:100%;">
                                    <span style="font-size:12px; font-weight:600; color:#1d1d1f; min-width:64px;">Helligkeit</span>
                                    <input id="cam1_bright_slider" type="range" min="50" max="150" step="2" value="{default_bright1}"
                                           style="flex:1; accent-color:#1d1d1f; cursor:pointer; margin:0;" />
                                    <span id="cam1_bright_label" style="font-size:12px; font-weight:600; color:#515154; min-width:36px; text-align:right;">{default_bright1}%</span>
                                </div>
                            </div>
                        </div>

                        <!-- KAMERA 2: SEITENANSICHT (C930e) + ECHTZEIT-ZOOMREGLER -->
                        <div style="display:flex; flex-direction:column; gap:8px; width:100%;">
                            <div style="position:relative; width:100%; background:#000000; border-radius:16px; overflow:hidden;
                                        border:1px solid rgba(255,255,255,0.18); box-shadow:0 12px 32px rgba(0,0,0,0.65);">
                                <div style="position:absolute; top:8px; left:10px; z-index:5; background:rgba(10,10,12,0.82);
                                            color:#38bdf8; font-family:-apple-system,sans-serif; font-size:11px; font-weight:700;
                                            padding:3px 9px; border-radius:999px; border:1px solid rgba(255,255,255,0.2);">
                                    ● KAMERA 2 · SEITENANSICHT (C930e)
                                </div>
                                <img id="mjpeg_live2" src="" style="width:100%; height:auto; display:block;" alt="Kamera 2 Live-Stream..." />
                            </div>
                            <div style="display:flex; flex-direction:column; gap:6px; padding:8px 12px; box-sizing:border-box; width:100%;
                                        background:#ffffff; border:1px solid rgba(0,0,0,0.10); border-radius:12px;
                                        font-family:-apple-system,BlinkMacSystemFont,sans-serif;">
                                <div style="display:flex; align-items:center; gap:10px; width:100%;">
                                    <span style="font-size:12px; font-weight:600; color:#1d1d1f; min-width:64px;">Zoom</span>
                                    <input id="cam2_zoom_slider" type="range" min="100" max="400" step="5" value="{default_zoom2}"
                                           style="flex:1; accent-color:#1d1d1f; cursor:pointer; margin:0;" />
                                    <span id="cam2_zoom_label" style="font-size:12px; font-weight:600; color:#515154; min-width:36px; text-align:right;">{default_zoom2}%</span>
                                </div>
                                <div style="display:flex; align-items:center; gap:10px; width:100%;">
                                    <span style="font-size:12px; font-weight:600; color:#1d1d1f; min-width:64px;">Helligkeit</span>
                                    <input id="cam2_bright_slider" type="range" min="50" max="150" step="2" value="{default_bright2}"
                                           style="flex:1; accent-color:#1d1d1f; cursor:pointer; margin:0;" />
                                    <span id="cam2_bright_label" style="font-size:12px; font-weight:600; color:#515154; min-width:36px; text-align:right;">{default_bright2}%</span>
                                </div>
                            </div>
                        </div>
                    </div>
                    <script>
                        let host = "";
                        try {{
                            host = window.parent.location.hostname;
                        }} catch (e) {{}}
                        if (!host) {{
                            host = window.location.hostname || "192.168.70.149";
                        }}
                        document.getElementById("mjpeg_live1").src = "http://" + host + ":{LIVE_MJPEG_PORT}/stream.mjpg?t=" + Date.now();
                        document.getElementById("mjpeg_live2").src = "http://" + host + ":{LIVE_MJPEG_PORT}/stream2.mjpg?t=" + Date.now();

                        function bindCameraControl(sliderId, labelId, endpoint, keyName) {{
                            const slider = document.getElementById(sliderId);
                            const label = document.getElementById(labelId);
                            let lastSent = 0;
                            let pendingTimer = null;

                            function sendVal(val) {{
                                fetch("http://" + host + ":{LIVE_MJPEG_PORT}" + endpoint + "?val=" + encodeURIComponent(val), {{
                                    mode: "cors",
                                    cache: "no-store"
                                }}).catch(() => {{}});
                            }}

                            fetch("http://" + host + ":{LIVE_MJPEG_PORT}" + endpoint, {{ mode: "cors", cache: "no-store" }})
                                .then(r => r.json())
                                .then(d => {{
                                    if (d && d[keyName] !== undefined) {{
                                        slider.value = d[keyName];
                                        label.textContent = d[keyName] + "%";
                                    }}
                                }}).catch(() => {{}});

                            slider.addEventListener("input", () => {{
                                const val = slider.value;
                                label.textContent = val + "%";
                                const now = Date.now();
                                if (now - lastSent >= 50) {{
                                    lastSent = now;
                                    sendVal(val);
                                }} else {{
                                    clearTimeout(pendingTimer);
                                    pendingTimer = setTimeout(() => {{
                                        lastSent = Date.now();
                                        sendVal(slider.value);
                                    }}, 50);
                                }}
                            }});

                            slider.addEventListener("change", () => {{
                                clearTimeout(pendingTimer);
                                label.textContent = slider.value + "%";
                                sendVal(slider.value);
                            }});
                        }}

                        bindCameraControl("cam1_zoom_slider", "cam1_zoom_label", "/cam1/zoom", "zoom");
                        bindCameraControl("cam2_zoom_slider", "cam2_zoom_label", "/cam2/zoom", "zoom");
                        bindCameraControl("cam1_bright_slider", "cam1_bright_label", "/cam1/brightness", "brightness");
                        bindCameraControl("cam2_bright_slider", "cam2_bright_label", "/cam2/brightness", "brightness");
                    </script>
                    """,
                    height=398,
                )
            with col_action:
                st.markdown("##### Optische Erfassung & Stückliste")
                st.markdown(
                    "<div style='color:#515154; font-size:0.92rem; line-height:1.55; margin-bottom:18px;'>"
                    "Positioniere Einzelteile oder Baugruppe im Zielrahmen"
                    "</div>",
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Live-Frame scannen & Stückliste generieren",
                    type="primary",
                    use_container_width=True,
                ):
                    frame = cam_service.get_frame()
                    if frame is None:
                        time.sleep(0.3)
                        frame = cam_service.get_frame()
                    if frame is not None:
                        st.session_state["last_scanned_bgr"] = frame
                        st.session_state["last_scanned_source"] = "live_webcam_c920"
                    else:
                        st.error("Kamera initialisiert noch – bitte erneut klicken.")

            if "last_scanned_bgr" in st.session_state:
                selected_bgr = st.session_state["last_scanned_bgr"]
                source_label = st.session_state.get("last_scanned_source", "live_webcam_c920")

        elif source_mode.startswith("Drift"):
            test_imgs = sorted(
                (root / "data" / "processed" / "yolo" / "images" / "test").glob("*.jpg")
            )
            drift_imgs = sorted((root / "data" / "drift_scenarios").glob("*.jpg"))
            all_demo_imgs = test_imgs + drift_imgs
            if all_demo_imgs:
                chosen_path = st.selectbox(
                    "Prüfszene auswählen:",
                    options=all_demo_imgs,
                    format_func=lambda p: f"[{p.parent.name.upper()}]  {p.name}",
                )
                selected_bgr = cv2.imread(str(chosen_path))
                source_label = f"dataset:{chosen_path.name}"

        else:
            up = st.file_uploader("Bilddatei auswählen:", type=["jpg", "jpeg", "png"])
            if up is not None:
                raw_bytes = np.frombuffer(up.read(), dtype=np.uint8)
                selected_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
                source_label = f"upload:{up.name}"

        if selected_bgr is not None and model_choice in models:
            st.markdown("<hr style='border-color:rgba(0,0,0,0.10); margin:24px 0;'/>", unsafe_allow_html=True)
            detector = models[model_choice]
            t0 = time.perf_counter()
            if model_choice in ("yolov8n", "yolov8n_seg"):
                detections = detector.predict_image(
                    selected_bgr, confidence_threshold=default_conf
                )
            else:
                detections = detector.predict_image(selected_bgr)
            infer_ms = (time.perf_counter() - t0) * 1000.0

            bom = generate_bom(
                detections=detections,
                model_name=model_choice,
                inference_time_ms=infer_ms,
            )
            overlay_bgr = draw_detections_overlay(selected_bgr, detections)

            log_prediction_event(
                bgr_image=selected_bgr,
                detections=detections,
                bom_data=bom,
                model_name=model_choice,
                inference_time_ms=infer_ms,
                source=f"streamlit:{source_label}",
            )

            st.metric("Bauteile Gesamt", f"{bom['total_parts']} Stk.")

            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
            col_img, col_exp = st.columns(2)
            with col_img:
                st.markdown("##### Detektions-Analyse")
                st.image(
                    cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
                    use_container_width=True,
                )

            with col_exp:
                st.markdown("##### Explosionszeichnung")
                exp_h = int(round(1600 * (overlay_bgr.shape[0] / max(1, overlay_bgr.shape[1]))))
                exp_h = max(820, min(1250, exp_h))
                exploded_bgr = render_bw_exploded_view(bom, width_px=1600, height_px=exp_h)
                cv2.rectangle(exploded_bgr, (0, 0), (1599, exp_h - 1), (212, 212, 220), 2)
                st.image(
                    cv2.cvtColor(exploded_bgr, cv2.COLOR_BGR2RGB),
                    use_container_width=True,
                )

            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            st.markdown("##### Stückliste")
            st.markdown(
                _render_apple_bom_html(bom, logo_b64),
                unsafe_allow_html=True,
            )

            tmp_pdf = Path(tempfile.gettempdir()) / f"{bom['bom_id']}.pdf"
            export_bom_to_pdf(
                bom_data=bom,
                output_pdf_path=tmp_pdf,
                annotated_bgr_image=overlay_bgr,
            )
            st.download_button(
                label="Stückliste als DIN-A4 PDF exportieren",
                data=tmp_pdf.read_bytes(),
                file_name=f"{bom['bom_id']}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )

    # =========================================================================
    # TAB 2: MODELLVERGLEICH & MLFLOW (BAUSTEIN 2)
    # =========================================================================
    with tab_models:
        st.subheader("Systematischer Modellvergleich auf dem ungesehenen Test-Split")
        comp_path = root / "reports" / "model_comparison.json"
        fig_comp = root / "reports" / "figures" / "model_comparison.png"

        if fig_comp.exists():
            st.image(str(fig_comp), use_container_width=True)

        if comp_path.exists():
            comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
            rows = []
            for m_key, m_info in comp_data.get("models", {}).items():
                tm = m_info["test_metrics"]
                rows.append(
                    {
                        "Modell": m_key,
                        "Beschreibung": m_info["description"],
                        "Test Precision": f"{tm['precision']:.2%}",
                        "Test Recall": f"{tm['recall']:.2%}",
                        "Test F1-Score": f"{tm['f1_score']:.2%}",
                        "Exakte BOM-Rate": f"{tm['exact_bom_match_rate']:.2%}",
                        "mAP@50": f"{tm.get('mAP50', 0.0):.2%}" if "mAP50" in tm else "-",
                        "Inferenzzeit (ms)": f"{tm['mean_inference_time_ms']:.1f} ms",
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 3: MONITORING & DRIFT-ANALYSE (BAUSTEIN 4)
    # =========================================================================
    with tab_drift:
        st.subheader("Input Drift (KS-Test) & Performance Drift auf `data/drift_scenarios/`")
        fig_drift = root / "reports" / "figures" / "drift_analysis.png"
        drift_json = root / "reports" / "drift_report.json"

        if fig_drift.exists():
            st.image(str(fig_drift), use_container_width=True)

        if drift_json.exists():
            drf = json.loads(drift_json.read_text(encoding="utf-8"))
            st.markdown("**Kolmogorov-Smirnov Input-Drift-Test ($\alpha = 0.05$):**")
            ks_rows = []
            for feat, f_stat in drf["input_drift_ks_test"]["features"].items():
                ks_rows.append(
                    {
                        "Bildmerkmal": feat,
                        "Referenz (Mean ± Std)": f"{f_stat['reference_mean']} ± {f_stat['reference_std']}",
                        "Drift-Szenario (Mean ± Std)": f"{f_stat['drift_mean']} ± {f_stat['drift_std']}",
                        "Rel. Verschiebung (%)": f"{f_stat['relative_shift_percent']:+.1f}%",
                        "KS-Statistik": f_stat["ks_statistic"],
                        "p-Wert": f_stat["p_value"],
                        "Signifikanter Drift": "JA (Alarm)" if f_stat["drift_detected"] else "Nein",
                    }
                )
            st.dataframe(ks_rows, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Live Prediction-Monitoring (`logs/predictions.jsonl`)")
        recent_logs = read_prediction_logs(limit=25)
        if recent_logs:
            st.dataframe(recent_logs[::-1], use_container_width=True, hide_index=True)
        else:
            st.info("Noch keine Vorhersage-Logs vorhanden.")

    # =========================================================================
    # TAB 4: TRUSTWORTHY AI – GRAD-CAM, SHAP & FAIRNESS (BAUSTEIN 5)
    # =========================================================================
    with tab_xai:
        st.subheader("1. Visuelle Erklärbarkeit: Grad-CAM auf LegoGeometryCNN")
        gradcam_fig = root / "reports" / "figures" / "gradcam_examples.png"
        if gradcam_fig.exists():
            st.image(str(gradcam_fig), use_container_width=True)

        st.divider()
        col_shap, col_fair = st.columns(2)
        with col_shap:
            st.subheader("2. Globale Merkmalsbedeutung (TreeSHAP)")
            shap_fig = root / "reports" / "figures" / "shap_feature_importance.png"
            if shap_fig.exists():
                st.image(str(shap_fig), use_container_width=True)

        with col_fair:
            st.subheader("3. Subgruppen-Fairness (Farbe & Geometrie)")
            fair_fig = root / "reports" / "figures" / "fairness_by_color_and_size.png"
            if fair_fig.exists():
                st.image(str(fair_fig), use_container_width=True)


if __name__ == "__main__":
    main()
