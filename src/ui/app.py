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
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

import gc
import importlib
import src.bom.fusion_status as _fs_mod
import src.data.auto_labeler as _al_mod
import src.data.camera as _cam_mod
import src.data.color_extractor as _ce_mod
import src.data.shared_camera_hub as _hub_mod
import src.models.detector as _det_mod
import src.monitoring.drift as _drift_mod
import src.monitoring.logger as _log_mod
import src.visualization.exploded_view as _exp_mod
import src.visualization.pdf_export as _pdf_mod

importlib.reload(_fs_mod)
importlib.reload(_cam_mod)
importlib.reload(_ce_mod)
importlib.reload(_al_mod)
importlib.reload(_hub_mod)
importlib.reload(_det_mod)
importlib.reload(_drift_mod)
importlib.reload(_log_mod)
importlib.reload(_exp_mod)
importlib.reload(_pdf_mod)

from src.bom.fusion_status import (
    CLASS_IDS as FUSION_CLASS_IDS,
    CLASS_NAMES as FUSION_CLASS_NAMES,
    fuse_bom_with_status,
)
from src.bom.generator import draw_detections_overlay, generate_bom
from src.data.camera import (
    DEFAULT_CONFIG_PATH,
    load_config,
)
from src.data.color_extractor import extract_dominant_color_name
from src.data.litra_glow import LitraGlowController
from src.data.shared_camera_hub import SHARED_CAMERA_PORT, SharedCameraHub
from src.models.baseline import DetectionResult, GeometricBaselineDetector
from src.models.detector import YOLOv8Detector
from src.monitoring.drift import (
    apply_synthetic_drift,
    build_monitoring_reference,
    compute_image_features,
    evaluate_three_level_monitoring,
    update_reference_from_recent_logs,
)
from src.monitoring.logger import log_prediction_event, read_prediction_logs
from src.visualization.brand_assets import get_brand_logo_path
from src.visualization.exploded_view import render_bw_exploded_view
from src.visualization.pdf_export import export_bom_to_pdf

_STB_ICON_PATH = PROJECT_ROOT / "assets" / "stb_app_icon.png"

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


def _fig_to_base64(fig: Any) -> str:
    """Konvertiert eine Matplotlib-Figur in einen Base64-PNG-String."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _render_zoomable_image_b64(img_b64: str, key_id: str, alt: str = "Grafik") -> None:
    """Zeigt ein Bild an, das sich per Klick direkt im Vollbild-Overlay vergrößert (reines CSS)."""
    if not img_b64:
        return
    safe_id = f"stb_zoom_{key_id}"
    st.markdown(
        _flatten_html(f"""
        <div class="stb-zoom-wrap">
            <input type="checkbox" id="{safe_id}" class="stb-zoom-toggle" />
            <label for="{safe_id}" class="stb-zoom-thumb" title="Klicken zum Vergrößern">
                <img src="data:image/png;base64,{img_b64}" alt="{alt}" />
                <span class="stb-zoom-badge">🔍 Klicken zum Vergrößern</span>
            </label>
            <label for="{safe_id}" class="stb-zoom-overlay" title="Schließen">
                <img src="data:image/png;base64,{img_b64}" alt="{alt}" />
                <span class="stb-zoom-close">✕ Schließen</span>
            </label>
        </div>
        """),
        unsafe_allow_html=True,
    )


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

        /* Klick-zum-Vergrößern Lightbox für Diagramme & Matrizen (reines CSS) */
        .stb-zoom-toggle {
            display: none !important;
        }
        .stb-zoom-thumb {
            position: relative;
            display: block;
            cursor: zoom-in;
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(0, 0, 0, 0.08);
            background: #ffffff;
            transition: transform 0.22s ease, box-shadow 0.22s ease;
        }
        .stb-zoom-thumb:hover {
            transform: scale(1.01);
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.12);
        }
        .stb-zoom-thumb img {
            width: 100%;
            height: auto;
            display: block;
        }
        .stb-zoom-badge {
            position: absolute;
            right: 10px;
            bottom: 10px;
            background: rgba(29, 29, 31, 0.78);
            color: #ffffff !important;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 3px 9px;
            border-radius: 999px;
            opacity: 0.85;
            pointer-events: none;
        }
        .stb-zoom-overlay {
            display: none;
            position: fixed;
            inset: 0;
            z-index: 999999;
            background: rgba(15, 15, 18, 0.88);
            backdrop-filter: blur(8px);
            align-items: center;
            justify-content: center;
            flex-direction: column;
            padding: 24px;
            cursor: zoom-out;
        }
        .stb-zoom-toggle:checked ~ .stb-zoom-overlay {
            display: flex !important;
        }
        .stb-zoom-overlay img {
            max-width: 94vw;
            max-height: 86vh;
            width: auto;
            height: auto;
            border-radius: 12px;
            background: #ffffff;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.55);
        }
        .stb-zoom-close {
            margin-top: 14px;
            background: #ffffff;
            color: #1d1d1f !important;
            font-size: 0.85rem;
            font-weight: 700;
            padding: 6px 16px;
            border-radius: 999px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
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
        try:
            models["baseline_rf"] = GeometricBaselineDetector.load(base_joblib)
        except Exception:
            # scikit-learn Pickle-Inkompatibilität auf neueren Python/sklearn-Versionen abfangen
            pass

    return models


@st.cache_resource
def load_pilot_models(
    model_dir_name: str = "pilot",
    weights_mtime: float = 0.0,
) -> Dict[str, Any]:
    """Lädt Top- und Side-Modelle aus models/pilot/ oder models/candidate/."""
    _ = weights_mtime
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    pilot_models: Dict[str, Any] = {}

    conf_thr = float(cfg["api"].get("confidence_threshold", 0.50))
    iou_thr = float(cfg["api"].get("iou_threshold", 0.45))

    top_pt = root / "models" / model_dir_name / "top_best.pt"
    if top_pt.exists():
        pilot_models["top"] = YOLOv8Detector(
            weights_path=top_pt,
            confidence_threshold=conf_thr,
            iou_threshold=iou_thr,
        )

    side_pt = root / "models" / model_dir_name / "side_best.pt"
    if side_pt.exists():
        pilot_models["side"] = YOLOv8Detector(
            weights_path=side_pt,
            confidence_threshold=conf_thr,
            iou_threshold=iou_thr,
        )

    return pilot_models


def _predict_pilot_raw(
    detector: YOLOv8Detector,
    bgr_image: np.ndarray,
    confidence_threshold: float,
) -> List[DetectionResult]:
    """Führt reines YOLO ohne Top-Down-25cm-OpenCV-Heuristik aus (für Pilot Top & Side)."""
    results = detector.model.predict(
        source=bgr_image,
        conf=float(confidence_threshold),
        iou=detector.iou_threshold,
        imgsz=detector.imgsz,
        device=detector.device,
        verbose=False,
    )

    raw_boxes = []
    raw_confs = []
    raw_clss = []

    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        res = results[0]
        xyxy_arr = res.boxes.xyxy.cpu().numpy()
        conf_arr = res.boxes.conf.cpu().numpy()
        cls_arr = res.boxes.cls.cpu().numpy()

        for xyxy, conf, cls_val in zip(xyxy_arr, conf_arr, cls_arr):
            x1, y1, x2, y2 = (
                int(round(float(xyxy[0]))),
                int(round(float(xyxy[1]))),
                int(round(float(xyxy[2]))),
                int(round(float(xyxy[3]))),
            )
            raw_boxes.append((x1, y1, x2, y2))
            raw_confs.append(float(conf))
            raw_clss.append(int(round(float(cls_val))))

    detections: List[DetectionResult] = []
    for bbox, conf, cls_id in zip(raw_boxes, raw_confs, raw_clss):
        cls_name = FUSION_CLASS_NAMES.get(cls_id, f"class_{cls_id}")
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

    detections.sort(key=lambda d: (d.bbox_xyxy[1] // 80, d.bbox_xyxy[0]))
    return detections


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
        use_dual_pilot = st.toggle(
            "2 Kameras + Pilot-Modelle",
            value=True,
            key="use_dual_pilot_toggle",
        )
        dual_model_stage = "Pilot"
        if use_dual_pilot:
            dual_model_stage = st.radio(
                "Modellstand:",
                options=["Pilot", "Kandidat"],
                index=0,
                horizontal=True,
                key="dual_model_stage_radio",
            )
        pilot_conf = st.slider(
            "Erkennungsschwelle Pilot",
            min_value=0.15,
            max_value=0.90,
            value=0.25,
            step=0.05,
            key="pilot_det_conf_slider",
        )
        review_conf = st.slider(
            "Prüfschwelle Ampel",
            min_value=0.30,
            max_value=0.95,
            value=0.70,
            step=0.05,
            key="pilot_review_conf_slider",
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

    tab_scan, tab_models, tab_drift = st.tabs(
        [
            "01 · Live-Scanner & Stückliste",
            "02 · Modellvergleich",
            "03 · Monitoring & Drift",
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
                    if use_dual_pilot:
                        frame_top = cam_service.get_frame()
                        frame_side = cam_service.get_frame2()
                        if frame_top is None or frame_side is None:
                            time.sleep(0.3)
                            if frame_top is None:
                                frame_top = cam_service.get_frame()
                            if frame_side is None:
                                frame_side = cam_service.get_frame2()
                        if frame_top is None or frame_side is None:
                            missing = []
                            if frame_top is None:
                                missing.append("Kamera 1 (Top)")
                            if frame_side is None:
                                missing.append("Kamera 2 (Side)")
                            log_prediction_event(
                                bgr_image=None,
                                detections=[],
                                bom_data={"bom_id": "", "counts_by_class": {}},
                                model_name=f"{'candidate' if dual_model_stage == 'Kandidat' else 'pilot'}_fusion_top_side",
                                inference_time_ms=0.0,
                                source="streamlit:dual_live",
                                model_stage=dual_model_stage,
                                camera_missing=True,
                            )
                            st.error(
                                f"Kein Bild von {' und '.join(missing)} – Scan abgebrochen."
                            )
                        else:
                            st.session_state["last_dual_top_bgr"] = frame_top
                            st.session_state["last_dual_side_bgr"] = frame_side
                    else:
                        frame = cam_service.get_frame()
                        if frame is None:
                            time.sleep(0.3)
                            frame = cam_service.get_frame()
                        if frame is not None:
                            st.session_state["last_scanned_bgr"] = frame
                            st.session_state["last_scanned_source"] = "live_webcam_c920"
                        else:
                            st.error("Kamera initialisiert noch – bitte erneut klicken.")

            if not use_dual_pilot and "last_scanned_bgr" in st.session_state:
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

        if (
            source_mode.startswith("Live-Kamera")
            and use_dual_pilot
            and "last_dual_top_bgr" in st.session_state
            and "last_dual_side_bgr" in st.session_state
        ):
            stage_dir = "candidate" if dual_model_stage == "Kandidat" else "pilot"
            stage_top_pt = root / "models" / stage_dir / "top_best.pt"
            stage_side_pt = root / "models" / stage_dir / "side_best.pt"
            stage_mtime = (
                (stage_top_pt.stat().st_mtime if stage_top_pt.exists() else 0.0)
                + (stage_side_pt.stat().st_mtime if stage_side_pt.exists() else 0.0)
                + (det_py.stat().st_mtime if det_py.exists() else 0.0)
            )
            pilot_models = load_pilot_models(
                model_dir_name=stage_dir, weights_mtime=stage_mtime
            )
            if "top" not in pilot_models or "side" not in pilot_models:
                st.error(
                    f"Modelle nicht vollständig geladen "
                    f"(erwartet: models/{stage_dir}/top_best.pt und models/{stage_dir}/side_best.pt)."
                )
            else:
                st.markdown(
                    "<hr style='border-color:rgba(0,0,0,0.10); margin:24px 0;'/>",
                    unsafe_allow_html=True,
                )
                top_bgr = st.session_state["last_dual_top_bgr"]
                side_bgr = st.session_state["last_dual_side_bgr"]

                t0 = time.perf_counter()
                top_dets = _predict_pilot_raw(
                    pilot_models["top"], top_bgr, confidence_threshold=pilot_conf
                )
                top_ms = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                side_dets = _predict_pilot_raw(
                    pilot_models["side"], side_bgr, confidence_threshold=pilot_conf
                )
                side_ms = (time.perf_counter() - t1) * 1000.0
                infer_ms = top_ms + side_ms

                active_model_name = f"{stage_dir}_fusion_top_side"
                fusion = fuse_bom_with_status(
                    top_dets, side_dets, review_conf=review_conf
                )
                bom = generate_bom(
                    detections=fusion["detections"],
                    model_name=active_model_name,
                    inference_time_ms=infer_ms,
                )
                top_overlay_bgr = draw_detections_overlay(top_bgr, top_dets)
                side_overlay_bgr = draw_detections_overlay(side_bgr, side_dets)

                disagreement = any(
                    fusion["counts_top"][cid] != fusion["counts_side"][cid]
                    for cid in FUSION_CLASS_IDS
                )
                top_confs = [float(d.confidence) for d in top_dets]
                side_confs = [float(d.confidence) for d in side_dets]
                cameras_payload = {
                    "top": {
                        "image_stats": compute_image_features(top_bgr),
                        "mean_confidence": round(float(np.mean(top_confs)), 4) if top_confs else 0.0,
                        "min_confidence": round(float(np.min(top_confs)), 4) if top_confs else 0.0,
                        "total_parts": len(top_dets),
                        "counts_by_class": {
                            FUSION_CLASS_NAMES[cid]: fusion["counts_top"][cid]
                            for cid in FUSION_CLASS_IDS
                        },
                        "inference_time_ms": round(top_ms, 2),
                    },
                    "side": {
                        "image_stats": compute_image_features(side_bgr),
                        "mean_confidence": round(float(np.mean(side_confs)), 4) if side_confs else 0.0,
                        "min_confidence": round(float(np.min(side_confs)), 4) if side_confs else 0.0,
                        "total_parts": len(side_dets),
                        "counts_by_class": {
                            FUSION_CLASS_NAMES[cid]: fusion["counts_side"][cid]
                            for cid in FUSION_CLASS_IDS
                        },
                        "inference_time_ms": round(side_ms, 2),
                    },
                }

                log_prediction_event(
                    bgr_image=top_bgr,
                    detections=fusion["detections"],
                    bom_data=bom,
                    model_name=active_model_name,
                    inference_time_ms=infer_ms,
                    source="streamlit:dual_live",
                    model_stage=dual_model_stage,
                    ampel=fusion["ampel"],
                    disagreement=disagreement,
                    diff_side_minus_top=fusion.get(
                        "diff_side_minus_top", len(side_dets) - len(top_dets)
                    ),
                    cameras=cameras_payload,
                )

                is_green = fusion["ampel"] == "gruen"
                ampel_bg = "#ecfdf5" if is_green else "#fffbeb"
                ampel_border = "#16a34a" if is_green else "#d97706"
                ampel_dot = "#16a34a" if is_green else "#f59e0b"
                ampel_title = (
                    "AMPEL GRÜN · Plausibel"
                    if is_green
                    else "AMPEL GELB · Bitte prüfen"
                )
                reasons_html = "".join(
                    f"<li style='margin:3px 0; color:#1d1d1f;'>{reason}</li>"
                    for reason in fusion["gruende"]
                )
                st.markdown(
                    _flatten_html(f"""
                    <div style="background:{ampel_bg}; border:1.5px solid {ampel_border};
                                border-radius:16px; padding:16px 20px; margin-bottom:18px;">
                        <div style="display:flex; align-items:center; gap:10px;
                                    font-weight:700; font-size:1.0rem; color:#1d1d1f;">
                            <span style="width:14px; height:14px; border-radius:50%;
                                         background:{ampel_dot}; display:inline-block;"></span>
                            <span>{ampel_title}</span>
                            <span class="apple-pill-outline" style="margin-left:8px;">
                                Modell: {dual_model_stage} ({active_model_name})
                            </span>
                            <span style="margin-left:auto; font-size:0.82rem; font-weight:500;
                                         color:#515154;">Inferenz: {infer_ms:.1f} ms (Top {top_ms:.0f} / Side {side_ms:.0f})</span>
                        </div>
                        <ul style="margin:8px 0 0 22px; padding:0; font-size:0.92rem;">
                            {reasons_html}
                        </ul>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

                st.metric("Bauteile Gesamt", f"{bom['total_parts']} Stk.")

                st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
                col_top_img, col_side_img = st.columns(2)
                with col_top_img:
                    st.markdown("##### Kamera 1 · Top (Pilot)")
                    st.image(
                        cv2.cvtColor(top_overlay_bgr, cv2.COLOR_BGR2RGB),
                        use_container_width=True,
                    )
                with col_side_img:
                    st.markdown("##### Kamera 2 · Side (Pilot)")
                    st.image(
                        cv2.cvtColor(side_overlay_bgr, cv2.COLOR_BGR2RGB),
                        use_container_width=True,
                    )

                st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
                st.markdown("##### Kamera-Abgleich (Top vs. Side)")
                cmp_rows_html = "".join(
                    f"<tr>"
                    f"<td><strong>{FUSION_CLASS_NAMES[cid]}</strong></td>"
                    f"<td>{fusion['counts_top'][cid]}</td>"
                    f"<td>{fusion['counts_side'][cid]}</td>"
                    f"<td><span class='apple-pill'>{fusion['counts'][cid]}</span></td>"
                    f"</tr>"
                    for cid in FUSION_CLASS_IDS
                )
                st.markdown(
                    _flatten_html(f"""
                    <div class="apple-bom-card" style="padding:14px 20px;">
                        <table class="apple-table" style="margin:0;">
                            <thead>
                                <tr>
                                    <th>Klasse</th>
                                    <th>Top</th>
                                    <th>Side</th>
                                    <th>Stückliste</th>
                                </tr>
                            </thead>
                            <tbody>{cmp_rows_html}</tbody>
                        </table>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

                st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
                st.markdown("##### Explosionszeichnung")
                exp_h = int(
                    round(
                        1600
                        * (top_overlay_bgr.shape[0] / max(1, top_overlay_bgr.shape[1]))
                    )
                )
                exp_h = max(820, min(1250, exp_h))
                exploded_bgr = render_bw_exploded_view(
                    bom, width_px=1600, height_px=exp_h
                )
                cv2.rectangle(
                    exploded_bgr, (0, 0), (1599, exp_h - 1), (212, 212, 220), 2
                )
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
                    annotated_bgr_image=top_overlay_bgr,
                )
                st.download_button(
                    label="Stückliste als DIN-A4 PDF exportieren",
                    data=tmp_pdf.read_bytes(),
                    file_name=f"{bom['bom_id']}.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )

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
    # TAB 2: MODELLVERGLEICH (TEIL B)
    # =========================================================================
    with tab_models:
        st.subheader("1. Vergleich der 3 Pipelines auf denselben Validierungsdaten (VAL)")
        comp_path = root / "reports" / "model_comparison.json"
        if comp_path.exists():
            comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
            pipeline_order = [
                ("yolov8n_end_to_end", "YOLOv8n (Detection · Hauptmodell)"),
                ("yolov8n_seg_end_to_end", "YOLOv8n-seg (Segmentation · Vergleich)"),
                ("baseline_geometry_rf", "Geometrie-Baseline (OpenCV + Random Forest)"),
            ]
            val_rows = []
            for m_key, display_label in pipeline_order:
                m_info = comp_data.get("models", {}).get(m_key)
                if not m_info or "val_metrics" not in m_info:
                    continue
                vm = m_info["val_metrics"]
                val_rows.append(
                    {
                        "Pipeline": display_label,
                        "Precision": f"{vm['precision']:.1%}",
                        "Recall": f"{vm['recall']:.1%}",
                        "mAP@50": f"{vm['mAP50']:.1%}" if "mAP50" in vm else "—",
                        "Exakte Stücklisten-Rate": f"{vm['exact_bom_match_rate']:.1%}",
                        "Zählfehler / Szene": f"{vm.get('count_mae_per_image', 0.0):.2f}",
                        "Inferenzzeit (ms)": f"{vm['mean_inference_time_ms']:.1f} ms",
                    }
                )
            if val_rows:
                st.dataframe(val_rows, use_container_width=True, hide_index=True)
            st.info(
                "**Warum ist YOLOv8n unser Hauptmodell?** YOLOv8n erzielt im Vergleich zur "
                "Geometrie-Baseline (OpenCV + Random Forest) deutlich höhere Erkennungsraten "
                "(+36 %-Punkte Recall, +28 %-Punkte exakte Stücklisten-Rate) und halbiert die "
                "Zählfehler pro Szene – auch bei überlappenden Baugruppen und wechselndem Licht."
            )
        else:
            st.warning("`reports/model_comparison.json` nicht gefunden.")

        st.divider()
        st.subheader("2. Pilot (80 Szenen) vs. Kandidat (110 Szenen) auf VAL")
        final_val_path = root / "reports" / "final_val_comparison.json"
        if final_val_path.exists():
            fval = json.loads(final_val_path.read_text(encoding="utf-8"))
            all_val = fval.get("all_val", {})
            p_all = all_val.get("pilot", {})
            c_all = all_val.get("candidate", {})
            n_val = fval.get("all_val_scene_count", 17)
            st.caption(
                f"Datenbasis: + Daten 80 → 110 Szenen · Auswertung auf allen {n_val} VAL-Szenen "
                "(Test-Split unberührt)."
            )
            if p_all and c_all:
                pc_rows = [
                    {
                        "Ansicht / Modus": "Top-Kamera (Detektion)",
                        "Pilot (80 Szenen)": (
                            f"P {p_all['detection_metrics']['top']['precision']:.1%} · "
                            f"R {p_all['detection_metrics']['top']['recall']:.1%} · "
                            f"mAP50 {p_all['detection_metrics']['top']['map50']:.1%}"
                        ),
                        "Kandidat (110 Szenen)": (
                            f"P {c_all['detection_metrics']['top']['precision']:.1%} · "
                            f"R {c_all['detection_metrics']['top']['recall']:.1%} · "
                            f"mAP50 {c_all['detection_metrics']['top']['map50']:.1%}"
                        ),
                    },
                    {
                        "Ansicht / Modus": "Side-Kamera (Detektion)",
                        "Pilot (80 Szenen)": (
                            f"P {p_all['detection_metrics']['side']['precision']:.1%} · "
                            f"R {p_all['detection_metrics']['side']['recall']:.1%} · "
                            f"mAP50 {p_all['detection_metrics']['side']['map50']:.1%}"
                        ),
                        "Kandidat (110 Szenen)": (
                            f"P {c_all['detection_metrics']['side']['precision']:.1%} · "
                            f"R {c_all['detection_metrics']['side']['recall']:.1%} · "
                            f"mAP50 {c_all['detection_metrics']['side']['map50']:.1%}"
                        ),
                    },
                    {
                        "Ansicht / Modus": "Stückliste nur Top",
                        "Pilot (80 Szenen)": (
                            f"Exakt {p_all['bom_metrics']['top_only']['exact_bom_rate']:.1%} · "
                            f"Zählfehler {p_all['bom_metrics']['top_only']['count_mae_per_scene']:.2f}"
                        ),
                        "Kandidat (110 Szenen)": (
                            f"Exakt {c_all['bom_metrics']['top_only']['exact_bom_rate']:.1%} · "
                            f"Zählfehler {c_all['bom_metrics']['top_only']['count_mae_per_scene']:.2f}"
                        ),
                    },
                    {
                        "Ansicht / Modus": "Stückliste nur Side",
                        "Pilot (80 Szenen)": (
                            f"Exakt {p_all['bom_metrics']['side_only']['exact_bom_rate']:.1%} · "
                            f"Zählfehler {p_all['bom_metrics']['side_only']['count_mae_per_scene']:.2f}"
                        ),
                        "Kandidat (110 Szenen)": (
                            f"Exakt {c_all['bom_metrics']['side_only']['exact_bom_rate']:.1%} · "
                            f"Zählfehler {c_all['bom_metrics']['side_only']['count_mae_per_scene']:.2f}"
                        ),
                    },
                    {
                        "Ansicht / Modus": "2-Kamera-Fusion + Ampel",
                        "Pilot (80 Szenen)": (
                            f"Exakt {p_all['bom_metrics']['fusion_with_ampel']['exact_bom_rate']:.1%} · "
                            f"Zählfehler {p_all['bom_metrics']['fusion_with_ampel']['count_mae_per_scene']:.2f} · "
                            f"Gelb {p_all['bom_metrics']['fusion_with_ampel']['yellow_rate']:.1%} · "
                            f"Falsch-Grün {p_all['bom_metrics']['fusion_with_ampel']['false_green_count']}"
                        ),
                        "Kandidat (110 Szenen)": (
                            f"Exakt {c_all['bom_metrics']['fusion_with_ampel']['exact_bom_rate']:.1%} · "
                            f"Zählfehler {c_all['bom_metrics']['fusion_with_ampel']['count_mae_per_scene']:.2f} · "
                            f"Gelb {c_all['bom_metrics']['fusion_with_ampel']['yellow_rate']:.1%} · "
                            f"Falsch-Grün {c_all['bom_metrics']['fusion_with_ampel']['false_green_count']}"
                        ),
                    },
                ]
                st.dataframe(pc_rows, use_container_width=True, hide_index=True)
            st.info(
                "**Was haben die 30 zusätzlichen Szenen (80 → 110) gebracht?** "
                "Das **Top-Modell** verbesserte sich deutlich (+11,8 %-Punkte Recall, weniger Zählfehler). "
                "Das **Side-Modell** stoppte jedoch bereits bei Epoche 18 und war durch dunklere neue Side-Aufnahmen "
                "im Praxistest unruhiger – ein wichtiges Ergebnis, das zeigt, dass mehr Daten bei Licht-Shift "
                "nicht automatisch besser sein müssen. In der UI sind daher beide Stände (Standard: **Pilot**) umschaltbar."
            )

        st.divider()
        st.subheader("3. Trainings- und Validierungsverläufe (Lernkurven)")
        curve_specs = [
            (
                "Pilot Top (80 Szenen)",
                root / "reports" / "figures" / "pilot_top_learning_curves.png",
                "Beste Epoche **49**, Early Stopping bei **69** – **gut trainiert**: "
                "Der Validierungsfehler flacht nach Epoche 49 stabil ab, ohne wieder anzusteigen.",
            ),
            (
                "Pilot Side (80 Szenen)",
                root / "reports" / "figures" / "pilot_side_learning_curves.png",
                "Beste Epoche **42**, Early Stopping bei **62** – **gut trainiert**: "
                "Stabile Konvergenz ohne Overfitting, beste Gewichte sauber vor dem Stopp gesichert.",
            ),
            (
                "Kandidat Top (110 Szenen)",
                root / "reports" / "figures" / "final_top_learning_curves.png",
                "Beste Epoche **49**, Early Stopping bei **61** – **gut trainiert**: "
                "Validierungsfehler bleibt am Ende flach und stabil, mAP@50 steigt auf 95,2 %.",
            ),
            (
                "Kandidat Side (110 Szenen)",
                root / "reports" / "figures" / "final_side_learning_curves.png",
                "Beste Epoche **18**, Early Stopping bei **38** – **früh konvergiert / leicht unruhig**: "
                "Ein früher mAP-Peak in Epoche 18 führte zum frühen Checkpoint-Stopp bei noch höherem Klassifikationsfehler.",
            ),
        ]
        c_row1 = st.columns(2)
        c_row2 = st.columns(2)
        for idx, (title, fig_path, explanation) in enumerate(curve_specs):
            target_col = c_row1[idx] if idx < 2 else c_row2[idx - 2]
            with target_col:
                st.markdown(f"**{title}**")
                if fig_path.exists():
                    _render_zoomable_image_b64(
                        _img_to_base64(fig_path),
                        key_id=f"curve_{idx}",
                        alt=title,
                    )
                else:
                    st.caption(f"Grafik nicht gefunden: `{fig_path.name}`")
                st.caption(explanation)
        st.caption(
            "**Hinweis zur Geometrie-Baseline (OpenCV + Random Forest):** Ein Random Forest trainiert "
            "Entscheidungsbäume in einem Schritt (kein iteratives Gradientenverfahren über Epochen) "
            "und besitzt daher keine Epochen-Lernkurve."
        )

        st.divider()
        st.subheader("4. Konfusionsmatrizen auf VAL")
        cm_specs = [
            ("Pilot Top (VAL)", root / "logs" / "yolo_runs" / "pilot_top" / "confusion_matrix_normalized.png"),
            ("Pilot Side (VAL)", root / "logs" / "yolo_runs" / "pilot_side" / "confusion_matrix_normalized.png"),
            ("Kandidat Top (VAL)", root / "logs" / "yolo_runs" / "final_top" / "confusion_matrix_normalized.png"),
            ("Kandidat Side (VAL)", root / "logs" / "yolo_runs" / "final_side" / "confusion_matrix_normalized.png"),
        ]
        cm_col1 = st.columns(2)
        cm_col2 = st.columns(2)
        for idx, (cm_title, cm_path) in enumerate(cm_specs):
            target_col = cm_col1[idx] if idx < 2 else cm_col2[idx - 2]
            with target_col:
                st.markdown(f"**{cm_title}**")
                if cm_path.exists():
                    _render_zoomable_image_b64(
                        _img_to_base64(cm_path),
                        key_id=f"cm_{idx}",
                        alt=cm_title,
                    )
                else:
                    st.caption("Keine Konfusionsmatrix vorhanden.")

    # =========================================================================
    # TAB 3: MONITORING & DRIFT (TEIL C – 3-EBENEN-KONZEPT)
    # =========================================================================
    with tab_drift:
        st.subheader("3-Ebenen-Monitoring & Drift-Erkennung (Top + Side)")
        st.markdown(
            "Das Modell wurde unter festen Bedingungen trainiert (Fotobox, Ringlicht, 25 cm, fester Zoom). "
            "Ändert sich etwas im Betrieb (Lampe schwächer, Deckel offen, Kamera verstellt, neue Steinfarben), "
            "wird die Erkennung leise schlechter, ohne Fehlermeldung. Monitoring warnt frühzeitig, "
            "**bevor** falsche Stücklisten entstehen."
        )

        # Kurze Alltagserklärungen
        exp_c1, exp_c2, exp_c3 = st.columns(3)
        with exp_c1:
            st.markdown(
                "**Was ist Drift?**  \n"
                "Wenn sich die Live-Bilder oder Vorhersagen im Alltag spürbar von den Trainingsdaten "
                "wegbewegen (z. B. anderes Licht, Unschärfe oder neue Steine)."
            )
        with exp_c2:
            st.markdown(
                "**Was ist der KS-Test?**  \n"
                "Ein statistischer Vergleich zweier Verteilungen. Liegt der p-Wert unter `0,05`, "
                "weichen die Live-Bilder signifikant von den Trainingsbildern ab."
            )
        with exp_c3:
            st.markdown(
                "**Was ist der PSI?**  \n"
                "Der *Population Stability Index* misst, wie stark sich Modell-Vorhersagen verschoben haben: "
                "`< 0,10` OK (grün), `0,10–0,25` beobachten (gelb), `> 0,25` handeln (rot)."
            )

        st.divider()

        hide_demo = True
        all_logs = read_prediction_logs(limit=200)

        ref_btn1, ref_btn2 = st.columns(2)
        with ref_btn1:
            if st.button(
                "Aktuelle Licht-Bedingungen als Referenz übernehmen",
                type="primary",
                use_container_width=True,
                key="monitoring_set_live_ref_btn",
            ):
                try:
                    update_reference_from_recent_logs(root, all_logs, window=15)
                    st.success("Aktuelle Live-Scans als neue Referenz übernommen.")
                    st.rerun()
                except Exception as exc:
                    st.warning(str(exc))
        with ref_btn2:
            if st.button(
                "Trainings-/VAL-Referenz wiederherstellen",
                type="secondary",
                use_container_width=True,
                key="monitoring_reset_train_ref_btn",
            ):
                build_monitoring_reference(root, model_stage="pilot")
                st.info("Ursprüngliche Trainings-/VAL-Referenz wiederhergestellt.")
                st.rerun()

        # Referenz laden (oder bei Bedarf erzeugen)
        ref_path = root / "reports" / "monitoring_reference.json"
        if not ref_path.exists():
            monitoring_ref = build_monitoring_reference(root, model_stage="pilot")
        else:
            monitoring_ref = json.loads(ref_path.read_text(encoding="utf-8"))

        mon = evaluate_three_level_monitoring(
            reference=monitoring_ref,
            log_records=all_logs,
            include_demo=(not hide_demo),
            window=30,
        )

        def _status_badge_html(title: str, status: str, detail: str) -> str:
            palette = {
                "gruen": ("#ecfdf5", "#16a34a", "#16a34a", "GRÜN · OK"),
                "gelb": ("#fffbeb", "#d97706", "#f59e0b", "GELB · Beobachten"),
                "rot": ("#fef2f2", "#dc2626", "#ef4444", "ROT · Handeln"),
            }
            bg, border, dot, txt = palette.get(status, palette["gruen"])
            return _flatten_html(f"""
            <div style="background:{bg}; border:1.5px solid {border}; border-radius:14px;
                        padding:12px 14px; margin-bottom:10px;">
                <div style="display:flex; align-items:center; gap:8px; font-weight:700;
                            font-size:0.88rem; color:#1d1d1f;">
                    <span style="width:11px; height:11px; border-radius:50%;
                                 background:{dot}; display:inline-block;"></span>
                    <span>{title}</span>
                </div>
                <div style="font-size:0.82rem; font-weight:600; color:#1d1d1f; margin-top:4px;">{txt}</div>
                <div style="font-size:0.78rem; color:#515154; margin-top:2px;">{detail}</div>
            </div>
            """)

        st.markdown(f"##### Ampel-Status über die letzten {mon['window_size']} Scans (Fenster: max. 30)")
        a_cols = st.columns(4)
        top_cam = mon["cameras"]["top"]
        side_cam = mon["cameras"]["side"]
        pq = mon["proxy_quality"]

        with a_cols[0]:
            st.markdown(
                _status_badge_html(
                    "Top · Data Drift (KS)",
                    top_cam["data_drift"]["status"],
                    f"{top_cam['data_drift']['drifted_feature_count']}/4 Merkmale p<0,05 · min p={top_cam['data_drift']['min_p_value']:.4f}",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                _status_badge_html(
                    "Side · Data Drift (KS)",
                    side_cam["data_drift"]["status"],
                    f"{side_cam['data_drift']['drifted_feature_count']}/4 Merkmale p<0,05 · min p={side_cam['data_drift']['min_p_value']:.4f}",
                ),
                unsafe_allow_html=True,
            )
        with a_cols[1]:
            st.markdown(
                _status_badge_html(
                    "Top · Prediction Drift (PSI)",
                    top_cam["prediction_drift"]["status"],
                    f"max PSI={top_cam['prediction_drift']['max_psi']:.3f} (Konf {top_cam['prediction_drift']['psi_confidence']:.2f})",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                _status_badge_html(
                    "Side · Prediction Drift (PSI)",
                    side_cam["prediction_drift"]["status"],
                    f"max PSI={side_cam['prediction_drift']['max_psi']:.3f} (Konf {side_cam['prediction_drift']['psi_confidence']:.2f})",
                ),
                unsafe_allow_html=True,
            )
        with a_cols[2]:
            norm_y_txt = (
                f"VAL-Normal: {pq['normal_yellow_rate']:.0%} · "
                if pq.get("normal_yellow_rate") is not None
                else ""
            )
            st.markdown(
                _status_badge_html(
                    "Qualität (Proxy-Ampel)",
                    pq["status"],
                    f"Gelb: {pq['yellow_rate']:.0%} ({pq['yellow_count']}/{pq['evaluated_scans']}) · "
                    f"{norm_y_txt}Gelb ≥ {pq['yellow_threshold']:.0%}, Rot ≥ {pq['red_threshold']:.0%}",
                ),
                unsafe_allow_html=True,
            )
        with a_cols[3]:
            st.metric("Ø Inferenzzeit", f"{mon['ops']['mean_total_inference_ms']:.1f} ms")
            st.metric("Scans ohne Kamerabild", f"{mon['ops']['missing_camera_scans']}")

        # Live-Dashboard: Ampel-Verlauf (Grün / Gelb / Rot) je Scan über die Zeit
        st.markdown("##### Live-Dashboard: Ampel-Status je Scan über die Zeit (Langzeit-Drift)")
        st.caption(
            "Jeder Klick auf „Live-Frame scannen & Stückliste generieren“ fügt hier automatisch einen neuen "
            "Punkt hinzu: **Grün** = zuverlässige Erkennung, **Gelb** = Kameras uneinig / unter Prüfschwelle, "
            "**Rot** = starker Drift / kritische Konfidenz (< 50 %) oder Kamerafehler."
        )
        ref_top_b_vals = top_cam["data_drift"]["ref_brightness"]
        ref_b_mean = float(np.mean(ref_top_b_vals)) if ref_top_b_vals else 145.0
        ref_b_std = max(5.0, float(np.std(ref_top_b_vals))) if ref_top_b_vals else 10.0

        # Alle relevanten Scans aus dem Log für die Live-Zeitreihe auswerten
        timeline_records = []
        for rec in all_logs:
            src = str(rec.get("source", ""))
            if hide_demo and src == "drift_demo":
                continue
            if src not in ("streamlit:dual_live", "drift_demo") and "cameras" not in rec:
                continue
            mc = float(rec.get("mean_confidence", 0.0))
            amp = str(rec.get("ampel", ""))
            cam_top_stats = ((rec.get("cameras") or {}).get("top") or {}).get("image_stats") or (rec.get("image_stats") or {})
            b_val = cam_top_stats.get("brightness")
            strong_light_shift = (
                b_val is not None and abs(float(b_val) - ref_b_mean) > max(35.0, 3.0 * ref_b_std)
            )
            if rec.get("camera_missing") or mc < 0.50 or (amp == "gelb" and strong_light_shift):
                scan_status = "rot"
            elif amp == "gelb" or mc < 0.70:
                scan_status = "gelb"
            else:
                scan_status = "gruen"
            timeline_records.append(
                {
                    "timestamp": str(rec.get("timestamp_utc", ""))[11:19] or "-",
                    "mean_conf_pct": round(mc * 100.0, 1),
                    "status": scan_status,
                    "source": src,
                }
            )
        timeline_records = timeline_records[-50:]

        if timeline_records:
            fig_live, (ax_top, ax_bar) = plt.subplots(
                2,
                1,
                figsize=(11, 4.4),
                dpi=140,
                gridspec_kw={"height_ratios": [3.2, 1.0]},
                sharex=True,
            )
            xs = list(range(1, len(timeline_records) + 1))
            ys = [r["mean_conf_pct"] for r in timeline_records]
            color_map = {"gruen": "#16a34a", "gelb": "#f59e0b", "rot": "#dc2626"}
            pt_colors = [color_map[r["status"]] for r in timeline_records]

            # Farbzoniertes Hintergrundband
            ax_top.axhspan(70, 105, color="#ecfdf5", alpha=0.55)
            ax_top.axhspan(50, 70, color="#fffbeb", alpha=0.65)
            ax_top.axhspan(0, 50, color="#fef2f2", alpha=0.65)
            ax_top.plot(xs, ys, color="#1d1d1f", linewidth=1.6, alpha=0.7, zorder=2)
            ax_top.scatter(xs, ys, c=pt_colors, s=75, edgecolors="#1d1d1f", linewidths=0.8, zorder=3)
            ax_top.axhline(70.0, color="#16a34a", linestyle="--", linewidth=1.0, alpha=0.7)
            ax_top.axhline(50.0, color="#dc2626", linestyle=":", linewidth=1.0, alpha=0.7)
            ax_top.set_ylabel("Konfidenz (%)")
            ax_top.set_ylim(0, 105)
            ax_top.set_title("Live-Scan-Verlauf (Konfidenz & Ampel-Status je Scan)")
            ax_top.grid(True, alpha=0.22)

            # Legende für Grün / Gelb / Rot
            from matplotlib.lines import Line2D
            legend_handles = [
                Line2D([0], [0], marker="o", color="w", label="Grün (OK)", markerfacecolor="#16a34a", markeredgecolor="#1d1d1f", markersize=8),
                Line2D([0], [0], marker="o", color="w", label="Gelb (Prüfen / Uneinig)", markerfacecolor="#f59e0b", markeredgecolor="#1d1d1f", markersize=8),
                Line2D([0], [0], marker="o", color="w", label="Rot (Drift / Kritisch)", markerfacecolor="#dc2626", markeredgecolor="#1d1d1f", markersize=8),
            ]
            ax_top.legend(handles=legend_handles, loc="lower left", ncol=3, fontsize=8.5, frameon=True)

            # Untere Ampel-Status-Leiste (ein farbiger Balken pro Scan)
            ax_bar.bar(xs, [1.0] * len(xs), color=pt_colors, width=0.82, edgecolor="#ffffff", linewidth=0.8)
            ax_bar.set_yticks([])
            ax_bar.set_ylim(0, 1.15)
            ax_bar.set_ylabel("Ampel")
            step_x = max(1, len(xs) // 10)
            tick_idx = xs[::step_x]
            ax_bar.set_xticks(tick_idx)
            ax_bar.set_xticklabels(
                [f"#{i}\n{timeline_records[i - 1]['timestamp']}" for i in tick_idx],
                fontsize=7.5,
            )
            ax_bar.set_xlabel("Scan-Nr. & Uhrzeit (UTC)")

            fig_live.tight_layout()
            _render_zoomable_image_b64(
                _fig_to_base64(fig_live),
                key_id="live_ampel_timeline",
                alt="Live-Ampel-Verlauf",
            )
        else:
            st.info("Noch keine Live-Scans im Log – führe im Reiter 01 einen Scan aus, um das Live-Diagramm zu füllen.")

        # Differenz Side minus Top (Anzahl Steine) je Scan mit Normalbereich aus VAL
        diff_points = [
            (h["scan_idx"], int(h["diff_side_minus_top"]), h["timestamp"][11:19])
            for h in mon["history"]
            if h.get("diff_side_minus_top") is not None
        ]
        val_diff_ref = monitoring_ref.get("val_diff_side_minus_top") or {}
        val_lo = float(val_diff_ref.get("min", -1))
        val_hi = float(val_diff_ref.get("max", 2))
        st.markdown("##### Differenz Side minus Top (Anzahl Steine) je Scan")
        st.caption(
            f"Positive Werte = Seitenkamera sieht mehr Steine (typisch bei Verdeckung von oben). "
            f"Grüner Normalbereich aus VAL: **{val_lo:+.0f} bis {val_hi:+.0f} Steine**."
        )
        if diff_points:
            fig_diff, ax_d = plt.subplots(figsize=(10.5, 2.9), dpi=135)
            d_xs = [p[0] for p in diff_points]
            d_ys = [p[1] for p in diff_points]
            ax_d.axhspan(val_lo, val_hi, color="#ecfdf5", alpha=0.8, label=f"VAL-Normalbereich ({val_lo:+.0f} bis {val_hi:+.0f})")
            ax_d.axhline(0.0, color="#6e6e73", linestyle="--", linewidth=1.0)
            d_cols = [
                "#16a34a" if (val_lo <= y <= val_hi) else "#dc2626"
                for y in d_ys
            ]
            ax_d.plot(d_xs, d_ys, color="#1d1d1f", linewidth=1.6, alpha=0.75, zorder=2)
            ax_d.scatter(d_xs, d_ys, c=d_cols, s=70, edgecolors="#1d1d1f", linewidths=0.8, zorder=3)
            ax_d.set_ylabel("Side − Top (Steine)")
            ax_d.set_xlabel("Scan-Nummer (letzte 30)")
            y_min_plot = min(val_lo - 1, min(d_ys) - 1)
            y_max_plot = max(val_hi + 1, max(d_ys) + 1)
            ax_d.set_ylim(y_min_plot, y_max_plot)
            ax_d.grid(True, alpha=0.25)
            ax_d.legend(loc="upper left", fontsize=8.5)
            fig_diff.tight_layout()
            _render_zoomable_image_b64(
                _fig_to_base64(fig_diff),
                key_id="diff_side_minus_top",
                alt="Differenz Side minus Top",
            )
        else:
            st.caption("Noch keine 2-Kamera-Scans mit Side/Top-Differenz im Log – nach dem nächsten Scan erscheint hier der Verlauf.")

        # Histogramme Referenz vs. Aktuell (Helligkeit & Konfidenz)
        st.markdown("##### Histogramme: Referenz vs. Aktuell (Helligkeit & Konfidenz)")
        h_col1, h_col2 = st.columns(2)
        with h_col1:
            fig_b, ax_b = plt.subplots(figsize=(5.5, 3.0), dpi=130)
            ref_b = top_cam["data_drift"]["ref_brightness"]
            cur_b = top_cam["data_drift"]["cur_brightness"]
            if ref_b:
                ax_b.hist(ref_b, bins=12, alpha=0.55, color="#4C78A8", label="Referenz (Train Top)", density=True)
            if cur_b:
                ax_b.hist(cur_b, bins=12, alpha=0.55, color="#E45756", label="Aktuell (Live Top)", density=True)
            ax_b.set_title("Helligkeit (Top-Kamera)")
            ax_b.set_xlabel("Mittlere Helligkeit (0–255)")
            ax_b.legend(fontsize=8)
            ax_b.grid(True, alpha=0.25)
            fig_b.tight_layout()
            _render_zoomable_image_b64(
                _fig_to_base64(fig_b),
                key_id="hist_brightness",
                alt="Histogramm Helligkeit",
            )
        with h_col2:
            fig_c, ax_c = plt.subplots(figsize=(5.5, 3.0), dpi=130)
            ref_c = top_cam["prediction_drift"]["ref_confidences"]
            cur_c = top_cam["prediction_drift"]["cur_confidences"]
            if ref_c:
                ax_c.hist(ref_c, bins=10, range=(0, 1), alpha=0.55, color="#54A24B", label="Referenz (VAL Top)", density=True)
            if cur_c:
                ax_c.hist(cur_c, bins=10, range=(0, 1), alpha=0.55, color="#F58518", label="Aktuell (Live Top)", density=True)
            ax_c.set_title("Mittlere Konfidenz (Top-Kamera)")
            ax_c.set_xlabel("Konfidenz (0–1)")
            ax_c.legend(fontsize=8)
            ax_c.grid(True, alpha=0.25)
            fig_c.tight_layout()
            _render_zoomable_image_b64(
                _fig_to_base64(fig_c),
                key_id="hist_confidence",
                alt="Histogramm Konfidenz",
            )

        # Reaktions-Tabelle
        st.markdown("##### Reaktionsplan bei Gelb / Rot")
        st.dataframe(
            [
                {
                    "Alarm-Ebene": "Data Drift (KS-Test ≥ 2 Merkmale p < 0,05)",
                    "Bedeutung": "Bildbedingungen haben sich verändert (Licht, Deckel, Fokus, Zoom).",
                    "Maßnahme": "Licht, Zoom, Fokus und Deckel prüfen. Danach neue Referenz-Scans durchführen.",
                },
                {
                    "Alarm-Ebene": "Prediction Drift ohne Data Drift (PSI > 0,25)",
                    "Bedeutung": "Bildqualität stimmt, aber Modell-Vorhersagen weichen ab (z. B. neue Teile/Farben).",
                    "Maßnahme": "Neue Bilder aufnehmen, labeln, Kandidat trainieren, auf VAL vergleichen, erst dann übernehmen.",
                },
                {
                    "Alarm-Ebene": (
                        f"Qualitäts-Warnung (Gelb-Anteil ≥ {pq['yellow_threshold']:.0%} gelb / "
                        f"≥ {pq['red_threshold']:.0%} rot; relativ zum VAL-Normalwert)"
                    ),
                    "Bedeutung": "Kameras zeigen deutlich häufiger gelbe Ampeln als im VAL-Normalbetrieb.",
                    "Maßnahme": "Stichprobe von Hand prüfen und Ursache (Verdeckung, Licht oder Modell) eingrenzen.",
                },
            ],
            use_container_width=True,
            hide_index=True,
        )

        # Optionale Inspektion echter Drift-Aufnahmen (data/drift_scenarios/)
        drift_dir = root / "data" / "drift_scenarios"
        real_drift_imgs = sorted(drift_dir.glob("*.jpg")) if drift_dir.is_dir() else []
        if real_drift_imgs:
            with st.expander(f"Echte Drift-Aufnahmen aus `data/drift_scenarios/` ansehen ({len(real_drift_imgs)} Bilder)"):
                chosen_drf = st.selectbox(
                    "Drift-Aufnahme wählen:",
                    options=real_drift_imgs,
                    format_func=lambda p: p.name,
                    key="monitoring_real_drift_select",
                )
                drf_bgr = cv2.imread(str(chosen_drf))
                if drf_bgr is not None:
                    d_feats = compute_image_features(drf_bgr)
                    st.caption(
                        f"Helligkeit: {d_feats['brightness']} · Kontrast: {d_feats['contrast']} · "
                        f"Schärfe: {d_feats['sharpness']} · Sättigung: {d_feats['saturation']}"
                    )
                    st.image(cv2.cvtColor(drf_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

        st.divider()
        st.markdown("##### Letzte Vorhersage-Logs (`logs/predictions.jsonl`)")
        recent_logs = read_prediction_logs(limit=25)
        if recent_logs:
            st.dataframe(recent_logs[::-1], use_container_width=True, hide_index=True)
        else:
            st.info("Noch keine Vorhersage-Logs vorhanden.")


if __name__ == "__main__":
    main()
