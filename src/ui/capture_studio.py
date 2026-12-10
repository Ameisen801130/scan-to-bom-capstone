"""Interaktives Drag-&-Drop Labeling- & Baugruppen-Studio (100% Zero-Refresh).

Startbefehl auf dem Jetson:
    /home/phwt/Desktop/STB/.venv/bin/streamlit run src/ui/capture_studio.py --server.port 8502 --server.address 0.0.0.0

Highlights:
- 0% Seiten-Refresh: Die gesamte Anwendung läuft als interaktive HTML5-Canvas-App
  und kommuniziert direkt per `fetch()` mit dem lokalen Kamera- & Studio-Hub
  (`SharedCameraHub` auf Port 8503). Kein einziger Klick löst einen Seiten-Reload aus!
- Interaktiver Bounding-Box-Editor auf dem aufgenommenen Foto:
  1. Neue Bounding Box hinzufügen (per Button "➕ Neue Box hinzufügen" ODER direkt
     mit der Maus auf dem Foto aufziehen).
  2. Jede Box per Drag & Drop frei auf dem Bild verschieben.
  3. Jede Box an 8 Greifpunkten (4 Ecken + 4 Kanten) größer und kleiner ziehen.
  4. Für jede Box direkt Stein-Typ (`LEGO 2x2`, `LEGO 4x2`, `LEGO 6x1`) und
     Farbe (`rot`, `gelb`, `blau`, `gruen`, `orange`, `weiss`, `grau`, `schwarz`)
     auswählen oder Boxen löschen.
- Seitenkamera-Aufnahmen werden mit Ansichts-Metadaten getrennt unter
  `data/raw_side/` bzw. `data/drift_side/` gespeichert.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import streamlit.components.v1 as components

from src.data.shared_camera_hub import SHARED_CAMERA_PORT, SharedCameraHub

st.set_page_config(
    page_title="STB – Capture Studio für Kamerapaare",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_camera_service() -> SharedCameraHub:
    """Startet bzw. verbindet mit dem gemeinsamen Kamera- & Studio-Hub auf Port 8503."""
    return SharedCameraHub(port=SHARED_CAMERA_PORT)


@st.cache_resource
def get_side_pilot_model():
    from src.models.torchvision_nms_patch import apply_torchvision_nms_patch
    from ultralytics import YOLO

    apply_torchvision_nms_patch()
    weights_path = (
        PROJECT_ROOT
        / "logs"
        / "side_model_pilot"
        / "side_yolov8n_nmsfix"
        / "weights"
        / "best.pt"
    )
    if not weights_path.is_file():
        raise FileNotFoundError(f"Seitenmodell nicht gefunden: {weights_path}")
    return YOLO(str(weights_path))


@st.fragment
def render_side_pilot_test() -> None:
    import torch

    with st.expander("🧪 Seitenmodell live testen", expanded=False):
        st.caption(
            "Lege einen einzelnen Stein unter die Seitenkamera und lass ihn liegen. "
            "Der Test nimmt ein Bild auf, zeigt die Erkennung und speichert nichts."
        )
        if st.button("Jetzt mit der Seitenkamera testen", key="side_pilot_live_test"):
            if not torch.cuda.is_available():
                st.error("Die Jetson-GPU ist nicht verfügbar; der Live-Test wurde nicht ausgeführt.")
                return

            frame = get_camera_service().get_frame2()
            if frame is None:
                st.error("Kein Bild von der Seitenkamera verfügbar. Prüfe, ob die Kamera verbunden ist.")
                return

            with st.spinner("Seitenmodell prüft das aktuelle Bild …"):
                prediction = get_side_pilot_model().predict(
                    source=frame,
                    imgsz=416,
                    conf=0.25,
                    iou=0.5,
                    device=0,
                    verbose=False,
                )[0]

            boxes = prediction.boxes
            if boxes is None or len(boxes) == 0:
                st.warning("Kein Stein erkannt. Prüfe Position, Beleuchtung und Kamerablick.")
            else:
                detections = [
                    f"{prediction.names.get(int(class_id), str(int(class_id)))} "
                    f"({confidence:.0%})"
                    for class_id, confidence in zip(
                        boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist()
                    )
                ]
                st.success("Erkannt: " + ", ".join(detections))
            st.image(prediction.plot(), channels="BGR", use_container_width=True)


def main() -> None:
    get_camera_service()

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.2rem !important;
            padding-bottom: 0.5rem !important;
            max-width: 98% !important;
        }
        header[data-testid="stHeader"] {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    render_side_pilot_test()

    studio_html = f"""
<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8" />
<style>
  * {{
    box-sizing: border-box;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  body {{
    margin: 0;
    padding: 10px 14px;
    background: #0b0c10;
    color: #f5f5f7;
    user-select: none;
  }}
  .top-bar {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    background: #14161d;
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 12px 18px;
    margin-bottom: 14px;
  }}
  .brand-title {{
    font-size: 1.2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }}
  .brand-sub {{
    font-size: 0.78rem;
    color: #9ca3af;
  }}
  .kpi-row {{
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    align-items: center;
  }}
  .kpi-pill {{
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.14);
    border-radius: 12px;
    padding: 6px 13px;
    font-size: 0.82rem;
  }}
  .kpi-pill strong {{
    color: #38bdf8;
    font-size: 0.98rem;
    margin-left: 4px;
  }}
  .kpi-pill.assembly strong {{
    color: #4ade80;
    font-size: 1.05rem;
  }}
  .progress-panel {{
    background: #14161d;
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 12px 16px;
    margin-bottom: 14px;
  }}
  .progress-heading {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 6px 12px;
    margin-bottom: 10px;
    font-weight: 700;
  }}
  .progress-note {{
    color: #9ca3af;
    font-size: 0.78rem;
    font-weight: 400;
  }}
  .progress-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
  }}
  .progress-card {{
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 10px 12px;
  }}
  .progress-card-head {{
    display: flex;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
    font-size: 0.86rem;
    font-weight: 600;
  }}
  .progress-count {{
    color: #7dd3fc;
    white-space: nowrap;
  }}
  .progress-track {{
    height: 8px;
    overflow: hidden;
    background: rgba(255,255,255,0.1);
    border-radius: 999px;
  }}
  .progress-fill {{
    width: 0%;
    height: 100%;
    background: #38bdf8;
    border-radius: inherit;
    transition: width 0.25s ease;
  }}
  .progress-remaining {{
    margin-top: 6px;
    color: #9ca3af;
    font-size: 0.75rem;
  }}
  @media (max-width: 700px) {{
    .progress-grid {{
      grid-template-columns: 1fr;
    }}
  }}
  .mode-select {{
    background: #1f2430;
    color: #fff;
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 10px;
    padding: 7px 11px;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 1fr 1.25fr;
    gap: 16px;
    align-items: start;
  }}
  .card {{
    background: #14161d;
    border: 1px solid rgba(255,255,255,0.11);
    border-radius: 16px;
    padding: 14px 16px;
  }}
  .card-title {{
    font-size: 0.95rem;
    font-weight: 700;
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .btn {{
    background: #2563eb;
    color: #fff;
    border: none;
    border-radius: 10px;
    padding: 9px 15px;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    transition: transform 0.15s ease, background 0.15s ease;
  }}
  .btn:hover {{
    background: #1d4ed8;
    transform: translateY(-1px);
  }}
  .btn:active {{
    transform: translateY(0);
  }}
  .btn-snap {{
    width: 100%;
    background: #ef4444;
    font-size: 0.96rem;
    padding: 11px 16px;
    margin-bottom: 10px;
  }}
  .btn-snap:hover {{
    background: #dc2626;
  }}
  .btn-add {{
    background: #10b981;
  }}
  .btn-add:hover {{
    background: #059669;
  }}
  .btn-draw {{
    background: #374151;
    border: 1px solid rgba(255,255,255,0.2);
  }}
  .btn-draw.active {{
    background: #f59e0b;
    color: #111;
    border-color: #fbbf24;
  }}
  .btn-del {{
    background: #dc2626;
    padding: 6px 10px;
    font-size: 0.8rem;
  }}
  .btn-save {{
    width: 100%;
    background: #16a34a;
    font-size: 0.98rem;
    padding: 12px 18px;
    margin-top: 10px;
  }}
  .btn-save:hover {{
    background: #15803d;
  }}
  .live-wrap {{
    position: relative;
    width: 100%;
    background: #000;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.14);
  }}
  .live-wrap img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .center-target-overlay {{
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    pointer-events: none;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
  }}
  .target-zone-box {{
    width: 240px;
    height: 170px;
    border: 1.5px dashed rgba(20, 20, 25, 0.45);
    border-radius: 14px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    position: relative;
    box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.35) inset;
  }}
  .target-dot {{
    width: 12px;
    height: 12px;
    background: #ef4444;
    border: 2.5px solid #ffffff;
    border-radius: 50%;
    box-shadow: 0 0 8px rgba(0, 0, 0, 0.65);
  }}
  .target-label {{
    margin-top: 7px;
    background: rgba(15, 17, 23, 0.78);
    color: #ffffff;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    letter-spacing: 0.02em;
    border: 1px solid rgba(255, 255, 255, 0.25);
    white-space: nowrap;
  }}
  .toolbar {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
    margin-bottom: 10px;
  }}
  .canvas-container {{
    position: relative;
    width: 100%;
    background: #090a0e;
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 12px;
    overflow: hidden;
    text-align: center;
  }}
  canvas {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .hint-bar {{
    font-size: 0.78rem;
    color: #9ca3af;
    margin: 7px 0 10px 0;
    line-height: 1.4;
  }}
  .brick-list {{
    max-height: 290px;
    overflow-y: auto;
    border-top: 1px solid rgba(255,255,255,0.1);
    padding-top: 8px;
  }}
  .brick-row {{
    display: grid;
    grid-template-columns: 44px 1.25fr 1fr 1.15fr 38px;
    gap: 8px;
    align-items: center;
    padding: 7px 10px;
    border-radius: 10px;
    margin-bottom: 6px;
    background: rgba(255,255,255,0.04);
    border: 1px solid transparent;
    cursor: pointer;
  }}
  .brick-row.selected {{
    background: rgba(56, 189, 248, 0.14);
    border-color: #38bdf8;
  }}
  .brick-badge {{
    font-weight: 700;
    font-size: 0.85rem;
    padding: 4px 8px;
    border-radius: 6px;
    text-align: center;
    color: #fff;
  }}
  .brick-row select {{
    background: #1f2430;
    color: #fff;
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 8px;
    padding: 5px 8px;
    font-size: 0.83rem;
    width: 100%;
  }}
  .coords-info {{
    font-size: 0.75rem;
    color: #9ca3af;
    font-family: monospace;
  }}
  .toast {{
    margin-top: 8px;
    padding: 9px 14px;
    border-radius: 10px;
    font-size: 0.86rem;
    font-weight: 600;
    display: none;
  }}
  .toast.ok {{
    display: block;
    background: rgba(22, 163, 74, 0.22);
    border: 1px solid #22c55e;
    color: #bbf7d0;
  }}
  .toast.err {{
    display: block;
    background: rgba(220, 38, 38, 0.22);
    border: 1px solid #ef4444;
    color: #fecaca;
  }}
</style>
</head>
<body>

<div class="top-bar">
  <div>
    <div class="brand-title">Scan-to-BOM · Aufnahmestudio für Kamerapaare</div>
    <div class="brand-sub">Ein Stein · zwei Ansichten · eine gemeinsame Szenen-ID</div>
  </div>

  <div class="kpi-row">
    <div class="kpi-pill">
      📷 Gespeicherte Paare: <strong id="kpi_side">0</strong>
    </div>
    <select id="brick_class_sel" class="mode-select" aria-label="Steintyp auswählen">
      <option value="" selected>1. Steintyp auswählen</option>
      <option value="0">LEGO 2×2</option>
      <option value="1">LEGO 4×2</option>
      <option value="2">LEGO 6×1</option>
    </select>
  </div>
</div>

<section class="progress-panel" aria-label="Fortschritt Seitenkamera">
  <div class="progress-heading">
    <span>Fortschritt fürs Seitenmodell</span>
    <span class="progress-note">Erster Prüfpunkt: 30 gespeicherte Seitenansichts-Paare je Klasse</span>
  </div>
  <div class="progress-grid">
    <div class="progress-card">
      <div class="progress-card-head">
        <span>LEGO 2×2</span><span class="progress-count" id="progress_count_0">0 / 30</span>
      </div>
      <div class="progress-track" role="progressbar" aria-label="LEGO 2×2" aria-valuemin="0" aria-valuemax="30" aria-valuenow="0">
        <div class="progress-fill" id="progress_bar_0"></div>
      </div>
      <div class="progress-remaining" id="progress_remaining_0">Noch 30 Paare</div>
    </div>
    <div class="progress-card">
      <div class="progress-card-head">
        <span>LEGO 4×2</span><span class="progress-count" id="progress_count_1">0 / 30</span>
      </div>
      <div class="progress-track" role="progressbar" aria-label="LEGO 4×2" aria-valuemin="0" aria-valuemax="30" aria-valuenow="0">
        <div class="progress-fill" id="progress_bar_1"></div>
      </div>
      <div class="progress-remaining" id="progress_remaining_1">Noch 30 Paare</div>
    </div>
    <div class="progress-card">
      <div class="progress-card-head">
        <span>LEGO 6×1</span><span class="progress-count" id="progress_count_2">0 / 30</span>
      </div>
      <div class="progress-track" role="progressbar" aria-label="LEGO 6×1" aria-valuemin="0" aria-valuemax="30" aria-valuenow="0">
        <div class="progress-fill" id="progress_bar_2"></div>
      </div>
      <div class="progress-remaining" id="progress_remaining_2">Noch 30 Paare</div>
    </div>
  </div>
</section>

<div class="grid">
  <!-- LINKE SPALTE: LIVE-STREAM + PAARAUFNAHME -->
  <div class="card">
    <div class="card-title">
      <span>2. Stein hinlegen und beide Kameras prüfen</span>
      <span style="font-size:0.76rem; color:#4ade80;">● LIVE</span>
    </div>

    <div class="hint-bar" style="margin-bottom:10px;">
      <b>So geht's:</b><br/>
      1. Wähle oben den richtigen Steintyp.<br/>
      2. Lege <b>einen Stein</b> mittig auf die Arbeitsfläche. Lass ihn dort liegen.<br/>
      3. Klicke auf <b>„Beide Ansichten aufnehmen“</b>.<br/>
      4. Wähle rechts erst Top-Down, dann Seitenansicht. In jedem Bild soll genau eine Box um denselben Stein liegen.<br/>
      5. Klicke auf <b>„Paar speichern“</b>.
    </div>

    <button id="capture_pair_btn" class="btn btn-snap" onclick="snapPhoto()">
      3. Beide Ansichten aufnehmen
    </button>

    <div class="live-wrap">
      <div style="position:absolute; top:8px; left:10px; z-index:5; background:rgba(10,10,12,0.82); color:#4ade80; font-size:11px; font-weight:700; padding:3px 9px; border-radius:999px; border:1px solid rgba(255,255,255,0.2);">
        ● KAMERA 1 · TOP-DOWN (Logitech C920)
      </div>
      <img id="live_stream_img" src="" alt="Live-Stream Kamera 1 lädt..." />
    </div>

    <div class="live-wrap" style="margin-top:10px;">
      <div style="position:absolute; top:8px; left:10px; z-index:5; background:rgba(10,10,12,0.82); color:#38bdf8; font-size:11px; font-weight:700; padding:3px 9px; border-radius:999px; border:1px solid rgba(255,255,255,0.2);">
        ● KAMERA 2 · SEITENANSICHT (Logitech C930e)
      </div>
      <img id="live_stream2_img" src="" alt="Live-Stream Kamera 2 lädt..." />
    </div>

  </div>

  <!-- RECHTE SPALTE: INTERAKTIVER CANVAS EDITOR -->
  <div class="card">
    <div class="card-title">
      <span>4. Boxen in beiden Bildern prüfen</span>
      <div style="display:flex; align-items:center; gap:10px;">
        <select id="editor_view_sel" class="mode-select" style="display:none;" aria-label="Ansicht im Editor"
                onchange="switchEditorView(this.value)">
          <option value="top_down">Editor: Top-Down · C920</option>
          <option value="side">Editor: Seitenansicht · C930e</option>
        </select>
        <span id="scene_badge" style="font-size:0.78rem; color:#9ca3af;">Noch kein Foto aufgenommen</span>
      </div>
    </div>

    <div class="toolbar">
      <button class="btn btn-add" onclick="addDefaultBox()">
        ➕ Neue Bounding Box hinzufügen
      </button>
      <button id="btn_draw_mode" class="btn btn-draw" onclick="toggleDrawMode()">
        🖱️ Mit Maus neue Box aufziehen: AUS
      </button>
      <button class="btn btn-del" onclick="deleteSelectedBox()">
        🗑️ Ausgewählte Box löschen (⌫ Backspace / \ / Entf)
      </button>
    </div>

    <div class="canvas-container">
      <canvas id="editor_canvas" width="960" height="540"></canvas>
    </div>

    <div class="hint-bar">
      🖱️ <b>Bedienung direkt im Bild:</b> In eine Box klicken &amp; halten = <b>Verschieben</b> · An den 8 weißen Quadraten (Ecken/Kanten) ziehen = <b>Größer / Kleiner ziehen</b> · Auf leere Fläche ziehen (oder „➕ Neue Bounding Box hinzufügen“) = <b>Neue Box erstellen</b>.
    </div>

    <div id="brick_list_container" class="brick-list"></div>

    <button class="btn btn-save" onclick="saveCurrentSample()">
      5. Paar speichern
    </button>

    <div id="toast_box" class="toast"></div>
  </div>
</div>

<script>
const HUB_PORT = {SHARED_CAMERA_PORT};
let host = "";
try {{
  host = window.parent.location.hostname;
}} catch (e) {{}}
if (!host) {{
  host = window.location.hostname || "192.168.70.149";
}}
const HUB_BASE = "http://" + host + ":" + HUB_PORT;

document.getElementById("live_stream_img").src = HUB_BASE + "/stream.mjpg";
document.getElementById("live_stream2_img").src = HUB_BASE + "/stream2.mjpg";

const CLASS_NAMES = {{
  0: "LEGO 2x2",
  1: "LEGO 4x2",
  2: "LEGO 6x1"
}};

const CLASS_COLORS_HEX = {{
  0: "#f97316", // Orange/Blau für 2x2
  1: "#22c55e", // Grün für 4x2
  2: "#ef4444"  // Rot für 6x1
}};

const COLOR_OPTIONS = ["rot", "gelb", "blau", "gruen", "orange", "weiss", "grau", "schwarz"];
const BRICK_CLASS_STORAGE_KEY = "stb.captureStudio.brickClass";
const brickClassSelect = document.getElementById("brick_class_sel");
const rememberedBrickClass = localStorage.getItem(BRICK_CLASS_STORAGE_KEY);
if (["0", "1", "2"].includes(rememberedBrickClass)) {{
  brickClassSelect.value = rememberedBrickClass;
}}
brickClassSelect.addEventListener("change", () => {{
  if (["0", "1", "2"].includes(brickClassSelect.value)) {{
    localStorage.setItem(BRICK_CLASS_STORAGE_KEY, brickClassSelect.value);
  }}
}});

let currentSceneId = null;
let pairedCapture = null;
let currentEditorView = null;
let imgNatWidth = 1920;
let imgNatHeight = 1080;
let bgImage = null;
let bricks = [];
let selectedIdx = -1;
let drawNewBoxMode = false;
const SIDE_TARGET_PER_CLASS = 30;
const SIDE_CLASS_NAMES = {{
  0: "LEGO 2x2",
  1: "LEGO 4x2",
  2: "LEGO 6x1"
}};

// Drag/Resize State
let interactionMode = null; // 'move', 'resize', 'create'
let resizeHandle = null;    // 'nw','n','ne','e','se','s','sw','w'
let dragStartX = 0;
let dragStartY = 0;
let origBox = null;

const canvas = document.getElementById("editor_canvas");
const ctx = canvas.getContext("2d");

function showToast(msg, isError = false) {{
  const t = document.getElementById("toast_box");
  t.className = "toast " + (isError ? "err" : "ok");
  t.innerText = msg;
}}

async function refreshStatus() {{
  try {{
    const res = await fetch(HUB_BASE + "/studio/status");
    const data = await res.json();
    if (data.ok) {{
      updateCaptureCounters(data);
    }}
  }} catch (e) {{
    console.error("Status fetch error:", e);
  }}
}}

function updateCaptureCounters(data) {{
  document.getElementById("kpi_side").innerText = data.side_capture_count || 0;
  const counts = data.side_class_counts || {{}};
  Object.entries(SIDE_CLASS_NAMES).forEach(([classId, className]) => {{
    const saved = Number(counts[className] || 0);
    const remaining = Math.max(0, SIDE_TARGET_PER_CLASS - saved);
    const percent = Math.min(100, (saved / SIDE_TARGET_PER_CLASS) * 100);
    document.getElementById(`progress_count_${{classId}}`).innerText =
      `${{saved}} / ${{SIDE_TARGET_PER_CLASS}}`;
    document.getElementById(`progress_remaining_${{classId}}`).innerText =
      remaining > 0 ? `Noch ${{remaining}} Paare` : `Pilotziel erreicht · ${{saved}} gespeichert`;
    const progressTrack = document.getElementById(`progress_bar_${{classId}}`).parentElement;
    progressTrack.setAttribute("aria-valuenow", String(Math.min(saved, SIDE_TARGET_PER_CLASS)));
    document.getElementById(`progress_bar_${{classId}}`).style.width = `${{percent}}%`;
  }});
}}

function getModeParams() {{
  const classIdRaw = document.getElementById("brick_class_sel").value;
  const classId = classIdRaw === "" ? null : parseInt(classIdRaw, 10);
  const modePrefixes = {{
    0: "single_2x2",
    1: "single_4x2",
    2: "single_6x1"
  }};
  return {{
    mode_prefix: classId === null ? "" : modePrefixes[classId],
    forced_class_id: classId,
    target_folder_type: "raw"
  }};
}}

async function snapPhoto() {{
  const params = getModeParams();
  if (params.forced_class_id === null) {{
    showToast("Bitte wähle zuerst oben den Steintyp aus.", true);
    return;
  }}
  showToast("Nehme beide Kamerabilder auf. Bitte den Stein nicht bewegen...", false);
  try {{
    const res = await fetch(HUB_BASE + "/studio/snap_pair", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ forced_class_id: params.forced_class_id }})
    }});
    const data = await res.json();
    if (!data.ok) {{
      showToast(data.error || "Fehler bei der Aufnahme", true);
      return;
    }}
    pairedCapture = data;
    pairedCapture.mode_prefix = params.mode_prefix;
    pairedCapture.reviewed = {{ top_down: false, side: false }};
    currentSceneId = data.scene_id;
    document.getElementById("brick_class_sel").disabled = true;
    const editorView = document.getElementById("editor_view_sel");
    editorView.style.display = "block";
    editorView.value = "top_down";
    currentEditorView = null;
    loadPairEditorView("top_down");
    showToast("Beide Ansichten aufgenommen. Prüfe die Boxen oben und seitlich.", false);
  }} catch (e) {{
    showToast("Verbindungsfehler zum Kamera-Hub: " + e, true);
  }}
}}

function loadPairEditorView(view) {{
  if (!pairedCapture || !pairedCapture.views[view]) return;
  if (currentEditorView && pairedCapture.views[currentEditorView]) {{
    pairedCapture.views[currentEditorView].bricks = bricks;
  }}
  currentEditorView = view;
  const viewData = pairedCapture.views[view];
  imgNatWidth = viewData.width || 1920;
  imgNatHeight = viewData.height || 1080;
  canvas.width = imgNatWidth;
  canvas.height = imgNatHeight;
  bricks = (viewData.bricks || []).map(b => ({{
    ...b,
    color_name: COLOR_OPTIONS.includes(b.color_name) ? b.color_name : "rot",
    confidence: b.confidence || 0.95,
    keep: true
  }}));
  selectedIdx = bricks.length > 0 ? 0 : -1;
  bgImage = null;
  redrawCanvas();

  const img = new Image();
  img.onload = () => {{
    bgImage = img;
    redrawCanvas();
    renderBrickList();
    pairedCapture.reviewed[view] = true;
    document.getElementById("scene_badge").innerText =
      "Paar: " + currentSceneId + " · " + (view === "side" ? "Seitenansicht" : "Draufsicht");
  }};
  img.src = "data:image/jpeg;base64," + viewData.image_b64;
}}

function switchEditorView(view) {{
  loadPairEditorView(view);
}}

function toggleDrawMode() {{
  drawNewBoxMode = !drawNewBoxMode;
  const btn = document.getElementById("btn_draw_mode");
  if (drawNewBoxMode) {{
    btn.classList.add("active");
    btn.innerText = "🖱️ Mit Maus neue Box aufziehen: AKTIV (im Bild ziehen)";
    canvas.style.cursor = "crosshair";
  }} else {{
    btn.classList.remove("active");
    btn.innerText = "🖱️ Mit Maus neue Box aufziehen: AUS";
    canvas.style.cursor = "default";
  }}
}}

function addDefaultBox() {{
  if (!bgImage) {{
    showToast("Bitte zuerst auf '📸 Foto aufnehmen' klicken!", true);
    return;
  }}
  const offset = (bricks.length % 5) * 45;
  const cx = Math.round(imgNatWidth / 2) - 110 + offset;
  const cy = Math.round(imgNatHeight / 2) - 65 + offset;
  bricks.push({{
    class_id: 1,
    color_name: "rot",
    x1: cx,
    y1: cy,
    x2: cx + 220,
    y2: cy + 125,
    confidence: 1.0,
    keep: true
  }});
  selectedIdx = bricks.length - 1;
  redrawCanvas();
  renderBrickList();
  showToast("Neue Box #" + bricks.length + " hinzugefügt – ziehe sie im Bild auf den gewünschten Stein!", false);
}}

function deleteSelectedBox() {{
  if (selectedIdx < 0 || selectedIdx >= bricks.length) return;
  bricks.splice(selectedIdx, 1);
  selectedIdx = bricks.length > 0 ? Math.min(selectedIdx, bricks.length - 1) : -1;
  redrawCanvas();
  renderBrickList();
}}

function deleteBoxAt(idx) {{
  bricks.splice(idx, 1);
  selectedIdx = bricks.length > 0 ? Math.min(selectedIdx, bricks.length - 1) : -1;
  redrawCanvas();
  renderBrickList();
}}

function getHandles(b) {{
  const mx = (b.x1 + b.x2) / 2;
  const my = (b.y1 + b.y2) / 2;
  return {{
    nw: [b.x1, b.y1],
    n:  [mx,   b.y1],
    ne: [b.x2, b.y1],
    e:  [b.x2, my],
    se: [b.x2, b.y2],
    s:  [mx,   b.y2],
    sw: [b.x1, b.y2],
    w:  [b.x1, my]
  }};
}}

function redrawCanvas() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!bgImage) {{
    ctx.fillStyle = "#11131a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#6b7280";
    ctx.font = "600 22px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Klicke links auf '📸 Foto aufnehmen', um zu starten", canvas.width / 2, canvas.height / 2);
    return;
  }}

  ctx.drawImage(bgImage, 0, 0, canvas.width, canvas.height);

  bricks.forEach((b, idx) => {{
    if (!b.keep) return;
    const isSel = idx === selectedIdx;
    const strokeCol = CLASS_COLORS_HEX[b.class_id] || "#38bdf8";
    const bw = b.x2 - b.x1;
    const bh = b.y2 - b.y1;

    // Leichte Füllung bei Auswahl
    if (isSel) {{
      ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
      ctx.fillRect(b.x1, b.y1, bw, bh);
    }}

    ctx.lineWidth = isSel ? 5 : 4;
    ctx.strokeStyle = isSel ? "#ffffff" : strokeCol;
    ctx.strokeRect(b.x1, b.y1, bw, bh);

    if (isSel) {{
      ctx.lineWidth = 2;
      ctx.strokeStyle = strokeCol;
      ctx.strokeRect(b.x1 - 2, b.y1 - 2, bw + 4, bh + 4);
    }}

    // Label Banner
    const ar = (Math.max(bw, bh) / Math.max(1, Math.min(bw, bh))).toFixed(1);
    const label = "#" + (idx + 1) + " " + CLASS_NAMES[b.class_id] + " (" + b.color_name + ") · AR:" + ar;
    ctx.font = "bold 24px sans-serif";
    const tw = ctx.measureText(label).width;
    const th = 32;
    let ly = b.y1 - th - 4;
    if (ly < 4) ly = b.y1 + 4;

    ctx.fillStyle = strokeCol;
    ctx.fillRect(b.x1, ly, tw + 18, th);
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "left";
    ctx.fillText(label, b.x1 + 9, ly + 24);

    // 8 Resize-Handles für die ausgewählte Box
    if (isSel) {{
      const handles = getHandles(b);
      const hs = 11;
      Object.values(handles).forEach(([hx, hy]) => {{
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(hx - hs, hy - hs, hs * 2, hs * 2);
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = "#0b0c10";
        ctx.strokeRect(hx - hs, hy - hs, hs * 2, hs * 2);
      }});
    }}
  }});
}}

function renderBrickList() {{
  const container = document.getElementById("brick_list_container");
  if (!bgImage) {{
    container.innerHTML = "";
    return;
  }}
  if (bricks.length === 0) {{
    container.innerHTML = "<div style='color:#9ca3af; font-size:0.85rem; padding:8px;'>Keine Boxen vorhanden. Klicke oben auf '➕ Neue Bounding Box hinzufügen' oder ziehe mit der Maus eine Box im Bild auf.</div>";
    return;
  }}

  let html = "";
  bricks.forEach((b, idx) => {{
    const isSel = idx === selectedIdx ? "selected" : "";
    const badgeCol = CLASS_COLORS_HEX[b.class_id] || "#38bdf8";
    const bw = Math.round(b.x2 - b.x1);
    const bh = Math.round(b.y2 - b.y1);
    const ar = (Math.max(bw, bh) / Math.max(1, Math.min(bw, bh))).toFixed(1);

    const clsOpts = [0, 1, 2].map(cid =>
      `<option value="${{cid}}" ${{b.class_id === cid ? "selected" : ""}}>${{CLASS_NAMES[cid]}}</option>`
    ).join("");

    const colOpts = COLOR_OPTIONS.map(cname =>
      `<option value="${{cname}}" ${{b.color_name === cname ? "selected" : ""}}>${{cname}}</option>`
    ).join("");

    html += `
      <div class="brick-row ${{isSel}}" onclick="selectBrick(${{idx}})">
        <div class="brick-badge" style="background:${{badgeCol}};">#${{idx + 1}}</div>
        <select onchange="updateBrickClass(${{idx}}, this.value)" onclick="event.stopPropagation()">
          ${{clsOpts}}
        </select>
        <select onchange="updateBrickColor(${{idx}}, this.value)" onclick="event.stopPropagation()">
          ${{colOpts}}
        </select>
        <div class="coords-info">
          ${{bw}}×${{bh}} px (AR ${{ar}})
        </div>
        <button class="btn btn-del" title="Box löschen" onclick="event.stopPropagation(); deleteBoxAt(${{idx}})">✕</button>
      </div>
    `;
  }});
  container.innerHTML = html;
  document.getElementById("scene_badge").innerText =
    "Szene: " + (currentSceneId || "-") + " (" + bricks.length + " Steine)";
}}

function selectBrick(idx) {{
  window.focus();
  selectedIdx = idx;
  redrawCanvas();
  renderBrickList();
}}

function updateBrickClass(idx, val) {{
  bricks[idx].class_id = parseInt(val, 10);
  selectedIdx = idx;
  redrawCanvas();
  renderBrickList();
}}

function updateBrickColor(idx, val) {{
  bricks[idx].color_name = val;
  selectedIdx = idx;
  redrawCanvas();
  renderBrickList();
}}

function canvasCoords(evt) {{
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return [
    (evt.clientX - rect.left) * scaleX,
    (evt.clientY - rect.top) * scaleY
  ];
}}

function hitTestHandle(b, x, y) {{
  const handles = getHandles(b);
  const hitRadius = 22;
  for (const [name, [hx, hy]] of Object.entries(handles)) {{
    if (Math.abs(x - hx) <= hitRadius && Math.abs(y - hy) <= hitRadius) {{
      return name;
    }}
  }}
  return null;
}}

canvas.addEventListener("mousedown", (evt) => {{
  window.focus();
  if (!bgImage) return;
  const [mx, my] = canvasCoords(evt);

  // 1. Prüfe zuerst Resize-Handles der aktuell ausgewählten Box
  if (selectedIdx >= 0 && selectedIdx < bricks.length) {{
    const hName = hitTestHandle(bricks[selectedIdx], mx, my);
    if (hName) {{
      interactionMode = "resize";
      resizeHandle = hName;
      dragStartX = mx;
      dragStartY = my;
      origBox = {{ ...bricks[selectedIdx] }};
      return;
    }}
  }}

  // 2. Falls Zeichen-Modus aktiv ist -> sofort neue Box aufziehen
  if (drawNewBoxMode) {{
    interactionMode = "create";
    dragStartX = mx;
    dragStartY = my;
    bricks.push({{
      class_id: 1,
      color_name: "rot",
      x1: Math.round(mx),
      y1: Math.round(my),
      x2: Math.round(mx + 10),
      y2: Math.round(my + 10),
      confidence: 1.0,
      keep: true
    }});
    selectedIdx = bricks.length - 1;
    redrawCanvas();
    return;
  }}

  // 3. Prüfe, ob in eine bestehende Box geklickt wurde (kleinste passende Box bevorzugen)
  let hitIdx = -1;
  let bestArea = 1e12;
  for (let i = 0; i < bricks.length; i++) {{
    const b = bricks[i];
    if (mx >= b.x1 && mx <= b.x2 && my >= b.y1 && my <= b.y2) {{
      const area = (b.x2 - b.x1) * (b.y2 - b.y1);
      if (area < bestArea) {{
        bestArea = area;
        hitIdx = i;
      }}
    }}
  }}

  if (hitIdx >= 0) {{
    selectedIdx = hitIdx;
    const hName = hitTestHandle(bricks[selectedIdx], mx, my);
    if (hName) {{
      interactionMode = "resize";
      resizeHandle = hName;
    }} else {{
      interactionMode = "move";
    }}
    dragStartX = mx;
    dragStartY = my;
    origBox = {{ ...bricks[selectedIdx] }};
    redrawCanvas();
    renderBrickList();
    return;
  }}

  // 4. Klick auf leere Bildfläche -> direkt neue Box mit der Maus aufziehen!
  interactionMode = "create";
  dragStartX = mx;
  dragStartY = my;
  bricks.push({{
    class_id: 1,
    color_name: "rot",
    x1: Math.round(mx),
    y1: Math.round(my),
    x2: Math.round(mx + 8),
    y2: Math.round(my + 8),
    confidence: 1.0,
    keep: true
  }});
  selectedIdx = bricks.length - 1;
  redrawCanvas();
}});

window.addEventListener("mousemove", (evt) => {{
  if (!bgImage) return;
  const [mx, my] = canvasCoords(evt);

  if (!interactionMode) {{
    // Cursor-Feedback
    if (drawNewBoxMode) {{
      canvas.style.cursor = "crosshair";
      return;
    }}
    if (selectedIdx >= 0 && selectedIdx < bricks.length) {{
      const h = hitTestHandle(bricks[selectedIdx], mx, my);
      if (h === "nw" || h === "se") {{ canvas.style.cursor = "nwse-resize"; return; }}
      if (h === "ne" || h === "sw") {{ canvas.style.cursor = "nesw-resize"; return; }}
      if (h === "n" || h === "s") {{ canvas.style.cursor = "ns-resize"; return; }}
      if (h === "e" || h === "w") {{ canvas.style.cursor = "ew-resize"; return; }}
    }}
    for (const b of bricks) {{
      if (mx >= b.x1 && mx <= b.x2 && my >= b.y1 && my <= b.y2) {{
        canvas.style.cursor = "move";
        return;
      }}
    }}
    canvas.style.cursor = "crosshair";
    return;
  }}

  const b = bricks[selectedIdx];
  if (!b) return;

  if (interactionMode === "move") {{
    const dx = mx - dragStartX;
    const dy = my - dragStartY;
    const bw = origBox.x2 - origBox.x1;
    const bh = origBox.y2 - origBox.y1;
    b.x1 = Math.max(0, Math.min(imgNatWidth - bw, Math.round(origBox.x1 + dx)));
    b.y1 = Math.max(0, Math.min(imgNatHeight - bh, Math.round(origBox.y1 + dy)));
    b.x2 = b.x1 + bw;
    b.y2 = b.y1 + bh;
    redrawCanvas();
  }} else if (interactionMode === "resize") {{
    let x1 = origBox.x1, y1 = origBox.y1, x2 = origBox.x2, y2 = origBox.y2;
    if (resizeHandle.includes("w")) x1 = Math.min(x2 - 20, Math.max(0, Math.round(mx)));
    if (resizeHandle.includes("e")) x2 = Math.max(x1 + 20, Math.min(imgNatWidth, Math.round(mx)));
    if (resizeHandle.includes("n")) y1 = Math.min(y2 - 20, Math.max(0, Math.round(my)));
    if (resizeHandle.includes("s")) y2 = Math.max(y1 + 20, Math.min(imgNatHeight, Math.round(my)));
    b.x1 = x1; b.y1 = y1; b.x2 = x2; b.y2 = y2;
    redrawCanvas();
  }} else if (interactionMode === "create") {{
    b.x1 = Math.max(0, Math.round(Math.min(dragStartX, mx)));
    b.y1 = Math.max(0, Math.round(Math.min(dragStartY, my)));
    b.x2 = Math.min(imgNatWidth, Math.round(Math.max(dragStartX, mx)));
    b.y2 = Math.min(imgNatHeight, Math.round(Math.max(dragStartY, my)));
    redrawCanvas();
  }}
}});

window.addEventListener("mouseup", () => {{
  if (!interactionMode) return;
  if (interactionMode === "create" && selectedIdx >= 0) {{
    const b = bricks[selectedIdx];
    if ((b.x2 - b.x1) < 24 || (b.y2 - b.y1) < 24) {{
      // Zu kleiner Zufallsklick -> wieder entfernen
      bricks.splice(selectedIdx, 1);
      selectedIdx = bricks.length > 0 ? bricks.length - 1 : -1;
    }} else {{
      // Schätze initiale Klasse anhand Seitenverhältnis
      const bw = b.x2 - b.x1, bh = b.y2 - b.y1;
      const ar = Math.max(bw, bh) / Math.max(1, Math.min(bw, bh));
      b.class_id = ar >= 3.1 ? 2 : (ar >= 1.38 ? 1 : 0);
      if (drawNewBoxMode) toggleDrawMode();
    }}
  }}
  interactionMode = null;
  resizeHandle = null;
  redrawCanvas();
  renderBrickList();
}});

async function saveCurrentSample() {{
  if (!pairedCapture || !currentSceneId || !bgImage) {{
    showToast("Bitte zuerst beide Ansichten aufnehmen.", true);
    return;
  }}
  try {{
    if (currentEditorView) {{
      pairedCapture.views[currentEditorView].bricks = bricks;
    }}
    if (!pairedCapture.reviewed.top_down || !pairedCapture.reviewed.side) {{
      showToast("Bitte prüfe zuerst beide Ansichten im Auswahlfeld des Editors.", true);
      return;
    }}
    const topBoxes = pairedCapture.views.top_down.bricks.filter(b => b.keep !== false);
    const sideBoxes = pairedCapture.views.side.bricks.filter(b => b.keep !== false);
    if (topBoxes.length !== 1 || sideBoxes.length !== 1) {{
      showToast("Für diesen Schritt muss in jeder Ansicht genau eine Box übrig sein.", true);
      return;
    }}
    if (
      topBoxes[0].class_id !== sideBoxes[0].class_id ||
      topBoxes[0].color_name !== sideBoxes[0].color_name
    ) {{
      showToast("Beide Ansichten müssen denselben Steintyp und dieselbe Farbe haben.", true);
      return;
    }}
    const res = await fetch(HUB_BASE + "/studio/save_pair", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{
        scene_id: currentSceneId,
        mode_prefix: pairedCapture.mode_prefix,
        target_folder_type: "raw",
        views: {{
          top_down: pairedCapture.views.top_down.bricks,
          side: pairedCapture.views.side.bricks
        }}
      }})
    }});
    const data = await res.json();
    if (!data.ok) {{
      showToast(data.error || "Fehler beim Speichern", true);
      return;
    }}
    updateCaptureCounters(data);

    showToast(
      "Gespeichert! Beide Bilder gehören zusammen. Du kannst den nächsten Stein aufnehmen.",
      false
    );
    pairedCapture = null;
    currentSceneId = null;
    currentEditorView = null;
    bgImage = null;
    bricks = [];
    selectedIdx = -1;
    document.getElementById("brick_class_sel").disabled = false;
    document.getElementById("editor_view_sel").style.display = "none";
    document.getElementById("scene_badge").innerText = "Bereit für den nächsten Stein";
    redrawCanvas();
    renderBrickList();
  }} catch (e) {{
    showToast("Speicherfehler: " + e, true);
  }}
}}

// Tastatur-Shortcut: Ausgewählte Bounding Box mit Backspace (⌫), Backslash oder Entf (Delete) löschen
window.addEventListener("keydown", (evt) => {{
  const tag = (evt.target && evt.target.tagName) ? evt.target.tagName.toUpperCase() : "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (
    evt.key === "Backspace" ||
    evt.key === "Delete" ||
    evt.code === "Backslash" ||
    evt.keyCode === 8 ||
    evt.keyCode === 46 ||
    evt.keyCode === 220
  ) {{
    if (selectedIdx >= 0 && selectedIdx < bricks.length) {{
      evt.preventDefault();
      deleteSelectedBox();
      showToast("Ausgewählte Box per Tastatur gelöscht.", false);
    }}
  }}
}});

// Initialisiere Canvas & Status beim Laden
redrawCanvas();
refreshStatus();
</script>
</body>
</html>
    """

    components.html(studio_html, height=920, scrolling=True)


if __name__ == "__main__":
    main()
