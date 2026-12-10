"""Separates paired, multi-brick assembly capture from single-brick labeling.

Start on the Jetson with:
    .venv/bin/streamlit run src/ui/assembly_capture_studio.py --server.port 8504 --server.address 0.0.0.0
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
    page_title="STB – Baugruppen-Aufnahme",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_camera_service() -> SharedCameraHub:
    """Starts or connects to the shared camera hub on port 8503."""
    return SharedCameraHub(port=SHARED_CAMERA_PORT)


def main() -> None:
    get_camera_service()
    st.markdown(
        """
        <style>
        .block-container {
            padding: 0.5rem 1rem 1rem;
            max-width: 100%;
        }
        header[data-testid="stHeader"] {
            display: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Baugruppen aufnehmen – zwei Ansichten")
    st.caption(
        "Dieses Studio speichert Baugruppen getrennt von Einzelsteinen und dem Produktionsmodell."
    )
    components.html(_studio_html(), height=1450, scrolling=True)


def _studio_html() -> str:
    return r"""
<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body { margin: 0; padding: 10px 14px; background: #0b0c10; color: #f5f5f7; }
  .page { display: grid; gap: 12px; }
  .panel { background: #14161d; border: 1px solid rgba(255,255,255,.12); border-radius: 14px; padding: 14px; }
  .topbar, .row, .toolbar, .inventory-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .topbar { justify-content: space-between; }
  h1 { margin: 0 0 4px; font-size: 1.2rem; }
  .muted, .hint { color: #a1a1aa; font-size: .86rem; line-height: 1.45; }
  .counter { color: #7dd3fc; font-weight: 700; white-space: nowrap; }
  .steps { margin: 8px 0 0; padding-left: 20px; }
  .streams { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .stream { position: relative; overflow: hidden; background: #08090d; border-radius: 10px; }
  .stream img { width: 100%; display: block; }
  .stream-label { position: absolute; top: 8px; left: 8px; background: #111d; padding: 5px 9px; border-radius: 8px; font-size: .8rem; }
  .editor-grid { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(300px, .75fr); gap: 14px; }
  .canvas-wrap { background: #08090d; border: 1px solid #333; border-radius: 10px; overflow: hidden; }
  canvas { width: 100%; height: auto; display: block; cursor: crosshair; }
  button, select { background: #202633; color: #fff; border: 1px solid #4b5563; border-radius: 8px; padding: 8px 11px; font-size: .88rem; }
  button { cursor: pointer; font-weight: 650; }
  button.primary { background: #0e7490; border-color: #0891b2; }
  button.save { background: #15803d; border-color: #22c55e; width: 100%; margin-top: 12px; }
  button.danger { background: #7f1d1d; border-color: #b91c1c; }
  button.active { outline: 2px solid #38bdf8; }
  button:disabled { opacity: .5; cursor: not-allowed; }
  select { min-width: 110px; }
  .inventory { display: grid; gap: 7px; margin: 12px 0; }
  .inventory-row { justify-content: space-between; padding: 8px; border-radius: 8px; background: #1b1f29; }
  .inventory-name { min-width: 125px; font-weight: 700; }
  .visibility-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; align-items: center; margin: 7px 0; }
  .box-list { display: grid; gap: 6px; margin-top: 10px; }
  .box-item { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 7px; background: #1b1f29; border-radius: 8px; }
  .box-item button { padding: 4px 8px; }
  .toast { display: none; padding: 9px 12px; border-radius: 8px; font-weight: 600; }
  .toast.ok { display: block; background: #14532d; color: #dcfce7; }
  .toast.err { display: block; background: #7f1d1d; color: #fee2e2; }
  @media (max-width: 850px) {
    .streams, .editor-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="page">
  <section class="panel topbar">
    <div>
      <h1>Ein Aufbau · drei Bausteine · zwei unabhängige Ansichten</h1>
      <div class="muted">Erste Runde: je ein LEGO 2×2, 4×2 und 6×1, verbunden und ohne Stapelung.</div>
    </div>
    <div class="counter">Gespeicherte Aufbauten: <span id="scene_count">0</span> / 30</div>
  </section>

  <section class="panel">
    <b>So geht's</b>
    <ol class="steps muted">
      <li>Baue einen einfachen, einlagigen Aufbau mit je einem Stein der drei Typen. Stelle die Farben unten passend ein.</li>
      <li>Lass den Aufbau liegen und klicke „Beide Ansichten aufnehmen“.</li>
      <li>Prüfe Drauf- und Seitenansicht getrennt. Zeichne für jeden Stein, den du im Bild sehen kannst, eine eigene Box – auch wenn ein Modell ihn übersehen würde.</li>
      <li>Ist ein Stein in einer Ansicht verdeckt, markiere ihn dort als „Verdeckt“ und zeichne keine Box. In der anderen Ansicht beschriftest du ihn normal.</li>
      <li>Speichere erst, wenn alle drei Teile in beiden Ansichten als sichtbar, teilweise sichtbar oder verdeckt markiert sind.</li>
    </ol>
  </section>

  <section class="panel">
    <div class="streams">
      <div class="stream"><span class="stream-label">Kamera 1 · Draufsicht</span><img id="live_top" alt="Draufsicht lädt..." /></div>
      <div class="stream"><span class="stream-label">Kamera 2 · Seitenansicht</span><img id="live_side" alt="Seitenansicht lädt..." /></div>
    </div>
    <div class="toolbar" style="margin-top:12px">
      <button id="capture_btn" class="primary">1. Beide Ansichten aufnehmen</button>
      <span class="muted">Die aktuellen Bilder werden als gemeinsames Szenenpaar aufgenommen.</span>
    </div>
    <div id="toast" class="toast" style="margin-top:10px"></div>
  </section>

  <section id="editor" class="panel" style="display:none">
    <div class="row" style="justify-content:space-between;margin-bottom:10px">
      <b>2. Boxen und Sichtbarkeit je Ansicht prüfen</b>
      <div class="row">
        <select id="view_select" aria-label="Ansicht wählen">
          <option value="top_down">Draufsicht</option>
          <option value="side">Seitenansicht</option>
        </select>
        <span id="scene_label" class="muted"></span>
      </div>
    </div>
    <div class="editor-grid">
      <div>
        <div class="canvas-wrap"><canvas id="canvas" width="960" height="540"></canvas></div>
        <div class="hint" style="margin-top:8px">
          Box zeichnen: Baustein-ID wählen, „Box zeichnen“ anklicken und im Bild um den sichtbaren Stein ziehen.
          Bei einer teilweise sichtbaren Fläche die sichtbare Ausdehnung umrahmen. Eine falsche Box löschen und neu zeichnen.
        </div>
      </div>
      <div>
        <b>Stückliste dieses Aufbaus</b>
        <div id="inventory" class="inventory"></div>
        <b>Sichtbarkeit in dieser Ansicht</b>
        <div id="visibility"></div>
        <div class="toolbar" style="margin-top:12px">
          <select id="box_brick_select" aria-label="Baustein für Box wählen"></select>
          <button id="draw_btn" class="primary">Box zeichnen: AUS</button>
          <button id="delete_btn" class="danger">Ausgewählte Box löschen</button>
        </div>
        <div id="box_list" class="box-list"></div>
        <button id="save_btn" class="save">3. Paar speichern</button>
      </div>
    </div>
  </section>
</div>

<script>
const HUB_PORT = __HUB_PORT__;
let host = "";
try { host = window.parent.location.hostname; } catch (error) {}
if (!host) host = window.location.hostname || "127.0.0.1";
const HUB_BASE = "http://" + host + ":" + HUB_PORT;

const CLASS_NAMES = {0: "LEGO 2×2", 1: "LEGO 4×2", 2: "LEGO 6×1"};
const CLASS_COLORS = {0: "#f97316", 1: "#22c55e", 2: "#ef4444"};
const COLORS = ["rot", "gelb", "blau", "gruen", "orange", "weiss", "grau", "schwarz"];
const inventory = [
  {brick_id: "B1", class_id: 0, color_name: "rot"},
  {brick_id: "B2", class_id: 1, color_name: "gelb"},
  {brick_id: "B3", class_id: 2, color_name: "blau"}
];
let pair = null;
let currentView = "top_down";
let boxesByView = {top_down: [], side: []};
let visibilityByView = {top_down: {}, side: {}};
let selectedBrickId = "B1";
let drawMode = false;
let drawing = false;
let drawStart = null;
let previewBox = null;
let activeImage = null;
let imageWidth = 1920;
let imageHeight = 1080;

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
document.getElementById("live_top").src = HUB_BASE + "/stream.mjpg";
document.getElementById("live_side").src = HUB_BASE + "/stream2.mjpg";

function showToast(message, isError=false) {
  const toast = document.getElementById("toast");
  toast.textContent = message;
  toast.className = "toast " + (isError ? "err" : "ok");
}

async function refreshStatus() {
  const response = await fetch(HUB_BASE + "/studio/assembly_status");
  const data = await response.json();
  if (!response.ok || !data.ok) throw new Error(data.error || "Status konnte nicht geladen werden.");
  document.getElementById("scene_count").textContent = data.scene_count;
}

function defaultVisibility() {
  return Object.fromEntries(inventory.map((brick) => [brick.brick_id, "visible"]));
}

function renderInventory() {
  document.getElementById("inventory").innerHTML = inventory.map((brick) => `
    <div class="inventory-row">
      <span class="inventory-name">${brick.brick_id} · ${CLASS_NAMES[brick.class_id]}</span>
      <select class="color_select" data-brick-id="${brick.brick_id}" aria-label="Farbe ${brick.brick_id}">
        ${COLORS.map((color) => `<option value="${color}" ${color === brick.color_name ? "selected" : ""}>${color}</option>`).join("")}
      </select>
    </div>
  `).join("");
  document.querySelectorAll(".color_select").forEach((select) => {
    select.addEventListener("change", (event) => {
      const brick = inventory.find((item) => item.brick_id === event.target.dataset.brickId);
      brick.color_name = event.target.value;
      renderCanvas();
      renderBoxList();
    });
  });
}

function renderVisibility() {
  const labels = {
    visible: "Sichtbar",
    partially_visible: "Teilweise sichtbar",
    hidden: "Verdeckt"
  };
  document.getElementById("visibility").innerHTML = inventory.map((brick) => `
    <label class="visibility-row">
      <span>${brick.brick_id} · ${CLASS_NAMES[brick.class_id]}</span>
      <select class="visibility_select" data-brick-id="${brick.brick_id}">
        ${Object.entries(labels).map(([value, label]) => `<option value="${value}" ${visibilityByView[currentView][brick.brick_id] === value ? "selected" : ""}>${label}</option>`).join("")}
      </select>
    </label>
  `).join("");
  document.querySelectorAll(".visibility_select").forEach((select) => {
    select.addEventListener("change", (event) => {
      const brickId = event.target.dataset.brickId;
      visibilityByView[currentView][brickId] = event.target.value;
      if (event.target.value === "hidden") {
        boxesByView[currentView] = boxesByView[currentView].filter((box) => box.brick_id !== brickId);
      }
      renderBoxSelector();
      renderBoxList();
      renderCanvas();
    });
  });
}

function renderBoxSelector() {
  const available = inventory.filter((brick) => visibilityByView[currentView][brick.brick_id] !== "hidden");
  const selector = document.getElementById("box_brick_select");
  if (!available.some((brick) => brick.brick_id === selectedBrickId)) {
    selectedBrickId = available.length ? available[0].brick_id : "";
  }
  selector.innerHTML = available.map((brick) =>
    `<option value="${brick.brick_id}" ${brick.brick_id === selectedBrickId ? "selected" : ""}>${brick.brick_id} · ${CLASS_NAMES[brick.class_id]}</option>`
  ).join("");
  selector.disabled = available.length === 0;
}

function renderBoxList() {
  const boxes = boxesByView[currentView];
  document.getElementById("box_list").innerHTML = boxes.length
    ? boxes.map((box, index) => {
        const brick = inventory.find((item) => item.brick_id === box.brick_id);
        return `<div class="box-item">
          <span>${box.brick_id} · ${CLASS_NAMES[brick.class_id]} (${brick.color_name})</span>
          <button class="danger" data-delete-index="${index}">Löschen</button>
        </div>`;
      }).join("")
    : `<div class="muted">Noch keine Boxen in dieser Ansicht.</div>`;
  document.querySelectorAll("[data-delete-index]").forEach((button) => {
    button.addEventListener("click", () => removeBox(Number(button.dataset.deleteIndex)));
  });
}

function renderCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!activeImage) {
    ctx.fillStyle = "#11131a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#a1a1aa";
    ctx.font = "22px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Nimm zuerst beide Ansichten auf.", canvas.width / 2, canvas.height / 2);
    return;
  }
  ctx.drawImage(activeImage, 0, 0, canvas.width, canvas.height);
  boxesByView[currentView].forEach((box) => {
    const brick = inventory.find((item) => item.brick_id === box.brick_id);
    ctx.lineWidth = 5;
    ctx.strokeStyle = CLASS_COLORS[brick.class_id];
    ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
    const label = `${box.brick_id} · ${CLASS_NAMES[brick.class_id]} (${brick.color_name})`;
    ctx.font = "bold 22px sans-serif";
    const labelWidth = ctx.measureText(label).width + 16;
    const labelY = Math.max(0, box.y1 - 32);
    ctx.fillStyle = CLASS_COLORS[brick.class_id];
    ctx.fillRect(box.x1, labelY, labelWidth, 30);
    ctx.fillStyle = "#fff";
    ctx.textAlign = "left";
    ctx.fillText(label, box.x1 + 8, labelY + 22);
  });
  if (previewBox) {
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 4;
    ctx.setLineDash([8, 6]);
    ctx.strokeRect(previewBox.x1, previewBox.y1, previewBox.x2 - previewBox.x1, previewBox.y2 - previewBox.y1);
    ctx.setLineDash([]);
  }
}

function renderEditorControls() {
  renderInventory();
  renderVisibility();
  renderBoxSelector();
  renderBoxList();
  renderCanvas();
}

function loadView(view) {
  currentView = view;
  const viewData = pair.views[view];
  imageWidth = viewData.width;
  imageHeight = viewData.height;
  canvas.width = imageWidth;
  canvas.height = imageHeight;
  activeImage = null;
  renderCanvas();
  document.getElementById("scene_label").textContent = `Szenen-ID: ${pair.scene_id}`;
  const image = new Image();
  image.onload = () => {
    activeImage = image;
    renderEditorControls();
  };
  image.onerror = () => showToast(`Bild der Ansicht ${view} konnte nicht geladen werden.`, true);
  image.src = "data:image/jpeg;base64," + viewData.image_b64;
}

async function capturePair() {
  const button = document.getElementById("capture_btn");
  button.disabled = true;
  showToast("Nehme beide Bilder auf. Bitte den Aufbau nicht bewegen.");
  try {
    const response = await fetch(HUB_BASE + "/studio/snap_pair", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({forced_class_id: -1})
    });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || "Aufnahme fehlgeschlagen.");
    pair = data;
    boxesByView = {top_down: [], side: []};
    visibilityByView = {top_down: defaultVisibility(), side: defaultVisibility()};
    drawMode = false;
    document.getElementById("draw_btn").classList.remove("active");
    document.getElementById("draw_btn").textContent = "Box zeichnen: AUS";
    activeImage = null;
    document.getElementById("editor").style.display = "block";
    document.getElementById("view_select").value = "top_down";
    loadView("top_down");
    showToast("Paar aufgenommen. Beschrifte jetzt jede Ansicht getrennt.");
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.disabled = Boolean(pair);
  }
}

function toggleDrawMode() {
  drawMode = !drawMode;
  const button = document.getElementById("draw_btn");
  button.classList.toggle("active", drawMode);
  button.textContent = drawMode ? "Box zeichnen: AN" : "Box zeichnen: AUS";
  canvas.style.cursor = drawMode ? "crosshair" : "default";
}

function canvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(canvas.width, (event.clientX - rect.left) * canvas.width / rect.width)),
    y: Math.max(0, Math.min(canvas.height, (event.clientY - rect.top) * canvas.height / rect.height))
  };
}

canvas.addEventListener("mousedown", (event) => {
  if (!drawMode || !activeImage || !selectedBrickId) return;
  drawing = true;
  drawStart = canvasPoint(event);
  previewBox = {x1: drawStart.x, y1: drawStart.y, x2: drawStart.x, y2: drawStart.y};
});

canvas.addEventListener("mousemove", (event) => {
  if (!drawing || !drawStart) return;
  const point = canvasPoint(event);
  previewBox = {
    x1: Math.min(drawStart.x, point.x),
    y1: Math.min(drawStart.y, point.y),
    x2: Math.max(drawStart.x, point.x),
    y2: Math.max(drawStart.y, point.y)
  };
  renderCanvas();
});

canvas.addEventListener("mouseup", () => {
  if (!drawing || !previewBox) return;
  drawing = false;
  if (previewBox.x2 - previewBox.x1 < 4 || previewBox.y2 - previewBox.y1 < 4) {
    previewBox = null;
    renderCanvas();
    showToast("Die Box ist zu klein. Ziehe sie bitte erneut um den Stein.", true);
    return;
  }
  const newBox = {
    brick_id: selectedBrickId,
    x1: Math.round(previewBox.x1),
    y1: Math.round(previewBox.y1),
    x2: Math.round(previewBox.x2),
    y2: Math.round(previewBox.y2)
  };
  const existing = boxesByView[currentView].findIndex((box) => box.brick_id === selectedBrickId);
  if (existing >= 0) boxesByView[currentView][existing] = newBox;
  else boxesByView[currentView].push(newBox);
  previewBox = null;
  renderBoxList();
  renderCanvas();
  showToast(`Box für ${selectedBrickId} gesetzt.`);
});

function removeBox(index) {
  boxesByView[currentView].splice(index, 1);
  renderBoxList();
  renderCanvas();
}

function deleteSelectedBox() {
  const index = boxesByView[currentView].findIndex((box) => box.brick_id === selectedBrickId);
  if (index >= 0) removeBox(index);
}

function validateLabels() {
  for (const view of ["top_down", "side"]) {
    const stateById = visibilityByView[view];
    const boxes = boxesByView[view];
    for (const brick of inventory) {
      const count = boxes.filter((box) => box.brick_id === brick.brick_id).length;
      const state = stateById[brick.brick_id];
      if (state === "hidden" && count !== 0) {
        return `${brick.brick_id} ist in ${view} verdeckt, hat aber eine Box.`;
      }
      if (state !== "hidden" && count !== 1) {
        return `${brick.brick_id} ist in ${view} sichtbar und benötigt genau eine Box.`;
      }
    }
  }
  return null;
}

async function savePair() {
  if (!pair) return;
  const validationError = validateLabels();
  if (validationError) {
    showToast(validationError, true);
    return;
  }
  const button = document.getElementById("save_btn");
  button.disabled = true;
  try {
    const payload = {
      scene_id: pair.scene_id,
      inventory,
      views: {
        top_down: {visibility: visibilityByView.top_down, bricks: boxesByView.top_down},
        side: {visibility: visibilityByView.side, bricks: boxesByView.side}
      }
    };
    const response = await fetch(HUB_BASE + "/studio/save_assembly_pair", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || "Speichern fehlgeschlagen.");
    document.getElementById("scene_count").textContent = data.scene_count;
    pair = null;
    activeImage = null;
    document.getElementById("editor").style.display = "none";
    document.getElementById("capture_btn").disabled = false;
    showToast(`Aufbau gespeichert (${data.scene_count}/30). Die Bilder und Labels liegen getrennt vom Einzelstein-Datensatz.`);
    await refreshStatus();
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.disabled = false;
  }
}

document.getElementById("capture_btn").addEventListener("click", capturePair);
document.getElementById("view_select").addEventListener("change", (event) => loadView(event.target.value));
document.getElementById("draw_btn").addEventListener("click", toggleDrawMode);
document.getElementById("delete_btn").addEventListener("click", deleteSelectedBox);
document.getElementById("box_brick_select").addEventListener("change", (event) => { selectedBrickId = event.target.value; });
document.getElementById("save_btn").addEventListener("click", savePair);
refreshStatus().catch((error) => showToast(error.message, true));
</script>
</body>
</html>
""".replace("__HUB_PORT__", str(SHARED_CAMERA_PORT))


if __name__ == "__main__":
    main()
