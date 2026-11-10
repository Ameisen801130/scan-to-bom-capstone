"""Interaktive Streamlit-Anwendung zur Datensatzaufnahme & Auto-Annotation (Phase 1).

Startbefehl auf dem Jetson:
    /home/phwt/Desktop/STB/.venv/bin/streamlit run src/ui/capture_studio.py --server.port 8502

Unterstützt den 6-Runden-Aufnahmeplan für unsere drei LEGO-Bausteintypen:
- Runde 1: Sortenrein `LEGO 2x2` (100 % automatisches Labeling als Klasse 0)
- Runde 2: Sortenrein `LEGO 4x2` (100 % automatisches Labeling als Klasse 1)
- Runde 3: Sortenrein `LEGO 6x1` (100 % automatisches Labeling als Klasse 2)
- Runde 4: Gemischte Szene (`2x2`, `4x2`, `6x1` gemeinsam -> Geometrie-Vorlabeling + Korrekturmöglichkeit)
- Runde 5: Leerbild / Hintergrund (0 Steine)
- Runde 6: Drift-Szenario (veränderte Beleuchtung / Winkel -> speichert in `data/drift_scenarios/`)
"""

from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import streamlit as st

from src.data.auto_labeler import (
    CLASS_ID_TO_NAME,
    BrickCandidate,
    detect_and_prelabel_bricks,
    draw_candidates_preview,
    save_labeled_sample,
)
from src.data.camera import DEFAULT_CONFIG_PATH, CameraConfig, LogitechC920Camera, load_config
from src.data.split import split_dataset_leakage_free
from src.data.validate import validate_raw_dataset

st.set_page_config(
    page_title="STB – LEGO Aufnahme- & Labeling-Studio",
    layout="wide",
)

CAPTURE_MODES = {
    "Runde 1: Nur LEGO 2x2 (Auto-Label Klasse 0)": ("single_2x2", 0, "raw"),
    "Runde 2: Nur LEGO 4x2 (Auto-Label Klasse 1)": ("single_4x2", 1, "raw"),
    "Runde 3: Nur LEGO 6x1 (Auto-Label Klasse 2)": ("single_6x1", 2, "raw"),
    "Runde 4: Gemischte Steine (2x2 + 4x2 + 6x1)": ("mixed_scene", None, "raw"),
    "Runde 5: Leere Arbeitsfläche (0 Steine / Background)": ("background", -1, "raw"),
    "Runde 6: Drift-Szenario (Licht gedimmt / Winkel geändert)": ("drift_scene", None, "drift"),
}


def main() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root_dir = Path(cfg["project"]["root_dir"])
    raw_dir = root_dir / cfg["data"]["raw_dir"]
    drift_dir = root_dir / cfg["data"]["drift_dir"]

    st.title("Scan-to-BOM (STB) – LEGO Aufnahme- & Auto-Labeling-Studio")
    st.markdown(
        "Nimm hier morgen direkt über die **Logitech HD Pro Webcam C920** die "
        "Trainings-, Test- und Drift-Bilder für **LEGO 2x2**, **LEGO 4x2** und **LEGO 6x1** auf."
    )

    with st.sidebar:
        st.header("1. Aufnahmemodus wählen")
        selected_mode_label = st.selectbox(
            "Aktuelle Aufnahmerunde:",
            options=list(CAPTURE_MODES.keys()),
        )
        mode_prefix, forced_cls, target_folder_type = CAPTURE_MODES[selected_mode_label]

        lighting_cond = st.selectbox(
            "Beleuchtungsbedingung (Metadaten):",
            options=[
                "standard_ringlight",
                "ringlight_dimmed",
                "ambient_room_light_only",
                "angled_camera_view",
            ],
            index=0 if target_folder_type == "raw" else 2,
        )

        st.header("2. Detektor-Feinabstimmung")
        color_thresh = st.slider(
            "Hintergrund-Trennschwelle (Delta-E):",
            min_value=12.0,
            max_value=60.0,
            value=28.0,
            step=2.0,
            help="Niedriger = empfindlicher; Höher = blendet leichte Schatten stärker aus.",
        )
        min_area = st.slider(
            "Minimale Steingröße (Pixel²):",
            min_value=200,
            max_value=3000,
            value=600,
            step=100,
        )

        st.divider()
        st.header("3. Datensatz-Status (data/raw)")
        report = validate_raw_dataset(raw_dir=raw_dir)
        st.metric("Gültige Bilder gesamt", report["valid_images"])
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("2x2", report["class_counts"]["LEGO 2x2"])
        col_b.metric("4x2", report["class_counts"]["LEGO 4x2"])
        col_c.metric("6x1", report["class_counts"]["LEGO 6x1"])

        if st.button("Daten validieren & Train/Val/Test-Split aktualisieren"):
            val_rep = validate_raw_dataset(raw_dir=raw_dir)
            if val_rep["valid_images"] > 0:
                split_manifest = split_dataset_leakage_free(raw_dir=raw_dir)
                st.success(
                    f"Split aktualisiert! Szenen: {split_manifest['total_scenes']} "
                    "(0% Data Leakage)."
                )
            else:
                st.warning("Noch keine Bilder in data/raw vorhanden.")

    col_cam, col_review = st.columns([1.15, 1.0])

    with col_cam:
        st.subheader("Schritt 1: Kamera-Foto aufnehmen")
        if st.button("Neues Foto mit Logitech C920 aufnehmen (1080p)", type="primary"):
            cam_cfg = CameraConfig.from_yaml(DEFAULT_CONFIG_PATH)
            with LogitechC920Camera(cam_cfg) as cam:
                ok, frame = cam.read_frame()
                if ok and frame is not None:
                    st.session_state["last_frame_bgr"] = frame
                    st.session_state["last_scene_id"] = datetime.now().strftime(
                        "s%Y%m%d_%H%M%S_%f"
                    )[:-3]
                    st.session_state["last_stats"] = cam.compute_image_stats(frame)
                else:
                    st.error("Kameraaufnahme fehlgeschlagen! Bitte USB-Verbindung prüfen.")

        if "last_frame_bgr" in st.session_state:
            frame_bgr = st.session_state["last_frame_bgr"]
            if forced_cls == -1:
                candidates: List[BrickCandidate] = []
            else:
                candidates = detect_and_prelabel_bricks(
                    frame_bgr,
                    forced_class_id=forced_cls,
                    min_area_px=min_area,
                    color_diff_threshold=color_thresh,
                )
            st.session_state["current_candidates"] = candidates

            preview_bgr = draw_candidates_preview(frame_bgr, candidates)
            preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
            st.image(
                preview_rgb,
                caption=(
                    f"Vorschau ({len(candidates)} Steine erkannt) – "
                    f"Szene: {st.session_state.get('last_scene_id', '')}"
                ),
                use_container_width=True,
            )

    with col_review:
        st.subheader("Schritt 2: Annotationen prüfen & speichern")
        if "last_frame_bgr" not in st.session_state:
            st.info("Klicke links auf **Neues Foto aufnehmen**, um zu starten.")
        else:
            candidates = st.session_state.get("current_candidates", [])
            st.write(f"**Erkannte LEGO-Steine auf dem Tisch:** `{len(candidates)}`")

            updated_candidates: List[BrickCandidate] = []
            for idx, cand in enumerate(candidates, start=1):
                c1, c2, c3 = st.columns([1.4, 1.2, 1.0])
                new_cls_id = c1.selectbox(
                    f"Stein #{idx} (AR={cand.aspect_ratio:.1f})",
                    options=[0, 1, 2],
                    format_func=lambda x: CLASS_ID_TO_NAME[x],
                    index=cand.class_id,
                    key=f"cls_{st.session_state['last_scene_id']}_{idx}",
                )
                new_color = c2.selectbox(
                    f"Farbe #{idx}",
                    options=["rot", "gelb", "blau", "gruen", "orange", "weiss", "grau", "schwarz"],
                    index=(
                        ["rot", "gelb", "blau", "gruen", "orange", "weiss", "grau", "schwarz"].index(cand.color_name)
                        if cand.color_name in ["rot", "gelb", "blau", "gruen", "orange", "weiss", "grau", "schwarz"]
                        else 0
                    ),
                    key=f"col_{st.session_state['last_scene_id']}_{idx}",
                )
                keep = c3.checkbox(
                    "Behalten",
                    value=True,
                    key=f"keep_{st.session_state['last_scene_id']}_{idx}",
                )
                if keep:
                    cand.class_id = int(new_cls_id)
                    cand.class_name = CLASS_ID_TO_NAME[int(new_cls_id)]
                    cand.color_name = new_color
                    updated_candidates.append(cand)

            target_dir = raw_dir if target_folder_type == "raw" else drift_dir
            st.caption(f"Speicherort: `{target_dir}`")

            if st.button("Bild + YOLO-Labels jetzt speichern", type="primary"):
                img_p, lbl_p, _ = save_labeled_sample(
                    bgr_image=st.session_state["last_frame_bgr"],
                    candidates=updated_candidates,
                    output_dir=target_dir,
                    scene_id=st.session_state["last_scene_id"],
                    capture_mode=mode_prefix,
                    lighting_condition=lighting_cond,
                    image_stats=st.session_state.get("last_stats", {}),
                )
                st.success(
                    f"Gespeichert: `{img_p.name}` + `{lbl_p.name}` "
                    f"({len(updated_candidates)} Steine annotiert)!"
                )
                st.rerun()


if __name__ == "__main__":
    main()
