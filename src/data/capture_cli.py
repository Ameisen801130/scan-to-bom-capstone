"""Kommandozeilen-Tool für schnelle Serienaufnahmen & Auto-Labeling (Phase 1).

Ermöglicht das Aufnehmen und automatische YOLO-Annotieren direkt im Terminal:
    /home/phwt/Desktop/STB/.venv/bin/python -m src.data.capture_cli --mode single_4x2 --count 1
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.data.auto_labeler import detect_and_prelabel_bricks, save_labeled_sample
from src.data.camera import DEFAULT_CONFIG_PATH, CameraConfig, LogitechC920Camera, load_config

CLI_MODES: Dict[str, Tuple[Optional[int], str]] = {
    "single_2x2": (0, "raw"),
    "single_4x2": (1, "raw"),
    "single_6x1": (2, "raw"),
    "mixed": (None, "raw"),
    "background": (-1, "raw"),
    "drift": (None, "drift"),
}


def run_cli_capture(
    mode: str,
    count: int = 1,
    lighting: str = "standard_ringlight",
    color_threshold: float = 28.0,
) -> None:
    """Nimmt `count` Bilder im gewählten Modus auf und speichert Bild + YOLO-Label."""
    if mode not in CLI_MODES:
        raise ValueError(f"Unbekannter Modus: {mode}. Erlaubt: {list(CLI_MODES.keys())}")

    forced_cls, folder_type = CLI_MODES[mode]
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root_dir = Path(cfg["project"]["root_dir"])
    out_dir = (
        root_dir / cfg["data"]["raw_dir"]
        if folder_type == "raw"
        else root_dir / cfg["data"]["drift_dir"]
    )

    cam_cfg = CameraConfig.from_yaml(DEFAULT_CONFIG_PATH)
    with LogitechC920Camera(cam_cfg) as cam:
        for idx in range(1, count + 1):
            if count > 1:
                input(
                    f"[{idx}/{count}] Steine für Modus '{mode}' positionieren/drehen "
                    "und [ENTER] drücken..."
                )
            ok, frame = cam.read_frame()
            if not ok or frame is None:
                raise RuntimeError("Kameraaufnahme fehlgeschlagen.")

            scene_id = datetime.now().strftime("s%Y%m%d_%H%M%S_%f")[:-3]
            stats = cam.compute_image_stats(frame)

            if forced_cls == -1:
                candidates = []
            else:
                candidates = detect_and_prelabel_bricks(
                    frame,
                    forced_class_id=forced_cls,
                    color_diff_threshold=color_threshold,
                )

            img_p, lbl_p, _ = save_labeled_sample(
                bgr_image=frame,
                candidates=candidates,
                output_dir=out_dir,
                scene_id=scene_id,
                capture_mode=mode,
                lighting_condition=lighting,
                image_stats=stats,
            )
            print(
                f"[{idx}/{count}] Gespeichert: {img_p.name} | "
                f"Erkannte Steine: {len(candidates)} -> {lbl_p.name}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="STB – Schnelle LEGO-Kameraaufnahme & Auto-Labeling"
    )
    parser.add_argument(
        "--mode",
        choices=list(CLI_MODES.keys()),
        required=True,
        help="Aufnahmemodus (single_2x2, single_4x2, single_6x1, mixed, background, drift)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help="Anzahl aufzunehmender Bilder in dieser Runde",
    )
    parser.add_argument(
        "--lighting",
        type=str,
        default="standard_ringlight",
        help="Beleuchtungs-Metadatum",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=28.0,
        help="Farbabstands-Schwellwert (Delta-E) zum Tischhintergrund",
    )
    args = parser.parse_args()
    run_cli_capture(
        mode=args.mode,
        count=args.count,
        lighting=args.lighting,
        color_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()

