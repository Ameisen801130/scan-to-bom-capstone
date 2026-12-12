"""Gemeinsamer Dual-Kamera- & Labeling-Hub für Scan-to-BOM (Port 8503).

Unterstützt gleichzeitig zwei angeschlossene USB-Kameras am Jetson Orin NX:
1. **Kamera 1 (Top-Down · Logitech C920):**
   - `GET /stream.mjpg`: Flüssiger 60-Hz-MJPEG-Videostream (Kamera 1 Top-Down)
   - `GET /frame.jpg`: Aktuelles 1920x1080-Vollbild (Kamera 1 Top-Down)
2. **Kamera 2 (Seitenansicht / 2. Perspektive · Logitech C930e):**
   - `GET /stream2.mjpg`: Flüssiger 60-Hz-MJPEG-Videostream (Kamera 2 Seitenansicht)
   - `GET /frame2.jpg`: Aktuelles 1920x1080-Vollbild (Kamera 2 Seitenansicht)
3. **Interaktive Studio-API (0% Refresh):**
   - `GET  /studio/status`
   - `POST /studio/snap`
   - `POST /studio/save`
"""

from datetime import datetime
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse
import urllib.request

import cv2
import numpy as np

from src.data.auto_labeler import (
    CLASS_ID_TO_NAME,
    BrickCandidate,
    detect_and_prelabel_bricks,
    save_labeled_sample,
)
from src.data.assembly_capture import (
    count_assembly_scenes,
    list_assembly_scenes,
    load_assembly_pair,
    save_assembly_pair,
    update_assembly_pair,
)
from src.data.camera import (
    DEFAULT_CONFIG_PATH,
    CameraConfig,
    LogitechC920Camera,
    calibrate_camera_focus,
    load_config,
)
from src.data.split import split_dataset_leakage_free

SHARED_CAMERA_PORT = 8503


def _is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _resolve_second_camera_device(primary_source: Optional[str]) -> Optional[str]:
    """Ermittelt den Gerätenamen der zweiten angeschlossenen USB-Kamera (z. B. C930e)."""
    primary_real = os.path.realpath(primary_source) if primary_source and os.path.exists(str(primary_source)) else str(primary_source or "")
    by_ids = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
    # Bevorzuge C930e als Seitenkamera, sonst jede index0-Kamera != primary_real
    for b in by_ids:
        real = os.path.realpath(b)
        if "C930" in b and real != primary_real:
            return real
    for b in by_ids:
        real = os.path.realpath(b)
        if real != primary_real:
            return real
    return None


def _compute_dataset_counts(
    raw_dir: Path,
    drift_dir: Path,
    side_raw_dir: Optional[Path] = None,
    side_drift_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    drift_dir.mkdir(parents=True, exist_ok=True)
    assembly_count = len(list(raw_dir.glob("assembly_scene_*.jpg")))
    total_raw_count = len(list(raw_dir.glob("*.jpg")))
    drift_count = len(list(drift_dir.glob("*.jpg")))

    c_2x2, c_4x2, c_6x1 = 0, 0, 0
    for jf in raw_dir.glob("*.json"):
        try:
            meta = json.loads(jf.read_text(encoding="utf-8"))
            cc = meta.get("class_counts", {})
            c_2x2 += int(cc.get("LEGO 2x2", 0))
            c_4x2 += int(cc.get("LEGO 4x2", 0))
            c_6x1 += int(cc.get("LEGO 6x1", 0))
        except Exception:
            pass

    side_class_counts = {
        "LEGO 2x2": 0,
        "LEGO 4x2": 0,
        "LEGO 6x1": 0,
    }
    if side_raw_dir is not None:
        for image_path in side_raw_dir.glob("side_*.jpg"):
            metadata_path = image_path.with_suffix(".json")
            if not metadata_path.exists():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            class_counts = metadata.get("class_counts", {})
            for class_name in side_class_counts:
                side_class_counts[class_name] += int(class_counts.get(class_name, 0))

    return {
        "assembly_count": assembly_count,
        "total_raw_count": total_raw_count,
        "drift_count": drift_count,
        "side_capture_count": (
            len(list(side_raw_dir.glob("side_*.jpg"))) if side_raw_dir else 0
        ),
        "side_class_counts": side_class_counts,
        "side_drift_count": (
            len(list(side_drift_dir.glob("side_*.jpg"))) if side_drift_dir else 0
        ),
        "class_counts": {
            "LEGO 2x2": c_2x2,
            "LEGO 4x2": c_4x2,
            "LEGO 6x1": c_6x1,
        },
    }


def _build_candidates_from_editor(
    frame: np.ndarray, bricks_in: List[Dict[str, Any]]
) -> List[BrickCandidate]:
    img_h, img_w = frame.shape[:2]
    candidates: List[BrickCandidate] = []
    for brick in bricks_in:
        if not brick.get("keep", True):
            continue
        cls_id = int(brick.get("class_id", 1))
        color_name = str(brick.get("color_name", "rot"))
        x1 = max(0, min(img_w - 4, int(round(float(brick.get("x1", 0))))))
        y1 = max(0, min(img_h - 4, int(round(float(brick.get("y1", 0))))))
        x2 = max(x1 + 4, min(img_w, int(round(float(brick.get("x2", 50))))))
        y2 = max(y1 + 4, min(img_h, int(round(float(brick.get("y2", 50))))))

        width = float(x2 - x1)
        height = float(y2 - y1)
        aspect_ratio = round(max(width, height) / max(1.0, min(width, height)), 3)
        candidates.append(
            BrickCandidate(
                class_id=cls_id,
                class_name=CLASS_ID_TO_NAME.get(cls_id, "LEGO 4x2"),
                confidence=float(brick.get("confidence", 1.0)),
                bbox_xyxy=(x1, y1, x2, y2),
                yolo_xywhn=(
                    round(((x1 + x2) / 2.0) / float(img_w), 6),
                    round(((y1 + y2) / 2.0) / float(img_h), 6),
                    round(width / float(img_w), 6),
                    round(height / float(img_h), 6),
                ),
                aspect_ratio=aspect_ratio,
                contour_area=round(width * height, 1),
                solidity=0.95,
                extent=0.90,
                rotation_deg=0.0,
                color_name=color_name,
            )
        )
    return candidates


class SharedCameraHub:
    """Stellt Dual-Kamera-MJPEG-Streams (/stream.mjpg & /stream2.mjpg) und Studio-API bereit."""

    def __init__(self, port: int = SHARED_CAMERA_PORT) -> None:
        self.port = port
        self.cfg = load_config(DEFAULT_CONFIG_PATH)
        self.root_dir = Path(self.cfg["project"]["root_dir"])
        self.raw_dir = self.root_dir / self.cfg["data"]["raw_dir"]
        self.drift_dir = self.root_dir / self.cfg["data"]["drift_dir"]
        self.side_raw_dir = self.root_dir / "data" / "raw_side"
        self.side_drift_dir = self.root_dir / "data" / "drift_side"
        self.assembly_raw_dir = self.root_dir / "data" / "raw_assemblies"

        self.cam_cfg = CameraConfig.from_yaml(DEFAULT_CONFIG_PATH)
        self.cam: Optional[LogitechC920Camera] = None
        self.cap2: Optional[cv2.VideoCapture] = None
        self.cam2_dev: Optional[str] = None

        self.lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_preview_jpeg: Optional[bytes] = None
        self.latest_full_jpeg: Optional[bytes] = None

        self.lock2 = threading.Lock()
        self.latest_frame2: Optional[np.ndarray] = None
        self.latest_preview_jpeg2: Optional[bytes] = None
        self.latest_full_jpeg2: Optional[bytes] = None

        self.snapped_frames: Dict[str, np.ndarray] = {}
        self.snapped_camera_views: Dict[str, str] = {}
        self.snapped_pairs: Dict[str, Dict[str, np.ndarray]] = {}
        self.zoom_state_path = self.root_dir / "configs" / "camera_zoom_state.json"
        default_cam1_zoom = int(
            self.cfg.get("camera", {}).get("controls", {}).get("zoom_absolute", 185)
        )
        saved_cam_ctrl = self._load_zoom_state(default_cam1=default_cam1_zoom, default_cam2=100)
        self.cam1_zoom_percent: int = saved_cam_ctrl["cam1"]
        self.cam2_zoom_percent: int = saved_cam_ctrl["cam2"]
        self.cam1_brightness_percent: int = saved_cam_ctrl["cam1_bright"]
        self.cam2_brightness_percent: int = saved_cam_ctrl["cam2_bright"]
        self.running = True
        self.is_master = False

        self._try_become_master()

    def _load_zoom_state(self, default_cam1: int = 185, default_cam2: int = 100) -> Dict[str, int]:
        cam1 = max(100, min(400, int(default_cam1)))
        cam2 = max(100, min(400, int(default_cam2)))
        cam1_bright = 100
        cam2_bright = 100
        try:
            if self.zoom_state_path.exists():
                data = json.loads(self.zoom_state_path.read_text(encoding="utf-8"))
                if "cam1" in data:
                    cam1 = max(100, min(400, int(data["cam1"])))
                if "cam2" in data:
                    cam2 = max(100, min(400, int(data["cam2"])))
                if "cam1_bright" in data:
                    cam1_bright = max(50, min(150, int(data["cam1_bright"])))
                if "cam2_bright" in data:
                    cam2_bright = max(50, min(150, int(data["cam2_bright"])))
        except Exception:
            pass
        return {
            "cam1": cam1,
            "cam2": cam2,
            "cam1_bright": cam1_bright,
            "cam2_bright": cam2_bright,
        }

    def _save_zoom_state(self) -> None:
        try:
            self.zoom_state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "cam1": int(self.cam1_zoom_percent),
                "cam2": int(self.cam2_zoom_percent),
                "cam1_bright": int(self.cam1_brightness_percent),
                "cam2_bright": int(self.cam2_brightness_percent),
            }
            self.zoom_state_path.write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    @staticmethod
    def _apply_brightness(frame: np.ndarray, bright_pct: int) -> np.ndarray:
        if bright_pct == 100:
            return frame
        beta = int(round((bright_pct - 100) * 1.5))
        return cv2.convertScaleAbs(frame, alpha=1.0, beta=beta)

    @staticmethod
    def _apply_digital_zoom(frame: np.ndarray, zoom_pct: int) -> np.ndarray:
        if zoom_pct <= 100:
            return frame
        h, w = frame.shape[:2]
        factor = zoom_pct / 100.0
        crop_w = max(160, int(round(w / factor)))
        crop_h = max(90, int(round(h / factor)))
        x1 = (w - crop_w) // 2
        y1 = (h - crop_h) // 2
        cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    def _try_become_master(self) -> None:
        if _is_port_in_use(self.port):
            self.is_master = False
            return

        parent = self

        class HubHandler(BaseHTTPRequestHandler):
            def _send_cors_headers(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

            def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status_code)
                self._send_cors_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(204)
                self._send_cors_headers()
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/cam1/zoom"):
                    qs = parse_qs(urlparse(self.path).query)
                    if "val" in qs:
                        try:
                            val = int(qs["val"][0])
                        except Exception:
                            val = parent.cam1_zoom_percent
                        parent.cam1_zoom_percent = max(100, min(400, val))
                        parent._save_zoom_state()
                    self._send_json(200, {"ok": True, "zoom": parent.cam1_zoom_percent})
                    return

                if self.path.startswith("/cam2/zoom"):
                    qs = parse_qs(urlparse(self.path).query)
                    if "val" in qs:
                        try:
                            val = int(qs["val"][0])
                        except Exception:
                            val = parent.cam2_zoom_percent
                        parent.cam2_zoom_percent = max(100, min(400, val))
                        parent._save_zoom_state()
                    self._send_json(200, {"ok": True, "zoom": parent.cam2_zoom_percent})
                    return

                if self.path.startswith("/cam1/brightness"):
                    qs = parse_qs(urlparse(self.path).query)
                    if "val" in qs:
                        try:
                            val = int(qs["val"][0])
                        except Exception:
                            val = parent.cam1_brightness_percent
                        parent.cam1_brightness_percent = max(50, min(150, val))
                        parent._save_zoom_state()
                    self._send_json(200, {"ok": True, "brightness": parent.cam1_brightness_percent})
                    return

                if self.path.startswith("/cam2/brightness"):
                    qs = parse_qs(urlparse(self.path).query)
                    if "val" in qs:
                        try:
                            val = int(qs["val"][0])
                        except Exception:
                            val = parent.cam2_brightness_percent
                        parent.cam2_brightness_percent = max(50, min(150, val))
                        parent._save_zoom_state()
                    self._send_json(200, {"ok": True, "brightness": parent.cam2_brightness_percent})
                    return

                if self.path.startswith("/studio/status"):
                    counts = _compute_dataset_counts(
                        parent.raw_dir,
                        parent.drift_dir,
                        parent.side_raw_dir,
                        parent.side_drift_dir,
                    )
                    self._send_json(200, {"ok": True, **counts})
                    return

                if self.path.startswith("/studio/assembly_status"):
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "scene_count": count_assembly_scenes(
                                parent.assembly_raw_dir
                            ),
                            "target_scenes": 80,
                        },
                    )
                    return

                route = urlparse(self.path)
                if route.path == "/studio/assembly_scenes":
                    self._send_json(
                        200,
                        {"ok": True, "scenes": list_assembly_scenes(parent.assembly_raw_dir)},
                    )
                    return

                if route.path == "/studio/assembly_scene":
                    query = parse_qs(route.query)
                    scene_ids = query.get("scene_id", [])
                    if len(scene_ids) != 1:
                        self._send_json(
                            400, {"ok": False, "error": "Eine Szenen-ID wird benötigt."}
                        )
                        return
                    try:
                        frames, manifest = load_assembly_pair(
                            parent.assembly_raw_dir, scene_ids[0]
                        )
                        views_out: Dict[str, Dict[str, Any]] = {}
                        for view in ("top_down", "side"):
                            frame = frames[view]
                            ret, jpg_buf = cv2.imencode(
                                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                            )
                            if not ret:
                                raise OSError(
                                    f"Bild für Ansicht {view} konnte nicht kodiert werden."
                                )
                            height, width = frame.shape[:2]
                            view_manifest = manifest["views"][view]
                            views_out[view] = {
                                "width": int(width),
                                "height": int(height),
                                "image_b64": base64.b64encode(
                                    jpg_buf.tobytes()
                                ).decode("ascii"),
                                "visibility": view_manifest["visibility"],
                                "bricks": [
                                    {
                                        "brick_id": brick["brick_id"],
                                        "x1": int(brick["bbox_xyxy"][0]),
                                        "y1": int(brick["bbox_xyxy"][1]),
                                        "x2": int(brick["bbox_xyxy"][2]),
                                        "y2": int(brick["bbox_xyxy"][3]),
                                    }
                                    for brick in view_manifest["bricks"]
                                ],
                            }
                    except FileNotFoundError as exc:
                        self._send_json(404, {"ok": False, "error": str(exc)})
                        return
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                        return
                    except OSError as exc:
                        self._send_json(
                            500,
                            {
                                "ok": False,
                                "error": f"Szene konnte nicht geladen werden: {exc}",
                            },
                        )
                        return

                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "scene_id": scene_ids[0],
                            "inventory": manifest["inventory"],
                            "views": views_out,
                        },
                    )
                    return

                if self.path.startswith("/frame2.jpg"):
                    with parent.lock2:
                        full_bytes = parent.latest_full_jpeg2
                    if full_bytes is None:
                        self.send_response(503)
                        self._send_cors_headers()
                        self.end_headers()
                        return
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Content-Length", str(len(full_bytes)))
                    self.end_headers()
                    self.wfile.write(full_bytes)
                    return

                if self.path.startswith("/frame.jpg"):
                    with parent.lock:
                        full_bytes = parent.latest_full_jpeg
                    if full_bytes is None:
                        self.send_response(503)
                        self._send_cors_headers()
                        self.end_headers()
                        return
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Content-Length", str(len(full_bytes)))
                    self.end_headers()
                    self.wfile.write(full_bytes)
                    return

                if self.path.startswith("/stream2.mjpg"):
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=FRAME"
                    )
                    self.end_headers()
                    try:
                        while parent.running:
                            with parent.lock2:
                                jpg_bytes = parent.latest_preview_jpeg2
                            if jpg_bytes is not None:
                                self.wfile.write(b"--FRAME\r\n")
                                self.send_header("Content-Type", "image/jpeg")
                                self.send_header("Content-Length", str(len(jpg_bytes)))
                                self.end_headers()
                                self.wfile.write(jpg_bytes)
                                self.wfile.write(b"\r\n")
                            time.sleep(0.016)
                    except Exception:
                        pass
                    return

                # Standard: /stream.mjpg (Kamera 1 Top-Down)
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=FRAME"
                )
                self.end_headers()
                try:
                    while parent.running:
                        with parent.lock:
                            jpg_bytes = parent.latest_preview_jpeg
                        if jpg_bytes is not None:
                            self.wfile.write(b"--FRAME\r\n")
                            self.send_header("Content-Type", "image/jpeg")
                            self.send_header("Content-Length", str(len(jpg_bytes)))
                            self.end_headers()
                            self.wfile.write(jpg_bytes)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.016)
                except Exception:
                    pass

            def do_POST(self) -> None:  # noqa: N802
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
                try:
                    req = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    req = {}

                if self.path == "/studio/update_assembly_pair":
                    try:
                        saved = update_assembly_pair(
                            dataset_dir=parent.assembly_raw_dir,
                            scene_id=str(req.get("scene_id", "")),
                            inventory=req.get("inventory"),
                            views=req.get("views"),
                        )
                    except FileNotFoundError as exc:
                        self._send_json(404, {"ok": False, "error": str(exc)})
                        return
                    except ValueError as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                        return
                    except OSError as exc:
                        self._send_json(
                            500,
                            {
                                "ok": False,
                                "error": f"Korrektur konnte nicht gespeichert werden: {exc}",
                            },
                        )
                        return
                    self._send_json(200, {"ok": True, **saved})
                    return

                if self.path == "/studio/snap_pair":
                    frames: Dict[str, np.ndarray] = {}
                    for view, frame_lock, frame_attr in (
                        ("top_down", parent.lock, "latest_frame"),
                        ("side", parent.lock2, "latest_frame2"),
                    ):
                        with frame_lock:
                            latest_frame = getattr(parent, frame_attr)
                            if latest_frame is not None:
                                frames[view] = latest_frame.copy()
                    if len(frames) != 2:
                        missing_view = "side" if "side" not in frames else "top-down"
                        self._send_json(
                            503,
                            {
                                "ok": False,
                                "error": f"Kameraansicht {missing_view} liefert noch kein Bild.",
                            },
                        )
                        return

                    scene_id = datetime.now().strftime("s%Y%m%d_%H%M%S_%f")[:-3]
                    with parent.lock:
                        if len(parent.snapped_pairs) >= 5:
                            oldest = next(iter(parent.snapped_pairs))
                            parent.snapped_pairs.pop(oldest, None)
                        parent.snapped_pairs[scene_id] = frames

                    forced_cls = req.get("forced_class_id")
                    views_out: Dict[str, Dict[str, Any]] = {}
                    for view, frame in frames.items():
                        candidates = (
                            []
                            if forced_cls == -1
                            else detect_and_prelabel_bricks(
                                frame,
                                forced_class_id=forced_cls,
                                min_area_px=500,
                                color_diff_threshold=24.0,
                            )
                        )
                        ret, jpg_buf = cv2.imencode(
                            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                        )
                        if not ret:
                            self._send_json(
                                500,
                                {
                                    "ok": False,
                                    "error": f"Bild für Ansicht {view} konnte nicht kodiert werden.",
                                },
                            )
                            return
                        h, w = frame.shape[:2]
                        views_out[view] = {
                            "width": int(w),
                            "height": int(h),
                            "image_b64": base64.b64encode(
                                jpg_buf.tobytes()
                            ).decode("ascii"),
                            "bricks": [
                                {
                                    "id": idx,
                                    "class_id": int(candidate.class_id),
                                    "color_name": str(candidate.color_name),
                                    "x1": int(candidate.bbox_xyxy[0]),
                                    "y1": int(candidate.bbox_xyxy[1]),
                                    "x2": int(candidate.bbox_xyxy[2]),
                                    "y2": int(candidate.bbox_xyxy[3]),
                                    "confidence": float(candidate.confidence),
                                }
                                for idx, candidate in enumerate(candidates, start=1)
                            ],
                        }
                    self._send_json(
                        200,
                        {"ok": True, "scene_id": scene_id, "views": views_out},
                    )
                    return

                if self.path.startswith("/studio/snap"):
                    camera_view = str(req.get("camera_view", "top_down"))
                    if camera_view not in ("top_down", "side"):
                        self._send_json(
                            400,
                            {"ok": False, "error": "Unbekannte Kameraansicht."},
                        )
                        return

                    frame_lock = parent.lock2 if camera_view == "side" else parent.lock
                    frame_attr = (
                        "latest_frame2" if camera_view == "side" else "latest_frame"
                    )
                    with frame_lock:
                        latest_frame = getattr(parent, frame_attr)
                        frame = latest_frame.copy() if latest_frame is not None else None
                    if frame is None:
                        self._send_json(
                            503,
                            {
                                "ok": False,
                                "error": (
                                    "Seitenkamera liefert noch kein Bild."
                                    if camera_view == "side"
                                    else "Kamera liefert noch kein Bild."
                                ),
                            },
                        )
                        return

                    forced_cls = req.get("forced_class_id", None)
                    scene_id = datetime.now().strftime("s%Y%m%d_%H%M%S_%f")[:-3]

                    with parent.lock:
                        if len(parent.snapped_frames) >= 10:
                            oldest = next(iter(parent.snapped_frames))
                            parent.snapped_frames.pop(oldest, None)
                            parent.snapped_camera_views.pop(oldest, None)
                        parent.snapped_frames[scene_id] = frame
                        parent.snapped_camera_views[scene_id] = camera_view

                    if forced_cls == -1:
                        cands: List[BrickCandidate] = []
                    else:
                        cands = detect_and_prelabel_bricks(
                            frame,
                            forced_class_id=forced_cls,
                            min_area_px=500,
                            color_diff_threshold=24.0,
                        )

                    ret, jpg_buf = cv2.imencode(
                        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                    )
                    b64_img = (
                        base64.b64encode(jpg_buf.tobytes()).decode("ascii")
                        if ret
                        else ""
                    )

                    bricks_out = []
                    for idx, c in enumerate(cands, start=1):
                        x1, y1, x2, y2 = c.bbox_xyxy
                        bricks_out.append(
                            {
                                "id": idx,
                                "class_id": int(c.class_id),
                                "color_name": str(c.color_name),
                                "x1": int(x1),
                                "y1": int(y1),
                                "x2": int(x2),
                                "y2": int(y2),
                                "confidence": float(c.confidence),
                            }
                        )

                    h, w = frame.shape[:2]
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "scene_id": scene_id,
                            "camera_view": camera_view,
                            "width": int(w),
                            "height": int(h),
                            "image_b64": b64_img,
                            "bricks": bricks_out,
                        },
                    )
                    return

                if self.path == "/studio/save_pair":
                    pair_id = str(req.get("scene_id", ""))
                    mode_prefix = str(req.get("mode_prefix", "single_pair"))
                    target_folder = str(req.get("target_folder_type", "raw"))
                    views_in = req.get("views")
                    if target_folder not in ("raw", "drift"):
                        self._send_json(
                            400,
                            {"ok": False, "error": "Unbekannter Zielordner."},
                        )
                        return
                    if not pair_id or not isinstance(views_in, dict):
                        self._send_json(
                            400, {"ok": False, "error": "Ungültige Paaraufnahme."}
                        )
                        return
                    if any(
                        not isinstance(views_in.get(view), list)
                        for view in ("top_down", "side")
                    ):
                        self._send_json(
                            400,
                            {
                                "ok": False,
                                "error": "Labels für Drauf- und Seitenansicht werden benötigt.",
                            },
                        )
                        return
                    with parent.lock:
                        pair_frames = parent.snapped_pairs.get(pair_id)
                    if pair_frames is None:
                        self._send_json(
                            400,
                            {
                                "ok": False,
                                "error": "Paaraufnahme nicht mehr im Speicher. Bitte neu aufnehmen.",
                            },
                        )
                        return

                    lighting_condition = (
                        "standard_ringlight"
                        if target_folder == "raw"
                        else "drift_condition"
                    )
                    saved_files: List[str] = []
                    saved_bricks = 0
                    for view in ("top_down", "side"):
                        frame = pair_frames[view]
                        candidates = _build_candidates_from_editor(
                            frame, views_in[view]
                        )
                        if view == "side":
                            output_dir = (
                                parent.side_raw_dir
                                if target_folder == "raw"
                                else parent.side_drift_dir
                            )
                            saved_mode_prefix = f"side_{mode_prefix}"
                        else:
                            output_dir = (
                                parent.raw_dir
                                if target_folder == "raw"
                                else parent.drift_dir
                            )
                            saved_mode_prefix = mode_prefix

                        image_path, _, _ = save_labeled_sample(
                            bgr_image=frame,
                            candidates=candidates,
                            output_dir=output_dir,
                            scene_id=pair_id,
                            capture_mode=saved_mode_prefix,
                            lighting_condition=lighting_condition,
                            image_stats=LogitechC920Camera.compute_image_stats(
                                frame
                            ),
                            camera_view=view,
                        )
                        saved_files.append(image_path.name)
                        saved_bricks += len(candidates)

                    counts = _compute_dataset_counts(
                        parent.raw_dir,
                        parent.drift_dir,
                        parent.side_raw_dir,
                        parent.side_drift_dir,
                    )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "pair_id": pair_id,
                            "saved_files": saved_files,
                            "saved_bricks": saved_bricks,
                            **counts,
                        },
                    )
                    return

                if self.path == "/studio/save_assembly_pair":
                    scene_id = str(req.get("scene_id", ""))
                    with parent.lock:
                        pair_frames = parent.snapped_pairs.get(scene_id)
                    if pair_frames is None:
                        self._send_json(
                            400,
                            {
                                "ok": False,
                                "error": "Paaraufnahme nicht mehr im Speicher. Bitte neu aufnehmen.",
                            },
                        )
                        return
                    try:
                        saved = save_assembly_pair(
                            dataset_dir=parent.assembly_raw_dir,
                            scene_id=scene_id,
                            frames=pair_frames,
                            inventory=req.get("inventory"),
                            views=req.get("views"),
                        )
                    except FileExistsError as exc:
                        self._send_json(409, {"ok": False, "error": str(exc)})
                        return
                    except ValueError as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                        return
                    except OSError as exc:
                        self._send_json(
                            500,
                            {
                                "ok": False,
                                "error": f"Baugruppen-Aufnahme konnte nicht gespeichert werden: {exc}",
                            },
                        )
                        return

                    with parent.lock:
                        parent.snapped_pairs.pop(scene_id, None)
                    self._send_json(200, {"ok": True, **saved})
                    return

                if self.path.startswith("/studio/save"):
                    scene_id = str(req.get("scene_id", ""))
                    mode_prefix = str(req.get("mode_prefix", "assembly_scene"))
                    target_folder = str(req.get("target_folder_type", "raw"))
                    bricks_in = req.get("bricks", [])
                    if target_folder not in ("raw", "drift"):
                        self._send_json(
                            400,
                            {"ok": False, "error": "Unbekannter Zielordner."},
                        )
                        return

                    with parent.lock:
                        frame = parent.snapped_frames.get(scene_id)
                        camera_view = parent.snapped_camera_views.get(
                            scene_id, "top_down"
                        )
                    if frame is None:
                        self._send_json(
                            400,
                            {
                                "ok": False,
                                "error": "Kein aufgenommenes Foto zu dieser Szene im Speicher. Bitte neu aufnehmen.",
                            },
                        )
                        return

                    final_candidates = _build_candidates_from_editor(
                        frame, bricks_in
                    )

                    if camera_view == "side":
                        out_dir = (
                            parent.side_raw_dir
                            if target_folder == "raw"
                            else parent.side_drift_dir
                        )
                        saved_mode_prefix = f"side_{mode_prefix}"
                    else:
                        out_dir = (
                            parent.raw_dir
                            if target_folder == "raw"
                            else parent.drift_dir
                        )
                        saved_mode_prefix = mode_prefix
                    lighting_cond = (
                        "standard_ringlight"
                        if target_folder == "raw"
                        else "drift_condition"
                    )
                    img_stats = LogitechC920Camera.compute_image_stats(frame)
                    img_p, _, _ = save_labeled_sample(
                        bgr_image=frame,
                        candidates=final_candidates,
                        output_dir=out_dir,
                        scene_id=scene_id,
                        capture_mode=saved_mode_prefix,
                        lighting_condition=lighting_cond,
                        image_stats=img_stats,
                        camera_view=camera_view,
                    )

                    counts = _compute_dataset_counts(
                        parent.raw_dir,
                        parent.drift_dir,
                        parent.side_raw_dir,
                        parent.side_drift_dir,
                    )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "saved_file": img_p.name,
                            "saved_bricks": len(final_candidates),
                            **counts,
                        },
                    )
                    return

                if self.path.startswith("/studio/split"):
                    manifest = split_dataset_leakage_free(raw_dir=parent.raw_dir)
                    counts = _compute_dataset_counts(
                        parent.raw_dir,
                        parent.drift_dir,
                        parent.side_raw_dir,
                        parent.side_drift_dir,
                    )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "total_scenes": manifest.get("total_scenes", 0),
                            **counts,
                        },
                    )
                    return

                self._send_json(404, {"ok": False, "error": "Unknown endpoint"})

            def log_message(self, format: str, *args: Any) -> None:
                return

        try:
            self.server = ThreadingHTTPServer(("0.0.0.0", self.port), HubHandler)
            self.is_master = True
            self.cam = LogitechC920Camera(self.cam_cfg)
            self.capture_thread = threading.Thread(
                target=self._capture_loop, daemon=True
            )
            self.capture_thread.start()
            self.capture_thread2 = threading.Thread(
                target=self._capture_loop_cam2, daemon=True
            )
            self.capture_thread2.start()
            self.http_thread = threading.Thread(
                target=self.server.serve_forever, daemon=True
            )
            self.http_thread.start()
        except OSError:
            self.is_master = False

    def _capture_loop(self) -> None:
        assert self.cam is not None
        self.cam.open()
        while self.running:
            if self.cam.cap is None or not self.cam.cap.isOpened():
                self.cam.open()
                time.sleep(0.2)
                continue
            ok, frame = self.cam.cap.read()
            if ok and frame is not None and frame.size > 0:
                frame = self._apply_digital_zoom(frame, self.cam1_zoom_percent)
                frame = self._apply_brightness(frame, self.cam1_brightness_percent)
                preview = cv2.resize(
                    frame, (960, 540), interpolation=cv2.INTER_LINEAR
                )
                ret_p, buf_p = cv2.imencode(
                    ".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )
                ret_f, buf_f = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 96]
                )
                with self.lock:
                    self.latest_frame = frame
                    if ret_p:
                        self.latest_preview_jpeg = buf_p.tobytes()
                    if ret_f:
                        self.latest_full_jpeg = buf_f.tobytes()
            else:
                if self.cam.cap is not None:
                    self.cam.cap.release()
                    self.cam.cap = None
                time.sleep(0.2)

    def _capture_loop_cam2(self) -> None:
        """Liest Kamera 2 (Logitech C930e Seitenansicht) kontinuierlich in einem zweiten Thread aus."""
        while self.running:
            primary_src = self.cam.active_source if self.cam is not None else None
            if self.cap2 is None or not self.cap2.isOpened():
                dev2 = _resolve_second_camera_device(primary_src)
                if dev2 is None:
                    time.sleep(1.0)
                    continue
                self.cam2_dev = dev2
                idx2 = int(dev2.replace("/dev/video", "")) if dev2.startswith("/dev/video") else dev2
                cap = cv2.VideoCapture(idx2, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(dev2)
                if not cap.isOpened():
                    time.sleep(1.0)
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                cap.set(cv2.CAP_PROP_FPS, 30)
                calibrate_camera_focus(
                    cap,
                    str(dev2),
                    min_focus=0,
                    max_focus=255,
                    step=15,
                )
                self.cap2 = cap

            ok, frame2 = self.cap2.read()
            if ok and frame2 is not None and frame2.size > 0:
                # Kamera 2 (Seitenansicht) ist kopfüber montiert -> um 180° drehen
                frame2 = cv2.rotate(frame2, cv2.ROTATE_180)
                frame2 = self._apply_digital_zoom(frame2, self.cam2_zoom_percent)
                frame2 = self._apply_brightness(frame2, self.cam2_brightness_percent)
                preview2 = cv2.resize(
                    frame2, (960, 540), interpolation=cv2.INTER_LINEAR
                )
                ret_p2, buf_p2 = cv2.imencode(
                    ".jpg", preview2, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )
                ret_f2, buf_f2 = cv2.imencode(
                    ".jpg", frame2, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                )
                with self.lock2:
                    self.latest_frame2 = frame2
                    if ret_p2:
                        self.latest_preview_jpeg2 = buf_p2.tobytes()
                    if ret_f2:
                        self.latest_full_jpeg2 = buf_f2.tobytes()
            else:
                if self.cap2 is not None:
                    self.cap2.release()
                    self.cap2 = None
                time.sleep(0.3)

    def get_frame(self) -> Optional[np.ndarray]:
        """Liefert das aktuelle 1080p-Kamerabild von Kamera 1 (Top-Down)."""
        if self.is_master:
            with self.lock:
                if self.latest_frame is not None:
                    return self.latest_frame.copy()

        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/frame.jpg", timeout=1.0
            ) as resp:
                data = resp.read()
            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None and frame.size > 0:
                return frame
        except Exception:
            if not self.is_master and not _is_port_in_use(self.port):
                self._try_become_master()
        return None

    def get_frame2(self) -> Optional[np.ndarray]:
        """Liefert das aktuelle 1080p-Kamerabild von Kamera 2 (Seitenansicht C930e)."""
        if self.is_master:
            with self.lock2:
                if self.latest_frame2 is not None:
                    return self.latest_frame2.copy()

        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/frame2.jpg", timeout=1.0
            ) as resp:
                data = resp.read()
            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None and frame.size > 0:
                return frame
        except Exception:
            pass
        return None
