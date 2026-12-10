"""Technische Schwarz-Weiß Explosionsdarstellung (Isometrische CAD-Ansicht) für Scan-to-BOM.

Erzeugt aus der generierten Stückliste (`bom_data`) eine gestochen scharfe,
monochrome (Schwarz/Weiß) isometrische 3D-Explosionszeichnung der erkannten
LEGO-Baugruppe im Stil einer technischen CAD-/Montageanleitung:
- Exakte Noppengeometrie je Bauteilklasse (`2x2`, `4x2`, `6x1`) in isometrischer 30°-Projektion
- Gestrichelte Explosions-/Montageachsen zwischen den Ebenen
- DIN-Positionsnummern-Ballons (`01`, `02`, ...) mit Führungslinien passend zur Stückliste
"""

import math
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

# Noppen-Raster (nx, ny) je Bauteilklasse
BRICK_GRID: Dict[int, Tuple[int, int]] = {
    0: (2, 2),  # LEGO 2x2
    1: (4, 2),  # LEGO 4x2
    2: (6, 1),  # LEGO 6x1
}


def _infer_brick_grid(row: Dict[str, Any]) -> Tuple[int, int]:
    """Ermittelt das Noppen-Raster (nx, ny) zuverlässig aus class_name oder class_id."""
    cname = str(row.get("class_name", "")).lower()
    if "6x1" in cname or "1x6" in cname:
        return (6, 1)
    if "4x2" in cname or "2x4" in cname:
        return (4, 2)
    if "2x2" in cname:
        return (2, 2)
    if "class_id" in row and row["class_id"] is not None:
        return BRICK_GRID.get(int(row["class_id"]), (4, 2))
    return (4, 2)


def _iso_project(
    x: float,
    y: float,
    z: float,
    origin: Tuple[float, float],
    scale: float,
) -> Tuple[int, int]:
    """Standard 30°-Isometrie-Projektion (x = rechts-unten, y = links-unten, z = hoch)."""
    cos30 = 0.8660254
    sin30 = 0.5
    sx = origin[0] + (x - y) * cos30 * scale
    sy = origin[1] + (x + y) * sin30 * scale - z * scale
    return int(round(sx)), int(round(sy))


def _draw_dashed_line(
    img: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    color: Tuple[int, int, int] = (110, 110, 118),
    thickness: int = 2,
    dash_len: int = 14,
    gap_len: int = 10,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    cur = 0.0
    while cur < dist:
        end = min(dist, cur + dash_len)
        a = (int(round(x1 + dx * cur)), int(round(y1 + dy * cur)))
        b = (int(round(x1 + dx * end)), int(round(y1 + dy * end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        cur += dash_len + gap_len


def _draw_iso_stud(
    img: np.ndarray,
    cx: float,
    cy: float,
    z_base: float,
    origin: Tuple[float, float],
    scale: float,
    ink: Tuple[int, int, int] = (20, 20, 24),
) -> None:
    """Zeichnet eine einzelne zylindrische LEGO-Noppe in Schwarz-Weiß-Isometrie."""
    r = 0.285
    h_stud = 0.22
    rx = max(3, int(round(r * scale * 1.02)))
    ry = max(2, int(round(r * scale * 0.58)))

    bot_c = _iso_project(cx, cy, z_base, origin, scale)
    top_c = _iso_project(cx, cy, z_base + h_stud, origin, scale)

    # Zylinder-Mantelfläche (hellgrau schattiert)
    body_poly = np.array(
        [
            [top_c[0] - rx, top_c[1]],
            [bot_c[0] - rx, bot_c[1]],
            [bot_c[0] + rx, bot_c[1]],
            [top_c[0] + rx, top_c[1]],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [body_poly], (232, 232, 236), cv2.LINE_AA)
    cv2.ellipse(img, bot_c, (rx, ry), 0, 0, 180, (232, 232, 236), -1, cv2.LINE_AA)
    cv2.ellipse(img, bot_c, (rx, ry), 0, 0, 180, ink, 2, cv2.LINE_AA)
    cv2.line(img, (top_c[0] - rx, top_c[1]), (bot_c[0] - rx, bot_c[1]), ink, 2, cv2.LINE_AA)
    cv2.line(img, (top_c[0] + rx, top_c[1]), (bot_c[0] + rx, bot_c[1]), ink, 2, cv2.LINE_AA)

    # Oberseite der Noppe (weiß mit schwarzer Kontur)
    cv2.ellipse(img, top_c, (rx, ry), 0, 0, 360, (252, 252, 254), -1, cv2.LINE_AA)
    cv2.ellipse(img, top_c, (rx, ry), 0, 0, 360, ink, 2, cv2.LINE_AA)


def _draw_iso_brick(
    img: np.ndarray,
    nx: int,
    ny: int,
    z_bottom: float,
    origin: Tuple[float, float],
    scale: float,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Zeichnet einen isometrischen LEGO-Stein in Schwarz/Weiß und liefert linken & rechten Ankerpunkt."""
    ink = (18, 18, 22)
    h_brick = 1.15

    x0 = x_offset - nx / 2.0
    x1 = x_offset + nx / 2.0
    y0 = y_offset - ny / 2.0
    y1 = y_offset + ny / 2.0
    z0 = z_bottom
    z1 = z_bottom + h_brick

    # 8 Eckpunkte des Quaders
    p_000 = _iso_project(x0, y0, z0, origin, scale)
    p_100 = _iso_project(x1, y0, z0, origin, scale)
    p_110 = _iso_project(x1, y1, z0, origin, scale)
    p_010 = _iso_project(x0, y1, z0, origin, scale)

    p_001 = _iso_project(x0, y0, z1, origin, scale)
    p_101 = _iso_project(x1, y0, z1, origin, scale)
    p_111 = _iso_project(x1, y1, z1, origin, scale)
    p_011 = _iso_project(x0, y1, z1, origin, scale)

    # Sichtbare Seitenflächen in feinen technischen Graustufen (100% Schwarz/Weiß)
    # 1. Linke Vorderseite (y = y1): mittelhelles Grau
    left_face = np.array([p_010, p_110, p_111, p_011], dtype=np.int32)
    cv2.fillPoly(img, [left_face], (222, 222, 228), cv2.LINE_AA)

    # 2. Rechte Vorderseite (x = x1): etwas dunkleres Grau für 3D-Tiefe
    right_face = np.array([p_100, p_110, p_111, p_101], dtype=np.int32)
    cv2.fillPoly(img, [right_face], (200, 200, 208), cv2.LINE_AA)

    # 3. Oberseite (z = z1): fast reines Weiß
    top_face = np.array([p_001, p_101, p_111, p_011], dtype=np.int32)
    cv2.fillPoly(img, [top_face], (250, 250, 252), cv2.LINE_AA)

    # Präzise schwarze CAD-Kanten
    for poly in (left_face, right_face, top_face):
        cv2.polylines(img, [poly], isClosed=True, color=ink, thickness=3, lineType=cv2.LINE_AA)

    # Noppen von hinten nach vorne (Painter's Algorithm) zeichnen
    for ix in range(nx):
        for iy in range(ny):
            sx = x0 + ix + 0.5
            sy = y0 + iy + 0.5
            _draw_iso_stud(img, sx, sy, z1, origin, scale, ink=ink)

    left_anchor = (
        int((p_010[0] + p_011[0]) / 2),
        int((p_010[1] + p_011[1]) / 2),
    )
    right_anchor = (
        int((p_100[0] + p_101[0]) / 2),
        int((p_100[1] + p_101[1]) / 2),
    )
    return left_anchor, right_anchor


def _draw_callout_balloon(
    img: np.ndarray,
    anchor: Tuple[int, int],
    balloon_center: Tuple[int, int],
    pos_text: str,
    subtitle: str,
    side: str,
) -> None:
    """Zeichnet eine DIN-Positionsnummer (Kreis + Führungslinie + Bauteiltext)."""
    ink = (18, 18, 22)
    sub_col = (42, 42, 48)
    r = 32

    # Knickpunkt für elegante horizontale Führungslinie
    elbow_x = balloon_center[0] + (64 if side == "left" else -64)
    elbow = (elbow_x, balloon_center[1])

    cv2.circle(img, anchor, 6, ink, -1, cv2.LINE_AA)
    cv2.line(img, anchor, elbow, ink, 2, cv2.LINE_AA)
    cv2.line(img, elbow, balloon_center, ink, 2, cv2.LINE_AA)

    # Positions-Kreis
    cv2.circle(img, balloon_center, r, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, balloon_center, r, ink, 3, cv2.LINE_AA)

    (tw, th), _ = cv2.getTextSize(pos_text, cv2.FONT_HERSHEY_SIMPLEX, 0.95, 2)
    cv2.putText(
        img,
        pos_text,
        (balloon_center[0] - tw // 2, balloon_center[1] + th // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        ink,
        2,
        cv2.LINE_AA,
    )

    # Gut lesbare Bauteil-Beschriftung neben dem Ballon
    (sw, sh), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.95, 2)
    if side == "left":
        tx = max(24, balloon_center[0] - r - 18 - sw)
    else:
        tx = min(img.shape[1] - sw - 24, balloon_center[0] + r + 18)
    cv2.putText(
        img,
        subtitle,
        (tx, balloon_center[1] + sh // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        sub_col,
        2,
        cv2.LINE_AA,
    )


def render_bw_exploded_view(
    bom_data: Dict[str, Any],
    width_px: int = 2000,
    height_px: int = 920,
) -> np.ndarray:
    """Rendert eine hochauflösende Schwarz-Weiß Explosionsdarstellung der Baugruppe."""
    canvas = np.full((height_px, width_px, 3), 255, dtype=np.uint8)
    positions = bom_data.get("positions_by_variant") or bom_data.get("positions_by_geometry", [])

    if not positions:
        msg = "Keine Bauteile im Sichtfeld erkannt"
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(
            canvas,
            msg,
            ((width_px - tw) // 2, (height_px + th) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (130, 130, 138),
            2,
            cv2.LINE_AA,
        )
        return canvas

    # Entfalte die Positionen in einzelne Bausteine (größere Steine zuerst als Basis unten!)
    bricks_to_draw: List[Dict[str, Any]] = []
    total_qty = sum(max(1, int(r.get("quantity", 1))) for r in positions)
    for row in positions:
        nx, ny = _infer_brick_grid(row)
        qty = max(1, int(row.get("quantity", 1)))
        pos_num = int(row.get("pos", 1))
        cname = str(row.get("class_name", "LEGO"))
        # Bis zu 6 Einzelsteine direkt stapeln, bei größeren Baugruppen je Position 1 Repräsentant mit "(Nx)"
        expand_count = qty if total_qty <= 6 else 1
        for k in range(expand_count):
            label_sub = (
                f"{cname} ({qty}x)" if expand_count == 1 and qty > 1 else cname
            )
            bricks_to_draw.append(
                {
                    "pos": pos_num,
                    "nx": nx,
                    "ny": ny,
                    "class_name": cname,
                    "subtitle": label_sub,
                    "first_of_pos": (k == 0),
                }
            )

    # Sortiere stabil: breite/lange Basissteine (6x1, 4x2) nach unten, kompakte (2x2) nach oben
    bricks_to_draw.sort(key=lambda b: (-(b["nx"] * b["ny"]), -max(b["nx"], b["ny"]), b["pos"]))

    n_bricks = len(bricks_to_draw)

    # Orientierungen & vertikalen Abstand je Ebene berechnen (ohne Überlappung!)
    oriented_dims: List[Tuple[int, int]] = []
    z_bottoms: List[float] = []
    cur_z = 0.0
    gap_extra = 1.35 if n_bricks <= 4 else (1.05 if n_bricks <= 6 else 0.85)
    for idx, b in enumerate(bricks_to_draw):
        nx, ny = b["nx"], b["ny"]
        if idx % 2 == 1 and nx != ny:
            nx, ny = ny, nx
        oriented_dims.append((nx, ny))
        z_bottoms.append(cur_z)
        # Vertikale Projektionshöhe des aktuellen Steins plus klarer Explosions-Abstand
        iso_footprint_h = (nx + ny) * 0.25
        cur_z += 1.15 + iso_footprint_h + gap_extra

    # Exakte vertikale Grenzen im Einheitsraum (scale=1) für perfektes Auto-Zentrieren
    min_y_unit = float("inf")
    max_y_unit = float("-inf")
    for (nx, ny), zb in zip(oriented_dims, z_bottoms):
        # Höchster Punkt (hintere obere Ecke + Noppe)
        top_y = -(nx + ny) * 0.25 - (zb + 1.40)
        # Tiefster Punkt (vordere untere Ecke)
        bot_y = +(nx + ny) * 0.25 - zb
        min_y_unit = min(min_y_unit, top_y)
        max_y_unit = max(max_y_unit, bot_y)

    span_y = max(3.5, max_y_unit - min_y_unit)
    usable_h = height_px - 140.0
    max_x_unit = max((nx + ny) * 0.433 for nx, ny in oriented_dims)
    usable_half_w = width_px * 0.22
    scale_h = usable_h / span_y
    scale_w = usable_half_w / max(1.5, max_x_unit)
    scale = max(32.0, min(84.0, scale_h, scale_w))

    # Basis-Ursprung exakt vertikal zentriert
    mid_y_unit = (min_y_unit + max_y_unit) / 2.0
    origin_x = width_px / 2.0
    origin_y = (height_px / 2.0) - mid_y_unit * scale
    origin = (origin_x, origin_y)

    # 1. Dezente isometrische Grundplatte / Montage-Fadenkreuz unter dem Basisstein
    p_ax1 = _iso_project(-3.6, 0.0, -0.35, origin, scale)
    p_ax2 = _iso_project(3.6, 0.0, -0.35, origin, scale)
    p_ay1 = _iso_project(0.0, -2.6, -0.35, origin, scale)
    p_ay2 = _iso_project(0.0, 2.6, -0.35, origin, scale)
    _draw_dashed_line(canvas, p_ax1, p_ax2, color=(190, 190, 196), thickness=2, dash_len=12, gap_len=10)
    _draw_dashed_line(canvas, p_ay1, p_ay2, color=(190, 190, 196), thickness=2, dash_len=12, gap_len=10)

    # 2. Gestrichelte vertikale Explosions-Mittelachse durch alle Ebenen
    if n_bricks >= 2:
        axis_bot = _iso_project(0.0, 0.0, -0.35, origin, scale)
        axis_top = _iso_project(0.0, 0.0, z_bottoms[-1] + 1.7, origin, scale)
        _draw_dashed_line(canvas, axis_bot, axis_top, color=(135, 135, 145), thickness=2, dash_len=14, gap_len=10)

    # 3. Zeichne alle Steine von unten nach oben (korrekte Tiefenreihenfolge)
    anchors_for_callouts: List[Tuple[Dict[str, Any], Tuple[int, int], Tuple[int, int]]] = []
    for idx, b in enumerate(bricks_to_draw):
        nx, ny = oriented_dims[idx]
        z_bot = z_bottoms[idx]
        # Verbindende Eck-Explosionslinien zur vorherigen Ebene
        if idx > 0:
            prev_z_top = z_bottoms[idx - 1] + 1.15
            for ox, oy in ((-0.5, -0.5), (0.5, 0.5)):
                p_low = _iso_project(ox, oy, prev_z_top + 0.25, origin, scale)
                p_high = _iso_project(ox, oy, z_bot - 0.15, origin, scale)
                _draw_dashed_line(canvas, p_low, p_high, color=(145, 145, 155), thickness=2, dash_len=10, gap_len=8)

        l_anc, r_anc = _draw_iso_brick(
            canvas,
            nx=nx,
            ny=ny,
            z_bottom=z_bot,
            origin=origin,
            scale=scale,
        )
        anchors_for_callouts.append((b, l_anc, r_anc))

    # 4. Zeichne DIN-Positions-Ballons alternierend links und rechts
    left_y_used: List[int] = []
    right_y_used: List[int] = []

    for idx, (b, l_anc, r_anc) in enumerate(anchors_for_callouts):
        side = "left" if idx % 2 == 0 else "right"
        anchor = l_anc if side == "left" else r_anc
        bx = int(width_px * 0.24) if side == "left" else int(width_px * 0.76)
        by = anchor[1]

        used_list = left_y_used if side == "left" else right_y_used
        # Verhindere Überlappung benachbarter Ballons
        for prev_y in used_list:
            if abs(by - prev_y) < 86:
                by = prev_y - 88 if by <= prev_y else prev_y + 88
        by = max(75, min(height_px - 75, by))
        used_list.append(by)

        _draw_callout_balloon(
            canvas,
            anchor=anchor,
            balloon_center=(bx, by),
            pos_text=f"{b['pos']:02d}",
            subtitle=b["subtitle"],
            side=side,
        )

    return canvas
