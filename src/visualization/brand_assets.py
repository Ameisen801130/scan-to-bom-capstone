"""Zentrale Verwaltung des einzigen Marken-Logos (UI + PDF-Stückliste).

Es wird ausschließlich die vom Team vorgegebene Logo-Vorlage verwendet
(Original: `ChatGPT-Bild 19. Okt. 2026, 18_49_06.png`). Sie muss einmalig als
`assets/brand_logo.png` im Projekt abgelegt werden. Ist die Datei nicht
vorhanden, zeigen UI und PDF bewusst KEIN Ersatz-Logo an, sondern nur Text.
"""

from pathlib import Path
from typing import Optional, Tuple

import cv2

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
BRAND_LOGO_PATH = ASSETS_DIR / "brand_logo.png"


def get_brand_logo_path() -> Optional[Path]:
    """Liefert den Pfad zur Logo-Vorlage oder `None`, falls sie (noch) fehlt."""
    if BRAND_LOGO_PATH.exists() and BRAND_LOGO_PATH.stat().st_size > 0:
        return BRAND_LOGO_PATH
    return None


def get_brand_logo_size_px() -> Optional[Tuple[int, int]]:
    """Liefert (Breite, Höhe) der Logo-Vorlage in Pixeln für seitenverhältnistreues Layout."""
    path = get_brand_logo_path()
    if path is None:
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    h, w = img.shape[:2]
    return int(w), int(h)
