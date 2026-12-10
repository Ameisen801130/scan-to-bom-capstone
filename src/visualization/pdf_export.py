"""PDF-Stücklisten-Export im minimalistischen Apple-Monochrom-Design (DIN-A4).

Layout:
- Kopfzeile wie in der UI: Links Deefholt Future Robotics, Mitte groß Scan-to-BOM,
  Rechts PHWT.
- Unter der Kopfzeile: Titel "Prüf- und Stücklistenbericht" und die BOM-ID.
- Eine klare Stückliste mit den Spalten:
  Pos-Nr., Bauteil, Nennmaß, Farbe, Menge, Konfidenz.
- Feste Fußzeile ganz unten auf der DIN-A4-Seite.
"""

from datetime import datetime
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional

import cv2
from fpdf import FPDF
import numpy as np

from src.visualization.brand_assets import ASSETS_DIR, get_brand_logo_path
from src.visualization.exploded_view import render_bw_exploded_view


def _latin1_safe(text: str) -> str:
    """Behält deutsche Umlaute (ä, ö, ü, ß) bei und ersetzt nur Nicht-Latin-1-Zeichen."""
    replacements = {
        "–": "-",
        "—": "-",
        "·": "|",
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def _fit_image_size_mm(img_path: Path, max_w: float, max_h: float) -> tuple:
    """Berechnet (w_mm, h_mm) seitenverhältnistreu für eine Zielbox."""
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return max_w, max_h
    px_h, px_w = img.shape[:2]
    scale = min(max_w / float(px_w), max_h / float(px_h))
    return px_w * scale, px_h * scale


class _AppleBomPDF(FPDF):
    """DIN-A4 PDF mit fixierter Marken-Fußzeile ganz unten."""

    def footer(self) -> None:
        self.set_y(-16)
        self.set_draw_color(200, 200, 205)
        self.set_line_width(0.25)
        self.line(14, self.get_y(), 196, self.get_y())
        self.ln(2.0)
        self.set_font("Helvetica", "", 7.2)
        self.set_text_color(120, 120, 125)
        self.cell(
            0,
            4,
            _latin1_safe(
                "DEEFHOLFT FUTURE ROBOTICS  |  SCAN TO BOM AUTONOMOUS VISION SYSTEM  |  EDGE AI VERIFIED"
            ),
            align="C",
            new_x="LMARGIN",
            new_y="NEXT",
        )


def export_bom_to_pdf(
    bom_data: Dict[str, Any],
    output_pdf_path: Path,
    annotated_bgr_image: Optional[np.ndarray] = None,
) -> Path:
    """Generiert den minimalistischen DIN-A4 PDF-Stücklistenbericht."""
    _ = annotated_bgr_image  # Bewusst nicht im PDF eingebettet (Signatur bleibt kompatibel)
    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    deef_logo = ASSETS_DIR / "logo_deefholt.png"
    stb_logo = ASSETS_DIR / "logo_scan_to_bom.png"
    phwt_logo = ASSETS_DIR / "logo_phwt.png"

    pdf = _AppleBomPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=22)
    pdf.add_page()

    # 1. Dreigeteilte Kopfzeile wie in der UI in einem Kasten mit abgerundeten Ecken:
    #    Links Deefholt, Mitte groß Scan-to-BOM, Rechts PHWT
    box_x = 14.0
    box_y = 10.0
    box_w = 182.0
    box_h = 24.0
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(195, 195, 204)
    pdf.set_line_width(0.35)
    pdf.rect(
        box_x,
        box_y,
        box_w,
        box_h,
        style="DF",
        round_corners=True,
        corner_radius=3.5,
    )

    if deef_logo.exists() and stb_logo.exists() and phwt_logo.exists():
        dw, dh = _fit_image_size_mm(deef_logo, max_w=36.0, max_h=16.0)
        sw, sh = _fit_image_size_mm(stb_logo, max_w=84.0, max_h=18.5)
        pw, ph = _fit_image_size_mm(phwt_logo, max_w=36.0, max_h=15.0)

        # Vertikal mittig im abgerundeten Kasten ausrichten
        mid_y = box_y + box_h / 2.0
        pdf.image(str(deef_logo), x=box_x + 5.0, y=mid_y - dh / 2.0, w=dw, h=dh)
        pdf.image(str(stb_logo), x=105.0 - sw / 2.0, y=mid_y - sh / 2.0, w=sw, h=sh)
        pdf.image(str(phwt_logo), x=(box_x + box_w) - 5.0 - pw, y=mid_y - ph / 2.0, w=pw, h=ph)
    else:
        fallback = get_brand_logo_path()
        if fallback is not None:
            fw, fh = _fit_image_size_mm(fallback, max_w=160.0, max_h=18.0)
            pdf.image(str(fallback), x=105.0 - fw / 2.0, y=box_y + (box_h - fh) / 2.0, w=fw, h=fh)

    line_y = box_y + box_h + 4.0
    pdf.set_draw_color(15, 15, 15)
    pdf.set_line_width(0.45)
    pdf.line(14, line_y, 196, line_y)
    pdf.set_y(line_y + 5.0)

    # 2. Titel unter der Kopfzeile: Prüf- und Stücklistenbericht + BOM-ID
    pdf.set_x(14)
    pdf.set_text_color(15, 15, 18)
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(
        0,
        7.5,
        _latin1_safe("Prüf- und Stücklistenbericht"),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(100, 100, 108)
    today_str = datetime.now().strftime("%d.%m.%Y")
    pdf.cell(
        0,
        5.5,
        _latin1_safe(f"BOM-ID: {bom_data.get('bom_id', '-')}   |   Datum: {today_str}"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(5.0)

    # 3. Explosionsdarstellung der Baugruppe in Schwarz-Weiß
    pdf.set_x(14)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 15, 18)
    pdf.cell(0, 6.5, _latin1_safe("Explosionsdarstellung"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.0)

    exploded_img = render_bw_exploded_view(bom_data, width_px=2000, height_px=920)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_exp:
        exp_path = Path(tmp_exp.name)
    try:
        cv2.imwrite(str(exp_path), exploded_img)
        exp_y = pdf.get_y()
        exp_w = 182.0
        exp_h = exp_w * (920.0 / 2000.0)  # 83.72 mm
        pdf.image(str(exp_path), x=14.0, y=exp_y, w=exp_w, h=exp_h)
        pdf.set_draw_color(210, 210, 216)
        pdf.set_line_width(0.25)
        pdf.rect(14.0, exp_y, exp_w, exp_h)
        pdf.set_y(exp_y + exp_h + 6.0)
    finally:
        if exp_path.exists():
            exp_path.unlink()

    # 4. Stückliste (Pos-Nr., Bauteil, Nennmaß, Farbe, Menge, Konfidenz)
    pdf.set_x(14)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 15, 18)
    pdf.cell(0, 7.0, _latin1_safe("Stückliste"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.0)

    headers = ["Pos-Nr.", "Bauteil", "Nennmaß", "Farbe", "Menge", "Konfidenz"]
    widths = [18, 30, 44, 30, 28, 32]  # Summe = 182 mm (x=14..196)

    pdf.set_fill_color(18, 18, 20)
    pdf.set_text_color(255, 255, 255)
    pdf.set_draw_color(18, 18, 20)
    pdf.set_line_width(0.2)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_x(14)
    for h_text, w in zip(headers, widths):
        pdf.cell(w, 7.5, _latin1_safe(h_text), border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.8)
    pdf.set_text_color(20, 20, 24)
    pdf.set_draw_color(220, 220, 226)
    positions = bom_data.get("positions_by_variant") or bom_data.get("positions_by_geometry", [])
    if not positions:
        pdf.set_x(14)
        pdf.cell(
            sum(widths),
            8.0,
            _latin1_safe("Keine Bauteile im Sichtfeld erkannt."),
            border=1,
            align="C",
            new_x="LMARGIN",
            new_y="NEXT",
        )
    else:
        for r_idx, row in enumerate(positions):
            if r_idx % 2 == 1:
                pdf.set_fill_color(246, 246, 249)
            else:
                pdf.set_fill_color(255, 255, 255)
            color_val = str(row.get("color") or row.get("color_summary") or "-").upper()
            vals = [
                f"{int(row['pos']):02d}",
                str(row["class_name"]),
                str(row.get("dimensions_mm", "-")),
                color_val,
                f"{row['quantity']} {row.get('unit', 'Stk.')}",
                f"{row.get('mean_confidence', 0.0) * 100:.1f}%",
            ]
            pdf.set_x(14)
            for val, w in zip(vals, widths):
                pdf.cell(w, 7.2, _latin1_safe(val), border=1, align="C", fill=True)
            pdf.ln()

    pdf.output(str(output_pdf_path))
    return output_pdf_path
