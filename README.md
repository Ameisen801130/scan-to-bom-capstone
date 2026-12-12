# Scan-to-BOM (STB) – KI-gestützte Bauteil-Erkennung & Automatische Stücklistenerstellung

**KI-Engineering Capstone-Projekt (100-Punkte-Prüfungsarchitektur)**  
**Zielplattform:** NVIDIA Jetson Orin NX 8GB (`JetPack 5.1.3 / L4T R35.5.0`, `CUDA 11.4`)  
**Optischer Sensor:** Logitech HD Pro Webcam C920 (`1920x1080`, V4L2 MJPG, manueller Nahfokus `focus_absolute=35` für 25 cm Arbeitsabstand)  

---

## 1. Projektüberblick & Phasenkonzept

`Scan-to-BOM (STB)` automatisiert die optische Erfassung loser Bauteile auf einer Arbeitsfläche und überführt die erkannten Objekte in Echtzeit (**47,8 ms Inferenzzeit** auf der Orin-GPU) in eine normgerechte **Baukasten-Stückliste (Bill of Materials / BOM)** inklusive druckfertigem **DIN-A4 PDF-Export**.

### Phase 1 (Aktiver Produktiv-Umfang): Einzelsteinerkennung nach Geometrie
- Lokalisierung, Klassifikation und Zählung von **drei räumlich getrennten LEGO-Bausteintypen** rein anhand ihrer **Bauteilgeometrie** (100 % farbinvariant):
  - `0`: **`LEGO 2x2`** (4 Noppen, $16{,}0 \times 16{,}0\text{ mm}$, Seitenverhältnis $1:1$)
  - `1`: **`LEGO 4x2`** (8 Noppen, $32{,}0 \times 16{,}0\text{ mm}$, Seitenverhältnis $2:1$)
  - `2`: **`LEGO 6x1`** (6 Noppen, $48{,}0 \times 8{,}0\text{ mm}$, Seitenverhältnis $6:1$)
- **Farbe als dokumentiertes Zusatzattribut:** Unabhängig von der Geometrie-Klasse bestimmt `src/data/color_extractor.py` im HSV/CIELAB-Farbraum die Oberflächenfarbe (`rot`, `gelb`, `blau`, `gruen`, `orange`, `grau`, `schwarz`, `weiss`) für die Varianten-Stückliste.

### Phase 2 (Geplante Ausbaustufe): Gebaute Baugruppen
- Durch die strikte Trennung von Detektor (`src/models/detector.py`), Farbanalyse (`src/data/color_extractor.py`) und Stücklisten-Aggregator (`src/bom/generator.py`) ist die Architektur bereits für die Erkennung zusammengesteckter Baugruppen in Phase 2 vorbereitet.

---

## 2. Abdeckung der 6 Prüfungs-Bausteine (100 Punkte)

| Baustein | Gewicht | Implementierte Module & Artefakte | Zentrale Ergebnisse |
| :--- | :---: | :--- | :--- |
| **1. Data Engineering & DVC** | 20 Pkt. | `src/data/camera.py`, `src/data/auto_labeler.py`, `src/data/validate.py`, `src/data/split.py`, `dvc.yaml`, `dvc.lock` | **85 Full-HD-Szenen** (**370 Steine**, `0` Fehler, Imbalance-Ratio `1,728`), leakage-freier Split nach `scene_id` (`59 train` / `13 val` / `13 test`) + `10` Drift-Szenen |
| **2. ML / DL & MLflow** | 20 Pkt. | `src/models/baseline.py`, `src/models/crop_cnn.py`, `src/models/detector.py`, `src/training/train.py`, `mlruns/` | **Baseline (OpenCV+RF):** `98,33 %` F1 (`227,1 ms`) vs. **Hauptmodell (`YOLOv8n`):** **`99,17 %` F1**, **`99,50 %` mAP@50**, **`100 %` Recall** (**`47,8 ms`**, **4,75× schneller**) |
| **3. Deployment, MLOps & Tests** | 20 Pkt. | `src/api/main.py` (`/health`, `/predict`, `/predict/pdf`), `src/bom/generator.py`, `src/visualization/pdf_export.py`, `src/ui/app.py`, `docker/Dockerfile`, `tests/` | Vollständige REST-API, interaktives Streamlit-Dashboard, DIN-A4 PDF-Generator, **20 automatisierte Pytest-Tests** |
| **4. Monitoring & Drift** | 15 Pkt. | `src/monitoring/logger.py`, `src/monitoring/drift.py`, `logs/predictions.jsonl`, `reports/drift_report.json` | KS-Test erkennt Licht-/Kontrast-Drift signifikant ($p = 0{,}0 < 0{,}05$); Baseline fällt unter Drift um **-19,38 %-Punkte F1**, `YOLOv8n` hält **98,67 % F1** (-0,50 %-Punkte) |
| **5. Trustworthy AI** | 15 Pkt. | `src/explainability/gradcam.py`, `src/explainability/shap_analysis.py`, `src/explainability/fairness_eval.py`, `reports/model_card.md` | Grad-CAM Heatmaps auf `LegoGeometryCNN`, TreeSHAP (`aspect_ratio` wichtigstes Merkmal mit `|SHAP|=0.1628`), Farb-/Größen-Fairness, EU AI Act Analyse (Minimales Risiko) |
| **6. Business Case & Defense** | 10 Pkt. | `reports/business_case.md`, `reports/exam_qna_guide.md` | Build vs. Buy (890 € Edge-Hardware vs. 8.000 € Smart-Camera), **Amortisation nach 2,9 Monaten**, **ROI +321 % im 1. Jahr** |

---

## 3. Verzeichnisstruktur

```text
/home/phwt/Desktop/STB/
├── configs/
│   └── config.yaml                  # Zentrale Projekt-, Kamera-, Trainings- & API-Parameter
├── data/
│   ├── raw/                         # 85 aufgenommene 1080p-Rohbilder + YOLO-Labels (.txt) + Metadaten (.json)
│   ├── raw_assemblies/              # Isolierte Szenenpakete mit Drauf-/Seitenbild, Teile-IDs & Sichtbarkeit
│   ├── processed/                   # Leakage-freier Split (yolo/ & crops/ für train, val, test)
│   └── drift_scenarios/             # 10 reale Drift-Aufnahmen (veränderter Lichtwinkel & Perspektive)
├── docker/
│   └── Dockerfile                   # Jetson L4T Produktions-Container inkl. Healthcheck
├── logs/
│   └── predictions.jsonl            # Laufendes Monitoring-Protokoll aller API-/UI-Vorhersagen
├── models/
│   ├── baseline/                    # geometric_rf_baseline.joblib & lego_geometry_cnn.pt
│   └── production/                  # Produktives YOLOv8n-Modell (best.pt & best.onnx)
├── reports/
│   ├── figures/                     # Alle Ergebnis-, Drift-, Grad-CAM-, SHAP- & Fairness-Grafiken
│   ├── data_quality_report.json     # DVC Stage 1 Validierungsbericht
│   ├── split_manifest.json          # DVC Stage 2 Split-Nachweis (Leakage-Prüfung)
│   ├── model_comparison.json        # Vollständiger 3-Modell-Vergleich auf Val & Test
│   ├── drift_report.json            # KS-Test Input-Drift & Performance-Drift-Analyse
│   ├── shap_summary.json            # TreeSHAP Feature-Attributionswerte
│   ├── fairness_robustness_report.json
│   ├── model_card.md                # Vollständige Model Card inkl. EU AI Act Einstufung
│   ├── business_case.md             # Make-or-Buy, TCO & ROI-Kalkulation
│   └── exam_qna_guide.md            # Spickzettel & Musterantworten für das 15-Minuten-Fachgespräch
├── src/
│   ├── api/main.py                  # FastAPI REST-Service (/health, /predict, /predict/pdf)
│   ├── bom/generator.py             # Stücklisten-Aggregation (Geometrie & Farb-Varianten)
│   ├── data/                        # Kamera-Treiber, Auto-Labeler, Farbextraktor, DVC Validate & Split
│   ├── explainability/              # Grad-CAM, TreeSHAP & Subgruppen-Fairness
│   ├── models/                      # Baseline (RF), Crop-CNN, YOLOv8Detector & GPU-NMS-Patch
│   ├── monitoring/                  # JSONL-Prediction-Logger & KS-Drift-Detektor
│   ├── training/                    # Metrik-Engine & MLflow-Trainingspipeline
│   ├── ui/                          # Einzelstein-/Baugruppen-Capture-Studios & Produktiv-App (app.py)
│   └── visualization/pdf_export.py  # DIN-A4 PDF-Stücklisten-Generator (fpdf2)
├── tests/                           # 20 automatisierte Unit- & Integrationstests (pytest)
├── dvc.yaml                         # Reproduzierbare Daten-Pipeline
└── requirements.txt                 # Gepinnte Abhängigkeiten für Jetson Orin (Python 3.8 / JetPack 5.1.3)
```

---

## 4. Schnellstart & Kommandos für die Live-Präsentation

Alle Befehle werden im Projektverzeichnis `/home/phwt/Desktop/STB` mit der vorkonfigurierten virtuellen Umgebung `.venv` ausgeführt:

### 4.1 Automatisierte Test-Suite ausführen (`pytest`)
```bash
/home/phwt/Desktop/STB/.venv/bin/pytest -v
```

### 4.2 Produktives Streamlit-Dashboard starten (Live-Scanner + BOM + PDF + XAI)
```bash
/home/phwt/Desktop/STB/.venv/bin/streamlit run src/ui/app.py --server.port 8501
```

### 4.3 FastAPI REST-Service starten (`/health`, `/predict`, `/predict/pdf`)
```bash
/home/phwt/Desktop/STB/.venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Interaktive Swagger-Dokumentation im Browser: `http://localhost:8000/docs`

### 4.4 Kameraaufnahmen und Seitenansichts-Trainingsdaten
```bash
/home/phwt/Desktop/STB/.venv/bin/streamlit run src/ui/capture_studio.py --server.address 0.0.0.0 --server.port 8502
```
Im Studio unter **Aufnahme** zwischen der C920-Draufsicht und der C930e-Seitenansicht wählen. Seitenansichts-Bilder und Labels werden getrennt von den bisherigen Draufsicht-Daten unter `data/raw_side/` gespeichert; Drift-Aufnahmen landen unter `data/drift_side/`. Die vorgeschlagenen Boxen vor dem Speichern kontrollieren und korrigieren.

### 4.5 Gepaarte Baugruppen-Aufnahmen (separater Pilot)
```bash
/home/phwt/Desktop/STB/.venv/bin/streamlit run src/ui/assembly_capture_studio.py --server.address 0.0.0.0 --server.port 8504
```
Das separate Studio nimmt Drauf- und Seitenansicht gleichzeitig auf. Baugruppen dürfen frei aus 1–12 LEGO-Steinen bestehen; jeder Steintyp ist optional, gleiche Steintypen dürfen mehrfach vorkommen. Die Steine sollen fest zusammengesteckt sein und möglichst mindestens zwei Höhenebenen bilden; eine Grundplatte wird nicht verwendet. Im Editor können zusätzliche Steine je Typ hinzugefügt oder einzelne Steine aus der Stückliste entfernt werden, und ihre Farben können eingestellt werden. Das Studio schlägt Boxen pro Ansicht mit der Einzelstein-Heuristik vor und ordnet Vorschläge gleicher Typen zunächst nach Farbe, dann räumlich zu. Diese Vorschläge müssen geprüft und bei Bedarf korrigiert oder ergänzt werden, da zusammengebaute/verdeckt liegende Steine falsch erkannt, falsch zugeordnet oder zusammengefasst werden können. Verdeckte Steine bleiben in der Stückliste, erhalten in der betreffenden Ansicht aber keine Box. Bereits gespeicherte Szenen lassen sich über „Gespeicherte Szene korrigieren“ nachträglich bearbeiten; dabei bleiben die Originalbilder unverändert, während Box-, Sichtbarkeits- und Segmentation-Labels neu erzeugt werden. Die Bilder, YOLO-Labels und gemeinsamen Szenenmetadaten landen ausschließlich unter `data/raw_assemblies/` und verändern weder den Einzelstein-Datensatz noch das Produktionsmodell.

### 4.6 DVC-Datenpipeline & MLflow-Experimente reproduzieren
```bash
# Datenvalidierung & leakage-freien Split prüfen
/home/phwt/Desktop/STB/.venv/bin/dvc repro

# Alle 3 Modelle trainieren & in MLflow loggen
/home/phwt/Desktop/STB/.venv/bin/python -m src.training.train

# Drift-, Grad-CAM-, SHAP- und Fairness-Berichte aktualisieren
/home/phwt/Desktop/STB/.venv/bin/python -m src.monitoring.drift
/home/phwt/Desktop/STB/.venv/bin/python -m src.explainability.gradcam
/home/phwt/Desktop/STB/.venv/bin/python -m src.explainability.shap_analysis
/home/phwt/Desktop/STB/.venv/bin/python -m src.explainability.fairness_eval
```

