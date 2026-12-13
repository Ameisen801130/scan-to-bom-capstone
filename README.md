# Scan-to-BOM (STB) – KI-gestützte Bauteil-Erkennung & Automatische Stücklistenerstellung

**Angewandte KI & KI-Engineering (AKE) · Capstone-Projekt · WS 2026/27**  
**Zielplattform:** NVIDIA Jetson Orin NX 8GB (`JetPack 5.1.3 / L4T R35.5.0`, `CUDA 11.4`, Python 3.8)  
**Sensoren:** Dual-Kamera-Fotobox – Logitech C920 (Draufsicht / Top-Down) + Logitech C930e (Seitenansicht / Side) + Logitech Litra Glow Ringlicht

---

## 1. Problemstellung

In der Kleinserienfertigung, im Prototypenbau und in der Qualitätssicherung ist das manuelle Erfassen und Zählen loser oder zusammengesteckter Bauteile zeitaufwendig und fehleranfällig. `Scan-to-BOM (STB)` automatisiert diesen Prozess durch eine KI-gestützte optische Erkennung direkt auf einer lokalen Edge-Plattform (NVIDIA Jetson Orin NX) ohne Cloud-Abhängigkeit. Zwei synchronisierte Kameras (Draufsicht und Seitenansicht) erfassen LEGO-Einzelsteine und mehrstufige Baugruppen der Klassen `LEGO 2x2`, `LEGO 4x2` und `LEGO 6x1` rein anhand ihrer Geometrie sowie der Farbe als Zusatzattribut. Eine nachgelagerte 2-Kamera-Fusion mit Plausibilitäts-Ampel erzeugt daraus in Echtzeit (~145 ms) eine normgerechte Stückliste (Bill of Materials / BOM) inklusive DIN-A4-PDF-Export, während ein 3-Ebenen-Monitoring (KS-Test, PSI, Proxy-Ampel) frühzeitig vor Data- und Prediction-Drift im laufenden Betrieb warnt.

---

## 2. Schnellstart (lauffähig in 3 Befehlen)

Im Projektverzeichnis ausführen:

```bash
# 1. Abhängigkeiten in virtueller Umgebung installieren
python3 -m venv .venv --system-site-packages && .venv/bin/pip install -r requirements.txt

# 2. Trainierte Modelle & Daten herunterladen (GitHub Release, ~76 MB)
bash scripts/download_artifacts.sh

# 3. Produktive Streamlit-Web-UI starten (http://localhost:8501)
.venv/bin/streamlit run src/ui/app.py --server.address 0.0.0.0 --server.port 8501
```

> **Hinweis zur Prüfung auf einem eigenen Rechner (ohne USB-Kameras):**  
> Die beiden Fotobox-Kameras (Logitech C920 & C930e) sind physisch am **NVIDIA Jetson Orin NX** angeschlossen. Beim Start auf einem eigenen Laptop (Windows/macOS/Linux) ohne angeschlossene Kameras einfach im Reiter **„01 · Live-Scanner & Stückliste“** unter **Signalquelle** auf **„Bilddatei importieren (JPEG / PNG)“** wechseln und eines der **3 direkt im Repository mitgelieferten Beispielbilder aus `demo_images/`** (oder beliebige Bilder aus `data/raw_assemblies/`) hochladen – dann laufen Objekterkennung, Explosionszeichnung, Stückliste, PDF-Export sowie die Reiter **„02 · Modellvergleich“** und **„03 · Monitoring & Drift“** vollständig lokal ohne Kameras.  
> **Live-Demo (Abschlusspräsentation):** Für die Live-Kamera-Vorführung schalten wir uns direkt auf den **Jetson Orin NX** in unserer Fotobox (`http://<Jetson-IP>:8501`).

**FastAPI REST-Service, Tests & Container:**
```bash
# FastAPI REST-Service starten (Swagger-UI: http://localhost:8000/docs)
.venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Vollständige Test-Suite (47 Pytest-Tests)
.venv/bin/pytest -v

# Alternativ: Produktions-Container bauen & starten
docker build -f docker/Dockerfile -t stb-api . && docker run --rm -p 8000:8000 stb-api
```

*(Optionale Umgebungsvariablen können aus `.env.example` nach `.env` kopiert werden; `.env` ist in `.gitignore` ausgeschlossen.)*

---

## 3. Datenquelle & Lizenz

- **Datenquelle:** Vollständig selbst aufgenommene Bilddaten in unserer kalibrierten Dual-Kamera-Fotobox (25 cm Arbeitsabstand, manuell fixierter Fokus, definiertes Ringlicht). Es werden keine personenbezogenen Daten und keine externen Drittdatensätze verwendet.
- **Umfang:**
  - **Baugruppen-Datensatz (`data/raw_assemblies/`):** **110 gepaarte Szenen** (je 110 Top-Down- & 110 Side-Aufnahmen) mit Soll-Stückliste, Bounding-Boxen und Sichtbarkeits-Metadaten, versioniert via `data/raw_assemblies.dvc`.
  - **Einzelstein- & Drift-Datensätze (`data/raw/`, `data/raw_side/`, `data/drift_scenarios/`):** Einzelstein-Aufnahmen für Phase-1-Vergleich sowie 10 reale Drift-Aufnahmen unter verändertem Licht und Kamerawinkel.
- **Lizenz:** Eigene Aufnahmen der Projektgruppe, bereitgestellt unter **CC-BY-4.0** (Code unter **MIT-Lizenz**).
- **Reproduzierbarkeit & Splits:** Fester `seed=42`, strikte Trennung nach `scene_id` (kein Data Leakage, Top & Side derselben Szene immer im selben Split). Endgültiger Baugruppen-Split (`reports/final_split_manifest.json`): **77 Train / 17 Val / 16 Test**. Der Test-Split wurde ausschließlich **einmalig** für die finale Endauswertung (`reports/final_test_results.json`) verwendet.

---

## 4. Zentrale Ergebnisse (Modellvergleich, Monitoring & Verantwortung)

- **Modellvergleich (einmaliger TEST-Split, 16 ungesehene Baugruppen-Szenen, `reports/final_test_results.json`):**
  - **Pilot 2-Kamera-Fusion (`YOLOv8n` Top + Side · finale Wahl):** Top `mAP@50 = 95,9 %`, Side `mAP@50 = 94,1 %`, **Exakte BOM-Rate `68,8 %`** (`11/16`), **Zählfehler `0,38` Steine/Szene**, Inferenz `145,1 ms`.
  - **Kandidat 2-Kamera-Fusion (110 Szenen, in UI zum Vergleich umschaltbar):** Top `mAP@50 = 93,0 %`, Side `mAP@50 = 94,0 %`, Exakte BOM-Rate `43,8 %` (`7/16`), Zählfehler `0,75` Steine/Szene *(früher Early-Stopping-Stopp bei Side Epoche 18 + Helligkeits-Shift in neuen Side-Daten)*.
  - **YOLOv8n-seg (nur Top):** Exakte BOM-Rate `12,5 %`, Zählfehler `1,44` Steine/Szene, `116,7 ms`.
  - **Geometrie-Baseline (OpenCV + Random Forest, nur Top):** Exakte BOM-Rate `0,0 %`, Zählfehler `2,31` Steine/Szene, `338,0 ms`.
- **3-Ebenen-Monitoring & Drift (`src/monitoring/drift.py`, Reiter `03 · Monitoring & Drift`):**
  1. **Data Drift (KS-Test):** Helligkeit, Kontrast, Schärfe, Sättigung je Kamera (`p < 0,05` in ≥ 2 Merkmalen → Alarm).
  2. **Prediction Drift (PSI):** Konfidenz, Stückzahl, Klassenanteile je Kamera (`< 0,10` grün, `0,10–0,25` gelb, `> 0,25` rot).
  3. **Proxy-Qualität ohne Musterlösung:** Gelb-Anteil relativ zum VAL-Normalwert (`64,7 %` → gelb ≥ `72,7 %`, rot ≥ `77,7 %`), Live-Ampel-Zeitreihe und `Side − Top`-Differenz mit VAL-Normalbereich.
- **Erklärbarkeit & Robustheit (`src/explainability/`, `reports/`):** EigenCAM & Grad-CAM (`reports/figures/eigencam_examples.png`, `reports/eigencam_summary.json`), TreeSHAP (`reports/figures/shap_feature_importance.png`) und Baugruppen-Robustheit nach Klasse, Farbe & Verdeckung (`reports/figures/fairness_assemblies.png`, `reports/fairness_assemblies.json`). Model Card, Business Case und Präsentation werden separat über MS Teams abgegeben.

---

## 5. Ordnerstruktur

```text
STB/
├── .env.example                     # Vorlage für optionale Umgebungsvariablen (.env in .gitignore)
├── .streamlit/config.toml           # Helles Apple-Monochrom-Theme für die Streamlit-UI
├── assets/                          # Logos & App-Icons für UI und PDF-Export
├── configs/config.yaml              # Zentrale Projekt-, Kamera-, Trainings- & API-Parameter
├── data/
│   ├── raw_assemblies.dvc           # DVC-Referenz der 110 gepaarten Baugruppen-Szenen
│   ├── raw/                         # Einzelstein-Rohbilder (Draufsicht)
│   ├── raw_side/                    # Einzelstein-Rohbilder (Seitenansicht)
│   └── drift_scenarios/             # 10 reale Drift-Aufnahmen (Fremdlicht / Winkel)
├── demo_images/                     # 3 fertige Beispielbilder zum direkten Hochladen in der UI
├── docker/Dockerfile                # Jetson-L4T-Produktions-Container inkl. Healthcheck
├── dvc.yaml & dvc.lock              # Reproduzierbare DVC-Datenpipeline
├── launch_stb_ui.sh                 # Ein-Klick-Starter für die Streamlit-UI (Port 8501)
├── mlruns/                          # MLflow-Experimentläufe (lokal ignoriert in Git)
├── models/
│   ├── pilot.dvc                    # DVC-Referenz der Pilot-Modelle (top_best.pt, side_best.pt)
│   ├── candidate.dvc                # DVC-Referenz der Kandidat-Modelle (top_best.pt, side_best.pt)
│   └── production.dvc               # DVC-Referenz der aktiven Produktionsmodelle + Archiv
├── reports/
│   ├── figures/                     # Lernkurven, Modellvergleich, Drift, EigenCAM/Grad-CAM, SHAP, Fairness
│   ├── final_split_manifest.json    # Erweiterter leakage-freier Split (110 Szenen, alt/neu)
│   ├── final_val_comparison.json    # Pilot vs. Kandidat auf VAL (17 gesamt & 12 alt)
│   ├── final_test_results.json      # Einmalige Endauswertung auf dem TEST-Split (16 Szenen)
│   └── monitoring_reference.json    # Referenz-Verteilungen für das 3-Ebenen-Monitoring
├── scripts/
│   ├── download_artifacts.sh        # Lädt Modelle & Daten aus dem GitHub-Release herunter
│   └── run_final_training.sh        # Sequenzielles Trainingsskript (Top & Side, Early Stopping)
├── src/
│   ├── api/main.py                  # FastAPI REST-Service (/health, /predict, /predict/pdf)
│   ├── bom/                         # Stücklisten-Generator & 2-Kamera-Fusion inkl. Ampel-Logik
│   ├── data/                        # Kamera-Treiber, Shared-Hub, Capture, Auto-Labeler, DVC-Split
│   ├── explainability/              # EigenCAM, Grad-CAM, TreeSHAP & Baugruppen-Robustheit
│   ├── models/                      # YOLOv8Detector, Geometrie-Baseline (RF), Crop-CNN, NMS-Patch
│   ├── monitoring/                  # JSONL-Prediction-Logger & 3-Ebenen-Drift-Engine (KS + PSI)
│   ├── training/                    # Trainings-, Evaluations- & Lernkurven-Skripte
│   ├── ui/                          # Produktiv-App (app.py) & beide Capture Studios
│   └── visualization/               # Explosionszeichnung & DIN-A4 PDF-Stückliste (fpdf2)
├── tests/                           # 47 automatisierte Unit- & Integrationstests (pytest)
└── requirements.txt                 # Exakt fixierte Python-Abhängigkeiten (pip freeze)
```

---

## 6. Weitere Kommandos (Capture Studios, DVC & Reproduktion)

```bash
# Einzelstein-Capture-Studio (Port 8502)
.venv/bin/streamlit run src/ui/capture_studio.py --server.address 0.0.0.0 --server.port 8502

# Gepaartes Baugruppen-Capture-Studio Top + Side (Port 8504)
.venv/bin/streamlit run src/ui/assembly_capture_studio.py --server.address 0.0.0.0 --server.port 8504

# Eingefrorenen Stand (Git + DVC) wiederherstellen
git checkout freeze-2026-12-12 && .venv/bin/dvc checkout

# DVC-Pipeline & Trainingsläufe reproduzieren
.venv/bin/dvc repro
bash scripts/run_final_training.sh
```
