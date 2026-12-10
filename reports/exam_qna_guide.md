# Prüfungsleitfaden & Fachgespräch-Spickzettel (100-Punkte-Rubrik) – Scan-to-BOM (STB)

**Zielgruppe:** Mündliche Projektverteidigung (15 Minuten Präsentation + Fachgespräch)  
**Hardware:** NVIDIA Jetson Orin NX 8GB (`phwt@scan-to-bom`) + Logitech HD Pro Webcam C920  
**Projekt-Pfad:** `/home/phwt/Desktop/STB`  

---

## 1.Der 60-Sekunden-Pitch (Einstieg ins Fachgespräch)

> *„In unserem KI-Engineering-Projekt **Scan-to-BOM (STB)** haben wir ein industrielles Edge-Vision-System auf dem **NVIDIA Jetson Orin NX 8GB** entwickelt, das lose Bauteile unter einer **Logitech C920 Full-HD-Kamera** in **47,8 Millisekunden** lokalisiert, rein anhand ihrer Geometrie in die drei Bauteilklassen **LEGO 2x2**, **LEGO 4x2** und **LEGO 6x1** klassifiziert, zusätzlich die Bauteilfarbe bestimmt und auf Knopfdruck eine normgerechte **DIN-A4-PDF-Stückliste (Bill of Materials)** generiert.*  
> *Auf unserem selbst aufgenommenen, mit **DVC** versionierten Datensatz (85 Szenen, 370 Bauteilinstanzen) erreicht unser produktives **YOLOv8n-Modell** auf dem ungesehenen Test-Split **99,50 % mAP@50**, **99,17 % F1-Score** und **100 % Recall**. Besonders spannend ist unser Drift-Experiment: Während unsere klassische **OpenCV+Random-Forest-Baseline** unter Standard-Ringlicht ebenfalls starke **98,33 % F1** erreicht, bricht sie unter Fremdlicht- und Winkel-Drift um **-19,38 Prozentpunkte** ein – wohingegen unser Deep-Learning-Hauptmodell mit **98,67 % F1** (nur -0,50 %-Punkte) extrem robust bleibt.“*

---

## 2. Die 6 Prüfungs-Bausteine im Detail (Typische Prüferfragen & Musterantworten)

### Baustein 1: Data Engineering & DVC (20 Punkte)

**Frage 1.1: Wie haben Sie Ihren Datensatz erhoben und warum haben Sie den Autofokus der Kamera deaktiviert?**
- **Antwort:** Wir haben 85 Full-HD-Szenen (`1920x1080`, MJPG) mit 370 annotierten Bausteinen sowie 10 zusätzliche Drift-Szenen aufgenommen (`src/data/camera.py`). Zu Beginn sprang der Hardware-Autofokus (`focus_auto=1`) der Logitech C920 auf der weißen Tischplatte ständig auf Unendlich (`focus_absolute=0`, sogenanntes *Focus Hunting*). Wir haben daraufhin über die Laplace-Varianz ($\text{Var}(\nabla^2 I)$) eine Fokus-Kalibrierkurve für unseren Arbeitsabstand von **25 cm** gemessen, das Schärfemaximum bei **`focus_absolute=35`** (`sharpness=170`) bestimmt und den Fokus per `v4l2-ctl` fest verriegelt.

**Frage 1.2: Wie verhindern Sie Data Leakage beim Aufteilen in Train, Validation und Test?**
- **Antwort:** In `src/data/split.py` gruppieren wir strikt nach der eindeutigen **`scene_id`** (`group_by_scene: true`) und schichten gleichzeitig nach dem Aufnahmemodus (`single_2x2`, `single_4x2`, `single_6x1`, `mixed_scene`, `bg_empty`). Dadurch können weder zwei Aufnahmen derselben Szene noch ausgeschnittene Einzelstein-Crops (`data/processed/crops/`) aus demselben Gesamtbild gleichzeitig in `train` (59 Bilder) und `test` (13 Bilder) landen. `tests/test_data.py` überprüft automatisch, dass die Schnittmenge der Szenen-IDs zwischen allen Splits exakt $\emptyset$ ist.

**Frage 1.3: Warum nutzen Sie DVC zusätzlich zu Git?**
- **Antwort:** Git ist für Quellcode gebaut, nicht für hunderte Megabyte an Rohbildern und Modellgewichten. In `dvc.yaml` sind unsere beiden Daten-Stages (`validate_data` und `split_data`) als deterministischer DAG definiert (`dvc.lock`). Jede Änderung an den Rohdaten (`data/raw/`) wird über MD5-Hashes versioniert, sodass wir mit `dvc repro` jederzeit exakt denselben Trainingsstand reproduzieren können.

---

### Baustein 2: Modellierung, Baseline & MLflow (20 Punkte)

**Frage 2.1: Warum haben Sie nicht einfach jede Kombination aus Form und Farbe als eigene Klasse (z. B. 3 Formen × 7 Farben = 21 Klassen) trainiert?**
- **Antwort:** Im Maschinenbau definiert die **Geometrie** die mechanische Funktion und Teilenummer des Grundkörpers, während die Farbe ein Oberflächenattribut ist. Würden wir 21 Klassen trainieren, bräuchte das Modell für jede neu hinzukommende Lieferantenfarbe hunderte neue Trainingsbilder. Stattdessen erzwingen wir im Training von `YOLOv8n` durch starke Farbton-Augmentierung (`hsv_h=0.5`, `hsv_s=0.7`) und beim `LegoGeometryCNN` durch zufällige Graustufen-/Kanal-Permutation, dass das neuronale Netz **100 % farbinvariant nach der Geometrie** (`1:1`, `2:1`, `6:1`) klassifiziert. Die Farbe wird anschließend deterministisch im HSV/CIELAB-Farbraum (`src/data/color_extractor.py`) aus dem Stein-Zentrum extrahiert.

**Frage 2.2: Wie ist Ihre Baseline aufgebaut und wann lohnt sich der Umstieg auf Deep Learning (`YOLOv8n`)?**
- **Antwort:** Unsere Baseline (`src/models/baseline.py`) nutzt eine lokale Hintergrundsubtraktion im CIELAB-Farbraum, extrahiert 5 rotationsinvariante Konturmerkmale (`aspect_ratio`, `perimeter_ratio`, `norm_area`, `extent`, `solidity`) und klassifiziert diese mit einem `RandomForestClassifier` (100 Bäume).
  - Unter idealem Ringlicht (`test`-Split) ist die Baseline mit **98,33 % F1** fast so genau wie `YOLOv8n` (**99,17 % F1**).
  - Der entscheidende Vorteil von `YOLOv8n` zeigt sich in **zwei Punkten**:
    1. **Geschwindigkeit auf der Orin-GPU:** `YOLOv8n` benötigt nur **47,8 ms** pro 1080p-Bild (**4,75× schneller** als die CPU-lastige OpenCV-Baseline mit **227,1 ms**).
    2. **Robustheit unter Drift:** Sobald Schattenwurf oder schräges Fremdlicht auftritt (`data/drift_scenarios/`), fällt die OpenCV-Baseline auf **78,95 % F1** (30 % exakte BOM-Rate), während `YOLOv8n` bei **98,67 % F1** (90 % exakte BOM-Rate) bleibt!

**Frage 2.3: Welches technische Problem trat beim Training auf dem Jetson Orin NX (ARM64) auf und wie haben Sie es gelöst?**
- **Antwort:** Auf dem Jetson Orin läuft NVIDIAs speziell kompiliertes PyTorch-Wheel (`torch-2.1.0a0+41361538.nv23.06`), dessen C++-ABI nicht mit der kompilierten C++-Erweiterung `torchvision._C` (`torchvision.ops.nms`) übereinstimmt. Wir haben daher in `src/models/torchvision_nms_patch.py` eine **vektorisierte GPU-Matrix-NMS in reinem PyTorch** implementiert, die alle paarweisen IoUs der Top-300 Boxen in einer einzigen Tensor-Operation in **< 0,3 ms** berechnet. Zusätzlich haben wir in `.venv/.../zz_jetson_tls_fix.pth` `libgomp` mit `RTLD_GLOBAL` vorgeladen, um den bekannten ARM64 Static-TLS-Speicherfehler beim gemeinsamen Import von OpenCV, PyTorch und Scikit-Learn dauerhaft zu lösen.

---

### Baustein 3: Deployment, MLOps, Testing & Docker (20 Punkte)

**Frage 3.1: Wie ist Ihr System produktiv bereitgestellt?**
- **Antwort:** Wir kapseln die Modellinferenz hinter einer einheitlichen Schnittstelle (`predict_image(bgr) -> List[DetectionResult]`) und stellen sie über zwei Kanäle bereit:
  1. **FastAPI REST-Service (`src/api/main.py`):** Bietet `GET /health` (prüft GPU & geladene Modelle), `POST /predict` (liefert strukturierte JSON-Stückliste + Bildqualitätsmetriken) und `POST /predict/pdf` (generiert direkt das DIN-A4 PDF).
  2. **Streamlit Produktions-Dashboard (`src/ui/app.py`):** Für Werker am Prüfplatz zur Live-Kamerasteuerung, visuellen Kontrolle und zum 1-Klick-PDF-Download.
  3. **Containerisierung (`docker/Dockerfile`):** Basiert auf `nvcr.io/nvidia/l4t-pytorch` für die Jetson-Orin-Architektur inkl. integriertem `HEALTHCHECK`.

---

### Baustein 4: Monitoring & Drift Detection (15 Punkte)

**Frage 4.1: Wie unterscheiden Sie im laufenden Betrieb zwischen Input Drift und Performance Drift?**
- **Antwort:** Da wir im laufenden Produktivbetrieb keine Ground-Truth-Labels in Echtzeit haben, loggt `src/monitoring/logger.py` bei jedem Request in `logs/predictions.jsonl` die physikalischen Eingabemerkmale (Helligkeit, Kontrast, Laplace-Schärfe, Sättigung) sowie die Modell-Konfidenzen.
- In `src/monitoring/drift.py` vergleichen wir die Verteilung der Eingabemerkmale mittels **zweiseitigem Kolmogorov-Smirnov-Test ($\alpha = 0{,}05$)** mit der Referenzverteilung (`data/raw/`):
  - Auf unseren 10 realen Drift-Aufnahmen (`data/drift_scenarios/`) steigt die Kontrast-Standardabweichung von **17,36** auf **34,81** (**+100,5 %**, $KS = 1{,}00, p = 0{,}0 < 0{,}05$) und die Helligkeit sinkt von **141,04** auf **132,93** ($KS = 0{,}90, p = 0{,}0 < 0{,}05$). Der Input-Drift-Alarm schlägt also zuverlässig an, **bevor** das Hauptmodell (`YOLOv8n`, F1 = 98,67 %) überhaupt nennenswert an Genauigkeit verliert!

---

### Baustein 5: Trustworthy AI – Explainability, Fairness & EU AI Act (15 Punkte)

**Frage 5.1: Wie beweisen Sie einem Qualitätsleiter, dass die KI keine „Black Box“ ist und tatsächlich die Bauteilgeometrie prüft?**
- **Antwort:** Wir setzen zwei komplementäre XAI-Verfahren ein:
  1. **Grad-CAM (`src/explainability/gradcam.py`):** Auf der letzten Faltungsschicht (`conv3`) unseres `LegoGeometryCNN` berechnen wir die Gradienten-gewichteten Aktivierungskarten. Die Heatmaps (`reports/figures/gradcam_examples.png`) zeigen, dass das Netz präzise auf die Außenkontur und Noppenreihe der Steine fokussiert.
  2. **TreeSHAP (`src/explainability/shap_analysis.py`):** Für unseren Geometrie-Random-Forest berechnen wir exakte SHAP-Werte (`reports/figures/shap_feature_importance.png`). Das Seitenverhältnis (`aspect_ratio`) und das Umfangs-Flächen-Verhältnis (`perimeter_ratio`) haben mit Abstand den größten absoluten SHAP-Einfluss.

**Frage 5.2: Wie fällt das System unter den EU AI Act?**
- **Antwort:** Gemäß Verordnung (EU) 2024/1689 handelt es sich um ein **KI-System mit minimalem Risiko**: Es verarbeitet keine biometrischen/personenbezogenen Daten (nur Bauteile auf der Tischplatte) und ist kein Sicherheitsbauteil nach Anhang I (greift nicht in Notausschaltungen ein). Dennoch erfüllen wir freiwillig die Transparenz-, Logging- und Human-Oversight-Anforderungen.

---

### Baustein 6: Business Case & ROI (10 Punkte)

**Frage 6.1: Ab wann rechnet sich Ihr System wirtschaftlich gegenüber einer Industriekamera oder manueller Zählung?**
- **Antwort:** Eine proprietäre Smart-Kamera (z. B. Keyence/Cognex) kostet inkl. Lizenz ca. **6.500–9.800 €**. Unser Edge-Aufbau (Jetson Orin NX + C920 + Stativ/Licht) kostet **890 €** an Hardware zuzüglich **2.600 €** einmaligem Engineering (**Gesamt-CAPEX: 3.490 €**). Bei 120 Prüfungen pro Tag (Zeitersparnis 40 Sekunden pro Los gegenüber manueller Zählung und ERP-Eingabe) spart das System jährlich **293,3 Arbeitsstunden** (**11.145 €**) sowie **3.816 €** an Fehlerfolgekosten. Damit amortisiert sich die Anlage bereits nach **2,9 Monaten** (**ROI im 1. Jahr: +321 %**).

