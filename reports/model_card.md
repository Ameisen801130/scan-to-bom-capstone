# Model Card – Scan-to-BOM (STB) Phase 1 LEGO-Bausteindetektor

**Dokumenten-Status:** Produktiv-Release v1.0 (Phase 1)  
**Plattform:** NVIDIA Jetson Orin NX 8GB (`CUDA 11.4`, `JetPack 5.1.3 / L4T R35.5.0`)  
**Verantwortliches Engineering-Team:** KI-Engineering Capstone Projekt (`Scan-to-BOM`)  

---

## 1. Modell-Details & Architektur

| Eigenschaft | Hauptmodell (`YOLOv8n`) | Geometrie-Baseline (`Random Forest`) | XAI-Referenzmodell (`LegoGeometryCNN`) |
| :--- | :--- | :--- | :--- |
| **Modelltyp** | End-to-End One-Stage Object Detector (`Ultralytics YOLOv8n`) | Zweistufige Pipeline: Lokale CIELAB/HSV-Hintergrundsubtraktion + `RandomForestClassifier` | Zweistufige Pipeline: Lokale Hintergrundsubtraktion + Letterboxed 3-Block-CNN (`96x96`) |
| **Parameteranzahl** | 3.006.233 Parameter (8,1 GFLOPs) | 100 Entscheidungsbäume (`max_depth=6`, 5 Geometrie-Features) | 158.915 Parameter (`conv1`–`conv3` + Global Avg Pool) |
| **Artefakt-Pfad** | `models/production/best.pt` & `models/production/best.onnx` | `models/baseline/geometric_rf_baseline.joblib` | `models/baseline/lego_geometry_cnn.pt` |
| **Eingabeformat** | BGR-Kamerabild `1920x1080` (intern skaliert auf `640x640` mit Letterboxing) | BGR-Kamerabild `1920x1080` $\rightarrow$ 5 Kontur-Merkmale (`aspect_ratio`, `perimeter_ratio`, `norm_area`, `extent`, `solidity`) | Quadratischer Letterbox-Crop `96x96x3` (Seitenverhältnis bleibt erhalten) |
| **Ausgabeformat** | Bounding Box `(x1, y1, x2, y2)`, Geometrie-Klasse (`0, 1, 2`), Konfidenz `[0..1]` + HSV/CIELAB Farb-Attribut | Identisches `DetectionResult`-Schema | Identisches `DetectionResult`-Schema + Grad-CAM Heatmap (`96x96`) |

---

## 2. Verwendungszweck (Intended Use) & Abgrenzung (Out-of-Scope)

### 2.1 Primärer Einsatzzweck (Phase 1)
- Automatische optische Erfassung, Lokalisierung, Zählung und **Stücklistenerstellung (Bill of Materials / BOM)** für **einzeln liegende (nicht überlappende) LEGO-Bausteine** auf einer ebenen, hellen Arbeitsfläche unter ca. **25 cm Arbeitsabstand** (`focus_absolute=35`).
- Klassifikation erfolgt **strikt nach der 3D-/2D-Bauteilgeometrie** in drei Klassen:
  - `0`: **`LEGO 2x2`** (4 Noppen, Nennmaß $16{,}0 \times 16{,}0\text{ mm}$, Seitenverhältnis $1:1$)
  - `1`: **`LEGO 4x2`** (8 Noppen, Nennmaß $32{,}0 \times 16{,}0\text{ mm}$, Seitenverhältnis $2:1$)
  - `2`: **`LEGO 6x1`** (6 Noppen, Nennmaß $48{,}0 \times 8{,}0\text{ mm}$, Seitenverhältnis $6:1$)
- Die **Bausteinfarbe** (`rot`, `gelb`, `blau`, `gruen`, `orange`, `grau`, `schwarz`, `weiss`) wird entkoppelt von der Geometrie-Klasse durch `src/data/color_extractor.py` als dokumentiertes Stücklisten-Attribut bestimmt.

### 2.2 Nicht vorgesehener Einsatz (Out-of-Scope in Phase 1)
- **Zusammengesteckte Baugruppen / stark verdeckte Stapel:** In Phase 1 müssen die Bausteine räumlich getrennt auf der Prüffläche liegen. Die Erkennung montierter Baugruppen ist explizit als **Phase 2** konzipiert.
- **Sicherheitskritische Personen- oder Gefahrstoffüberwachung:** Das System darf nicht zur Überwachung von Mitarbeitenden oder als Sicherheitslichtschranke an Pressen/Robotern eingesetzt werden.

---

## 3. Trainings- und Evaluationsdaten (DVC-versioniert)

Der Datensatz wurde direkt am physischen Prüfplatz mit der **Logitech HD Pro Webcam C920** (`1920x1080`, MJPG, manueller Fokus `focus_absolute=35`) aufgenommen, über `src/data/validate.py` geprüft und mit `src/data/split.py` **szenenbasiert (leakage-frei)** aufgeteilt:

- **Gesamtumfang (`data/raw/`):** 85 validierte Full-HD-Aufnahmen mit **370 annotierten Baustein-Instanzen** (`159× LEGO 2x2`, `119× LEGO 4x2`, `92× LEGO 6x1`; Imbalance-Ratio `1,728`, `0` Validierungsfehler).
- **Leakage-freier Szenen-Split (`data/processed/yolo/`):**
  - `train`: 59 Szenen (256 Bausteine)
  - `val`: 13 Szenen (54 Bausteine)
  - `test`: 13 ungesehene Szenen (60 Bausteine)
- **Drift-Testdatensatz (`data/drift_scenarios/`):** 10 zusätzliche Szenen unter stark verändertem Beleuchtungswinkel (Schattenwurf, reduziertes Ringlicht, verdoppelte Kontrast-Standardabweichung) und geneigter Kameraperspektive.

---

## 4. Quantitative Leistungsmetriken (Test-Split & Drift-Szenarien)

Alle Metriken wurden reproduzierbar (`random_seed = 42`) auf dem ungesehenen **Test-Split** sowie den **Drift-Szenarien** gemessen (`reports/model_comparison.json`, `reports/drift_report.json`):

| Modell | Test Precision | Test Recall | Test F1-Score | Test mAP@50 | Test mAP@50-95 | Exakte BOM-Rate (Test) | F1-Score unter Drift (`data/drift_scenarios`) | Inferenzzeit (Jetson Orin NX) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Geometrie-Baseline (`OpenCV + RF`)** | 98,33 % | 98,33 % | 98,33 % | – | – | **92,31 %** | 78,95 % (*-19,38 %-Punkte*) | 227,1 ms |
| **2. Zweistufiges CNN (`LegoGeometryCNN`)** | 95,00 % | 95,00 % | 95,00 % | – | – | 76,92 % | – | 222,4 ms |
| **3. Hauptmodell (`YOLOv8n` CUDA)** | **98,36 %** | **100,00 %** | **99,17 %** | **99,50 %** | **93,22 %** | **92,31 %** | **98,67 %** (*nur -0,50 %-Punkte*) | **47,8 ms** |

### Klassenweise Test-Performance des Hauptmodells (`YOLOv8n`)
- **`LEGO 2x2`:** Precision = **96,30 %**, Recall = **100,00 %**, F1 = **98,11 %** (26/26 erkannt)
- **`LEGO 4x2`:** Precision = **100,00 %**, Recall = **100,00 %**, F1 = **100,00 %** (19/19 erkannt)
- **`LEGO 6x1`:** Precision = **100,00 %**, Recall = **100,00 %**, F1 = **100,00 %** (15/15 erkannt)

---

## 5. Explainable AI (XAI), Fairness & Robustheit (Baustein 5)

1. **Visuelle Erklärbarkeit mit Grad-CAM (`reports/figures/gradcam_examples.png`):**  
   Die Grad-CAM-Aktivierungs-Heatmaps auf der letzten Faltungsschicht (`conv3`) des `LegoGeometryCNN` belegen, dass die Klassifikationsentscheidung durch die **Bauteil-Längskanten und das Noppenraster** (quadratisch 1:1 vs. kompakt-rechteckig 2:1 vs. Stabgeometrie 6:1) gesteuert wird und nicht durch den weißen Tischhintergrund.
2. **Globale Merkmalsbedeutung mit TreeSHAP (`reports/figures/shap_feature_importance.png`):**  
   Die exakte TreeSHAP-Analyse auf den 5 geometrischen Konturmerkmalen bestätigt die physikalische Erwartung aus dem Maschinenbau: Das **Seitenverhältnis (`aspect_ratio`)** und das **Umfangs-Flächen-Verhältnis (`perimeter_ratio`)** liefern den höchsten Entscheidungsbeitrag zur Trennung von `2x2`, `4x2` und `6x1`.
3. **Subgruppen-Fairness über alle Bausteinfarben (`reports/figures/fairness_by_color_and_size.png`):**  
   Durch die starke Farbton-Augmentierung im Training (`hsv_h = 0.5`, `hsv_s = 0.7`) und die kanalinvariante Crop-Augmentierung erkennt das Hauptmodell Steine unabhängig von ihrer Farbe (`rot`, `gelb`, `blau`, `gruen`, `orange`, `grau`, `schwarz`) mit konstant hoher Erkennungsrate.

---

## 6. Regulatorische Einordnung nach EU AI Act

Gemäß der **Verordnung (EU) 2024/1689 (EU AI Act)** wird das System `Scan-to-BOM` wie folgt klassifiziert:

- **Kein Verbotenes KI-System (Art. 5 EU AI Act):** Es findet keinerlei unterschwellige Beeinflussung, Social Scoring oder biometrische Echtzeit-Fernidentifizierung statt.
- **Kein Hochrisiko-KI-System (Art. 6 i. V. m. Anhang I & Anhang III EU AI Act):**  
  - Das System ist **kein Sicherheitsbauteil** einer Maschine im Sinne der EU-Maschinenverordnung (keine Eingriffe in Not-Halt-Kreise oder Personenschutzfunktionen).
  - Es verarbeitet **keine personenbezogenen oder biometrischen Daten** (im Kamerasichtfeld befindet sich ausschließlich die 25-cm-Tischplatte mit Kunststoff-Bauteilen) und trifft keine Entscheidungen über Arbeitnehmer (Anhang III Nr. 4 ausgeschlossen, da das Logging in `predictions.jsonl` rein bauteilspezifisch ohne Werker-ID erfolgt).
- **Einstufung:** **KI-System mit minimalem Risiko (Titel IX / Art. 95 EU AI Act)**.  
  Trotz fehlender gesetzlicher Hochrisiko-Pflichten setzt `Scan-to-BOM` freiwillig zentrale Vertrauensstandards aus Kapitel III um: vollständige Daten-Governance (DVC), Nachvollziehbarkeit (MLflow + JSONL-Logging), menschliche Aufsicht (Visuelles Bounding-Box-Overlay in der Streamlit-UI) sowie technische Robustheits- und Drift-Überwachung (KS-Test).

---

## 7. Bekannte Limitationen & Risikominderung

1. **Direkt aneinanderstoßende Steine gleicher Farbe:** Liegen zwei gleichfarbige Steine (z. B. zwei rote `2x2`-Steine) mit $0\text{ mm}$ Spalt exakt Kante an Kante, erscheinen sie optisch wie ein `4x2`-Stein. *Maßnahme:* Bedienhinweis in der UI (Mindestabstand $\ge 5\text{ mm}$ in Phase 1).
2. **Starke spiegelnde Reflexion auf schwarzen/weißen Steinen:** Direktes Sonnenlicht kann Glanzlichter erzeugen. *Maßnahme:* Der KS-Drift-Detektor (`src/monitoring/drift.py`) überwacht Helligkeits- und Kontrastverschiebungen automatisch und schlägt bei $p < 0{,}05$ Alarm.

