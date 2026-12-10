# Business Case & Wirtschaftlichkeitsanalyse – Scan-to-BOM (STB)

**Projekt:** Kamerabasierte Bauteil-Erkennung & automatische Stücklistenerstellung (Bill of Materials)  
**Hardware-Plattform:** NVIDIA Jetson Orin NX 8GB + Logitech HD Pro Webcam C920 (Edge-AI-Prüfplatz)  
**Anwendungsdomäne:** Wareneingangsprüfung, Kommissionierung (Kitting) und Reverse-Engineering-Stücklistenerfassung im Maschinen- und Anlagenbau  

---

## 1. Ausgangssituation & Problemstellung im Maschinenbau

In der Montagevorbereitung, im Ersatzteilwesen und bei der Kommissionierung von Baugruppen-Kits müssen lose Einzelteile auf Vollständigkeit, Bauteilgeometrie und Stückzahl geprüft sowie in eine Stückliste (BOM) überführt werden.

| Prozessmerkmal | Manueller Ist-Prozess (Sichtprüfung & Handeingabe) | KI-gestützter Soll-Prozess (`Scan-to-BOM` Edge-Station) |
| :--- | :--- | :--- |
| **Erfassungszeit pro Kommissionier-Los (5–15 Teile)** | Ø **45,0 Sekunden** (Sichten, Zählen, Abtippen in ERP/Excel, PDF-Ablage) | **< 2,5 Sekunden** (Einlegen + **47,8 ms** KI-Inferenz + 1-Klick PDF-BOM) |
| **Menschliche Fehlerrate (Zähl-/Verwechslungsfehler)** | **1,8 % – 3,0 %** (Ermüdung bei monotoner Schichtarbeit) | **0,83 % Bauteil-Fehlerrate** (**99,17 % F1-Score**, **100 % Recall** auf dem Test-Split) |
| **Rückverfolgbarkeit (Audit-Trail)** | Keine Fotonachweise, manuelle Strichlisten | Automatischer DIN-A4 PDF-Prüfbericht mit Bounding-Box-Foto & `predictions.jsonl`-Log |
| **Datenschutz & Cloud-Abhängigkeit** | Papier-/Excel-basiert | **100 % On-Premise / Edge AI** auf Jetson Orin NX (keine Cloud-Latenz, kein Abfluss von CAD-/Bauteildaten) |

---

## 2. Build vs. Buy Entscheidung (Make-or-Buy-Analyse)

Vor der Eigenentwicklung auf Basis von `YOLOv8n` + `FastAPI` auf dem NVIDIA Jetson Orin NX wurden drei industrielle Alternativen bewertet:

| Bewertungskriterium | Option A: Kommerzielle Cloud-Vision-API (z. B. AWS Rekognition Custom Labels / Azure Custom Vision) | Option B: Proprietäres Industriekamera-Komplettsystem (z. B. Keyence IV3 / Cognex In-Sight) | Option C (Gewählt): Eigenentwicklung `Scan-to-BOM` (Jetson Orin NX + C920 + Open-Source MLOps) |
| :--- | :--- | :--- | :--- |
| **Einmalige Anschaffungskosten (CAPEX)** | ~ 800 € (Industrie-PC + Kamera) | **6.500 € – 9.800 €** pro Prüfplatz (Proprietäre Smart-Camera + Lizenzdongle) | **890 €** (Jetson Orin NX 8GB ~ 650 €, Logitech C920 ~ 80 €, Ringlicht/Stativ/Gehäuse ~ 160 €) |
| **Laufende Betriebskosten / Jahr (OPEX)** | **~ 4.300 € / Jahr** (Cloud-Inferenzgebühren pro Bild + Trainingsstunden + Bandbreite) | ~ 600 € / Jahr (Wartungsvertrag) | **~ 180 € / Jahr** (Stromverbrauch 15W Edge-Device ~ 45 € + interne Modellpflege) |
| **Latenzzeit pro Prüfung** | 450 – 1.200 ms (Netzwerk-Roundtrip) | 30 – 80 ms | **47,8 ms** (Lokale CUDA-Inferenz auf dem Orin NX) |
| **Erweiterbarkeit (Phase 2: Baugruppen & PDF-BOM)** | Stark eingeschränkt (nur Roh-JSON, keine direkte ERP-/PDF-Stücklistenlogik) | Eingeschränkt (Hersteller-Software an feste Prüfprogramme gebunden) | **Vollständig flexibel** (Geometrie-Klassen + Farb-Attribut + DIN-A4 PDF-Generator + Drift-Monitoring) |
| **Geheimhaltung / IP-Schutz** | Kritisch (Fertigungsbilder verlassen das Werk) | Hoch (Lokal) | **Maximal (100 % lokal im Hallennetzwerk)** |

**Fazit Build vs. Buy:**  
Die kommerzielle Cloud-Lösung (Option A) scheidet aufgrund laufender Bild-Transaktionskosten und IP-Schutz-Anforderungen im Maschinenbau aus. Proprietäre Smart-Kameras (Option B) sind bei reiner Gut/Schlecht-Prüfung stark, bieten jedoch keine offene Stücklisten-Aggregation (Farb-Subattribute, PDF-Export, statistisches Drift-Monitoring) und kosten das **8-Fache** in der Anschaffung. Die **Edge-Eigenentwicklung (Option C)** kombiniert minimale Hardwarekosten (890 €) mit voller MLOps-Kontrolle.

---

## 3. Total Cost of Ownership (TCO) & Return on Investment (ROI)

### 3.1 Kostenaufstellung (CAPEX & OPEX für 1 Prüfplatz)

1. **Einmalige Investitionskosten (CAPEX + Engineering):**
   - Edge-Hardware (NVIDIA Jetson Orin NX 8GB Developer Kit): **650,00 €**
   - Optische Sensorik (Logitech HD Pro Webcam C920, 1080p, V4L2): **80,00 €**
   - Mechanischer Aufbau (Stativ, 25-cm-Aufnahmehalterung, LED-Ringlicht): **160,00 €**
   - Initiales KI-Engineering (Datenerfassung mit Auto-Labeler, DVC/MLflow-Pipeline, FastAPI/Docker-Deployment, 40 Ingenieurstunden à 65 €/h interner Verrechnungssatz): **2.600,00 €**
   - **Gesamt-Initialinvestition ($I_0$):** **3.490,00 €**

2. **Laufende Betriebskosten pro Jahr (OPEX):**
   - Energiebedarf Edge-System (Ø 15 W × 8 h/Tag × 220 Arbeitstage = 26,4 kWh × 0,30 €/kWh): **~ 8,00 € / Jahr**
   - Jährliche Modell-Nachkalibrierung & DVC-Nachtraining bei Sortimentsänderung (4 h/Jahr à 65 €/h): **260,00 € / Jahr**
   - **Gesamt-OPEX pro Jahr:** **268,00 € / Jahr**

---

### 3.2 Quantifizierter Nutzen (Jährliche Einsparung)

Annahme für einen typischen Kommissionier- und Wareneingangsprüfplatz im Mittelstand:
- **Prüfvolumen:** $N = 120$ Baukasten-Prüfungen pro Arbeitstag $\times 220$ Arbeitstage = **26.400 Prüfungen / Jahr**.
- **Zeitersparnis pro Prüfung:** Reduktion von $45{,}0\text{ s}$ (manuell) auf $5{,}0\text{ s}$ (inkl. Teile auflegen & Scan auslösen) $\Rightarrow \Delta t = 40{,}0\text{ s}$ pro Los.
  $$\text{Eingesparte Arbeitszeit} = \frac{26.400 \times 40\text{ s}}{3.600\text{ s/h}} = 293{,}3\text{ Stunden / Jahr}$$
- **Personalkosten-Einsparung** (Werker-/Prüferstundensatz $38{,}00\text{ €/h}$ inkl. Lohnnebenkosten):
  $$E_{\text{Personal}} = 293{,}3\text{ h} \times 38{,}00\text{ €/h} = \mathbf{11.145{,}40\text{ € / Jahr}}$$
- **Fehlerfolgekosten-Reduktion (Qualitätsgewinn):**
  - Manuelle Fehlerrate bei 26.400 Kits ($2{,}0\,\%$): $528$ fehlerhafte Kits/Jahr.
  - Durch die automatische optische Prüfung + Fotonachweis werden **85 %** dieser Falschlieferungen/Nacharbeiten verhindert ($\approx 449$ vermiedene Reklamationen à $8{,}50\text{ €}$ interne Nacharbeits-/Handlingkosten):
  $$E_{\text{Qualität}} = 449 \times 8{,}50\text{ €} = \mathbf{3.816{,}50\text{ € / Jahr}}$$

- **Gesamter Bruttonutzen pro Jahr:**
  $$B_{\text{Brutto}} = 11.145{,}40\text{ €} + 3.816{,}50\text{ €} = \mathbf{14.961{,}90\text{ € / Jahr}}$$
- **Nettonutzen pro Jahr (nach Abzug OPEX von 268,00 €):**
  $$B_{\text{Netto}} = 14.961{,}90\text{ €} - 268{,}00\text{ €} = \mathbf{14.693{,}90\text{ € / Jahr}}$$

---

### 3.3 Amortisationsdauer (Payback Period) & ROI

$$\text{Amortisationsdauer} = \frac{I_0}{B_{\text{Netto}}} = \frac{3.490{,}00\text{ €}}{14.693{,}90\text{ € / Jahr}} = 0{,}238\text{ Jahre} \approx \mathbf{2{,}9\text{ Monate}}$$

$$\text{ROI (1. Jahr)} = \frac{B_{\text{Netto}} - I_0}{I_0} \times 100\,\% = \frac{14.693{,}90\text{ €} - 3.490{,}00\text{ €}}{3.490{,}00\text{ €}} \times 100\,\% = \mathbf{+321{,}0\,\%}$$

---

## 4. Strategische Skalierbarkeit (Ausblick Phase 2)

1. **Horizontale Skalierung (Multi-Station Rollout):**  
   Da die gesamte Software-Pipeline als **Docker-Container** (`docker/Dockerfile`) mit exportiertem `ONNX`-/PyTorch-Modell vorliegt, kostet jeder weitere Prüfplatz im Werk lediglich die reinen Hardwarekosten von **890,00 €** (keine erneuten Engineering-Kosten).
2. **Vertikale Skalierung (Phase 2 – Gebaute Baugruppen):**  
   Die Systemarchitektur trennt sauber zwischen Objektdetektion (`src/models/detector.py`), Farbanalyse (`src/data/color_extractor.py`) und Stücklisten-Aggregation (`src/bom/generator.py`). Für Phase 2 (Erkennung zusammengesteckter Baugruppen) muss lediglich der Datensatz in DVC um Baugruppen-Szenen erweitert und das `YOLOv8n`-Modell neu trainiert werden – API, Monitoring und PDF-Export bleiben unverändert bestehen.

