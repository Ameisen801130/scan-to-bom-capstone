#!/usr/bin/env bash
# Lädt die trainierten Modelle (Pilot, Kandidat, Production, Baseline) und
# die Baugruppen-/Drift-Daten aus dem GitHub-Release herunter und entpackt sie
# an die erwarteten Projektpfade (ohne große Binärdateien im Git-Repository).

set -euo pipefail

REPO_URL="${STB_RELEASE_BASE_URL:-https://github.com/Ameisen801130/scan-to-bom-capstone/releases/download/v1.0-artifacts}"
MODELS_ONLY="${1:-}"

mkdir -p models data

echo "[1/2] Lade trainierte Modelle (stb_models_v1.zip)..."
curl -fL "${REPO_URL}/stb_models_v1.zip" -o /tmp/stb_models_v1.zip
unzip -qo /tmp/stb_models_v1.zip -d .
rm -f /tmp/stb_models_v1.zip
echo "      Modelle erfolgreich unter models/ bereitgestellt."

if [ "${MODELS_ONLY}" != "--models-only" ]; then
    echo "[2/2] Lade Baugruppen- & Drift-Daten (stb_data_v1.zip)..."
    curl -fL "${REPO_URL}/stb_data_v1.zip" -o /tmp/stb_data_v1.zip
    unzip -qo /tmp/stb_data_v1.zip -d .
    rm -f /tmp/stb_data_v1.zip
    echo "      Daten erfolgreich unter data/ bereitgestellt."
else
    echo "[2/2] Übersprungen (--models-only)."
fi

echo "Fertig! Modelle und Daten sind einsatzbereit."
