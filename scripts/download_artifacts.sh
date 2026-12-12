#!/usr/bin/env bash
# Lädt die trainierten Modelle (Pilot, Kandidat, Production, Baseline) und
# die Baugruppen-/Drift-Daten aus dem GitHub-Release herunter und entpackt sie
# an die erwarteten Projektpfade (ohne große Binärdateien im Git-Repository).

set -euo pipefail

REPO_URL="${STB_RELEASE_BASE_URL:-https://github.com/Ameisen801130/scan-to-bom-capstone/releases/download/v1.0-artifacts}"
MODELS_ONLY="${1:-}"

mkdir -p models data

download_and_extract() {
    local filename="$1"
    local url="${REPO_URL}/${filename}"
    local tmp_zip="/tmp/${filename}"

    if command -v curl >/dev/null 2>&1; then
        curl -fL "${url}" -o "${tmp_zip}"
    else
        python3 -c "import urllib.request; urllib.request.urlretrieve('${url}', '${tmp_zip}')"
    fi

    if command -v unzip >/dev/null 2>&1; then
        unzip -qo "${tmp_zip}" -d .
    else
        python3 -c "import zipfile; zipfile.ZipFile('${tmp_zip}').extractall('.')"
    fi
    rm -f "${tmp_zip}"
}

echo "[1/2] Lade trainierte Modelle (stb_models_v1.zip)..."
download_and_extract "stb_models_v1.zip"
echo "      Modelle erfolgreich unter models/ bereitgestellt."

if [ "${MODELS_ONLY}" != "--models-only" ]; then
    echo "[2/2] Lade Baugruppen- & Drift-Daten (stb_data_v1.zip)..."
    download_and_extract "stb_data_v1.zip"
    echo "      Daten erfolgreich unter data/ bereitgestellt."
else
    echo "[2/2] Übersprungen (--models-only)."
fi

echo "Fertig! Modelle und Daten sind einsatzbereit."
