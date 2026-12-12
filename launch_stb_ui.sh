#!/usr/bin/env bash
# Startet die Scan-to-BOM Web-UI (falls noch nicht aktiv) und öffnet sie im Browser.

set -euo pipefail

APP_DIR="/home/phwt/Desktop/STB"
URL="http://localhost:8501"

if ! ss -tln 2>/dev/null | grep -q ":8501 "; then
    cd "${APP_DIR}"
    nohup "${APP_DIR}/.venv/bin/streamlit" run "${APP_DIR}/src/ui/app.py" \
        --server.address 0.0.0.0 \
        --server.port 8501 \
        --server.headless true \
        --theme.base light \
        --theme.primaryColor "#1d1d1f" \
        --theme.backgroundColor "#f5f5f7" \
        --theme.secondaryBackgroundColor "#ffffff" \
        --theme.textColor "#1d1d1f" \
        > /tmp/stb_ui.log 2>&1 &

    # Kurz warten, bis Streamlit auf Port 8501 bereit ist (max. 10 Sekunden)
    for _ in $(seq 1 20); do
        if ss -tln 2>/dev/null | grep -q ":8501 "; then
            break
        fi
        sleep 0.5
    done
fi

xdg-open "${URL}" >/dev/null 2>&1 &
