#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/home/phwt/Desktop/STB"
cd "${APP_DIR}"
mkdir -p logs models/candidate reports/figures

LOG_FILE="${APP_DIR}/logs/final_training.log"
echo "============================================================" | tee -a "${LOG_FILE}"
echo "FINAL Training gestartet: $(date -Iseconds)" | tee -a "${LOG_FILE}"
echo "============================================================" | tee -a "${LOG_FILE}"

"${APP_DIR}/.venv/bin/python" -u -m src.training.train_final --view top 2>&1 | tee -a "${LOG_FILE}"
"${APP_DIR}/.venv/bin/python" -u -m src.training.train_final --view side 2>&1 | tee -a "${LOG_FILE}"

echo "============================================================" | tee -a "${LOG_FILE}"
echo "FINAL Training erfolgreich beendet: $(date -Iseconds)" | tee -a "${LOG_FILE}"
echo "============================================================" | tee -a "${LOG_FILE}"
