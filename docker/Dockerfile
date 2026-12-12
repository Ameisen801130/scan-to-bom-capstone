# =============================================================================
# DOCKERFILE – SCAN-TO-BOM (STB) PRODUCTION SERVICE (NVIDIA JETSON ORIN L4T)
# =============================================================================
# Basis-Image für NVIDIA Jetson Orin NX (JetPack 5.1.3 / L4T R35.5.0 / PyTorch 2.1)
FROM nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3

LABEL maintainer="Scan-to-BOM Capstone Project (KI-Engineering)"
LABEL description="Kamerabasierte LEGO-Einzelsteinerkennung und automatische Stückliste (FastAPI & Streamlit)"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    PYTHONPATH=/app

WORKDIR /app

# Systemabhängigkeiten für OpenCV, V4L2-Kamerasteuerung und PDF-Generierung
RUN apt-get update && apt-get install -y --no-install-recommends \
    v4l-utils \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python-Abhängigkeiten installieren
COPY requirements.txt /app/requirements.txt
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir -r /app/requirements.txt

# Projektcode, Konfiguration und trainierte Produktionsmodelle kopieren
COPY configs/ /app/configs/
COPY src/ /app/src/
COPY models/ /app/models/
COPY reports/ /app/reports/

EXPOSE 8000 8501

# Healthcheck gegen den FastAPI /health Endpunkt
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Standardmäßig startet der Container den produktiven FastAPI-REST-Service
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

