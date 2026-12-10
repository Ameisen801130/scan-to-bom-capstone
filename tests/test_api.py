"""Automatisierte API-Tests für FastAPI `/health`, `/predict` und `/predict/pdf` (Baustein 3)."""

from pathlib import Path
from fastapi.testclient import TestClient

from src.api.main import app
from src.data.camera import DEFAULT_CONFIG_PATH, load_config

client = TestClient(app)


def test_api_health_endpoint() -> None:
    """Prüft den `/health`-Endpunkt auf Status 200 und geladene Modelle."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "yolov8n" in data["loaded_models"]
    assert "baseline_rf" in data["loaded_models"]


def test_api_predict_endpoint_on_real_test_image() -> None:
    """Sendet ein reales Testbild an `POST /predict` und prüft die zurückgegebene Stückliste."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    root = Path(cfg["project"]["root_dir"])
    test_images = [
        p
        for p in sorted((root / "data" / "processed" / "yolo" / "images" / "test").glob("*.jpg"))
        if not p.name.startswith("bg_empty") and not p.name.startswith("background")
    ]
    assert len(test_images) > 0
    sample_img = test_images[0]

    with sample_img.open("rb") as f:
        response = client.post(
            "/predict?model_type=yolov8n",
            files={"file": (sample_img.name, f, "image/jpeg")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    assert "bom" in payload
    assert payload["bom"]["total_parts"] >= 1
    assert "positions_by_geometry" in payload["bom"]


def test_api_predict_rejects_invalid_bytes() -> None:
    """Prüft die Fehlerbehandlung (HTTP 400) bei korrupten Bilddaten."""
    response = client.post(
        "/predict",
        files={"file": ("broken.jpg", b"not_an_image_at_all", "image/jpeg")},
    )
    assert response.status_code == 400

