from fastapi.testclient import TestClient
from sentiment_classifier.api import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_model_info_endpoint():
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert "metrics" in data

def test_predict_endpoint():
    payload = {
        "textes": ["Le site plante au moment du paiement", "Accueil parfait"],
        "scores_csat": [1.0, 5.0],
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["nombre_avis"] == 2
    assert len(data["predictions"]) == 2
