from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sentiment_classifier.api import app
from sentiment_classifier.config import load_config
from sentiment_classifier.train import construire_pipeline

client = TestClient(app)


@pytest.fixture(autouse=True)
def mini_pipeline():
    cfg = load_config()
    cfg["model"]["min_df"] = 1

    df_mini = pd.DataFrame({
        "texte": [
            "Service très rapide et efficace",
            "Le site plante au moment du paiement",
            "Accueil parfait à la mairie",
            "Attente interminable et décevante",
        ],
        "score_csat":[5.0, 1.0, 5.0, 1.0],
    })
    y_mini = ["positif", "negatif", "positif", "negatif"]

    pipeline = construire_pipeline(cfg)
    pipeline.fit(df_mini, y_mini)

    mock_client = MagicMock()
    mock_client.search_model_versions.return_value = [SimpleNamespace(version="1", run_id="fake_run_123", source="s3://mlflow-artifacts/1/fake_run_123/artifacts/model")]
    mock_client.get_run.return_value = SimpleNamespace(data=SimpleNamespace(params={"C": "10.0"}, metrics={"accuracy": 0.95}))

    with (
        patch("sentiment_classifier.inference.get_pipeline", return_value=pipeline),
        patch("sentiment_classifier.api.get_pipeline", return_value=pipeline),
        patch("sentiment_classifier.api.MlflowClient", return_value=mock_client),
    ):
        yield pipeline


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


def test_predict_validation_erreur():
    payload = {
        "textes": ["Un seul texte"],
        "scores_csat": [1.0, 5.0],
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
