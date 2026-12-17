from contextlib import asynccontextmanager

import mlflow
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from sentiment_classifier.config import load_config
from sentiment_classifier.inference import get_pipeline, predire


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="API Classification de Sentiment",
    version="0.1.0",
    lifespan=lifespan,
)


class AvisInput(BaseModel):
    textes: list[str] = Field(
        ...,
        min_length=1,
        json_schema_extra={"example": ["Le site plante au moment du paiement", "Service très rapide"]},
    )
    scores_csat: list[float] | None = Field(
        default=None,
        json_schema_extra={"example": [1.0, 5.0]},
    )


class PredictionOutput(BaseModel):
    predictions: list[str]
    nombre_avis: int


@app.get("/health")
def health():
    try:
        pipeline = get_pipeline()
        return {"status": "ok", "model_loaded": pipeline is not None}
    except (mlflow.MlflowException, OSError, RuntimeError) as e:
        raise HTTPException(status_code=503, detail=f"Modèle indisponible : {e}")


@app.get("/model-info")
def model_info():
    cfg = load_config()
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    client = MlflowClient()

    model_name = cfg["mlflow"]["registered_model_name"]
    versions = client.search_model_versions(f"name='{model_name}'")

    if not versions:
        raise HTTPException(status_code=404, detail="Aucune version de modèle trouvée dans MLflow.")

    latest_version = max(versions, key=lambda v: int(v.version))

    if latest_version.run_id:
        run = client.get_run(latest_version.run_id)

    return {
        "model_name": model_name,
        "model_version": latest_version.version,
        "run_id": latest_version.run_id,
        "artifact_source": latest_version.source,
        "features": [cfg["features"]["texte"], cfg["features"]["score_csat"]],
        "params": run.data.params,
        "metrics": run.data.metrics,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: AvisInput):
    if payload.scores_csat is not None and len(payload.scores_csat) != len(payload.textes):
        raise HTTPException(
            status_code=400,
            detail="La liste 'scores_csat' doit avoir la même longueur que 'textes'.",
        )
    preds = predire(payload.textes, payload.scores_csat)
    return PredictionOutput(predictions=preds, nombre_avis=len(preds))
