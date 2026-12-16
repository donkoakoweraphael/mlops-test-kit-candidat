"""Code d'inférence écrit pour la première démo du classifieur.

Usage :
    from inference import predire
    predire(["Le site plante au moment du paiement"])
"""
import mlflow
import pandas as pd

from sentiment_classifier.config import load_config


pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        cfg = load_config()
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        pipeline = mlflow.sklearn.load_model(cfg["mlflow"]["model_uri"])
    return pipeline


def predire(textes, scores_csat=None):
    cfg = load_config()
    if scores_csat is None:
        scores_csat = [cfg["features"]["default_score_csat"]] * len(textes)
    X = pd.DataFrame({
        cfg["features"]["texte"]: textes,
        cfg["features"]["score_csat"]: scores_csat
    })
    return list(get_pipeline().predict(X))
