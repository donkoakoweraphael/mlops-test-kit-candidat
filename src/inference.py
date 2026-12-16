"""Code d'inférence écrit pour la première démo du classifieur.

Usage :
    from inference import predire
    predire(["Le site plante au moment du paiement"])
"""
import joblib
import pandas as pd

MODEL_PATH = "../model.joblib"

pipeline = joblib.load(MODEL_PATH)

def predire(textes, scores_csat=None):
    if scores_csat is None:
        scores_csat = [3] * len(textes)  # valeur par défaut
    X = pd.DataFrame({
        "texte": textes,
        "score_csat": scores_csat
    })
    return list(pipeline.predict(X))
