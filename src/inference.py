"""Code d'inférence écrit pour la première démo du classifieur.

Usage :
    from inference import predire
    predire(["Le site plante au moment du paiement"])
"""
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix

MODEL_PATH = "/home/datascience/projets/sentiment/model.joblib"

_artefacts = joblib.load(MODEL_PATH)
_vectorizer = _artefacts["vectorizer"]
_model = _artefacts["model"]


def pretraiter(texte):
    return texte.lower().strip()


def predire(textes, scores_csat=None):
    if scores_csat is None:
        scores_csat = [3] * len(textes)  # valeur par défaut
    X_texte = _vectorizer.transform([pretraiter(t) for t in textes])
    X_csat = csr_matrix(np.array(scores_csat).reshape(-1, 1) / 5.0)
    X = hstack([X_texte, X_csat])
    return list(_model.predict(X))
