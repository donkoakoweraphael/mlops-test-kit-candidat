import pandas as pd

from sentiment_classifier.config import load_config
from sentiment_classifier.train import construire_pipeline
from sentiment_classifier.utils import nettoyer, normaliser_score


def test_utils():
    assert nettoyer("  Très Déçu !  ") == "tres decu !"
    assert normaliser_score(5.0) == 1.0


def test_pipeline_entrainement_et_prediction():
    cfg = load_config()
    cfg["model"]["min_df"] = 1

    df_test = pd.DataFrame({
        "texte": [
            "Service rapide et efficace",
            "Le site plante au paiement",
            "Très bon accueil",
            "Attente trop longue",
        ],
        "score_csat": [4, 1, 5, 2],
    })
    y_test = ["positif", "negatif", "positif", "negatif"]

    pipeline = construire_pipeline(cfg)
    pipeline.fit(df_test, y_test)
    preds = pipeline.predict(df_test)

    assert len(preds) == 4
    assert list(preds) == y_test
