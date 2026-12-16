import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

from sentiment_classifier.config import PROJECT_ROOT, load_config
from sentiment_classifier.utils import nettoyer, normaliser_score


def construire_pipeline(cfg: dict) -> Pipeline:
    preprocesseur = ColumnTransformer([
        ("texte", TfidfVectorizer(ngram_range=tuple(cfg["model"]["ngram_range"]), min_df=cfg["model"]["min_df"], preprocessor=nettoyer), cfg["features"]["texte"]),
        ("score_csat", FunctionTransformer(normaliser_score), [cfg["features"]["score_csat"]])
    ])

    pipeline = Pipeline([
        ("preprocesseur", preprocesseur),
        ("modele", LogisticRegression(max_iter=cfg["model"]["max_iter"], C=cfg["model"]["C"]))
    ])

    return pipeline


def entrainer(config_path: str | Path | None = None) -> dict:
    cfg = load_config(config_path)

    data_path = PROJECT_ROOT / cfg["paths"]["data_path"]
    model_path = PROJECT_ROOT / cfg["paths"]["model_path"]
    metrics_path = PROJECT_ROOT / cfg["paths"]["metrics_path"]

    df = pd.read_csv(data_path)

    X = df[[cfg["features"]["texte"], cfg["features"]["score_csat"]]]
    y = df[cfg["features"]["label"]]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["split"]["test_size"], random_state=cfg["split"]["random_state"], stratify=y)

    pipeline = construire_pipeline(cfg)
    pipeline = pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    acc = round(accuracy_score(y_test, pred), 4)
    print("Accuracy :", acc)
    print(classification_report(y_test, pred))

    joblib.dump(pipeline, model_path)

    report = classification_report(y_test, pred, output_dict=True)
    metrics = {
        "accuracy": acc,
        "macro_avg": {
            "precision": round(report["macro avg"]["precision"], 4),
            "recall": round(report["macro avg"]["recall"], 4),
            "f1_score": round(report["macro avg"]["f1-score"], 4),
        },
        "weighted_avg": {
            "precision": round(report["weighted avg"]["precision"], 4),
            "recall": round(report["weighted avg"]["recall"], 4),
            "f1_score": round(report["weighted avg"]["f1-score"], 4),
        },
        "par_classe": {
            classe: {
                "precision": round(scores["precision"], 4),
                "recall": round(scores["recall"], 4),
                "f1_score": round(scores["f1-score"], 4),
                "support": int(scores["support"]),
            }
            for classe, scores in report.items()
            if isinstance(scores, dict) and classe not in ("macro avg", "weighted avg")
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    entrainer()
