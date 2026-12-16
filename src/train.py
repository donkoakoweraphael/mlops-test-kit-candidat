import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

from utils import nettoyer, normaliser_score


df = pd.read_csv("../data/avis_citoyens.csv")
print(df.shape)
df.head()


X = df[["texte", "score_csat"]]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)


preprocesseur = ColumnTransformer([
    ("texte", TfidfVectorizer(ngram_range=(1, 2), min_df=2, preprocessor=nettoyer), "texte"),
    ("score_csat", FunctionTransformer(normaliser_score), ["score_csat"])
])


pipeline = Pipeline([
    ("preprocesseur", preprocesseur),
    ("modele", LogisticRegression(max_iter=1000, C=10))
])


pipeline = pipeline.fit(X_train, y_train)


pred = pipeline.predict(X_test)
print("Accuracy :", round(accuracy_score(y_test, pred), 4))
print(classification_report(y_test, pred))


joblib.dump(pipeline, "../model.joblib")
