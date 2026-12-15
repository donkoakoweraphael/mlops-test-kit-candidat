"""Génère l'historique d'avis à rescorer pour la partie 2 (environ 2 millions de lignes, ~300 Mo).

Usage : python generer_historique.py ../data/avis_citoyens.csv historique_avis.csv
"""
import sys
import numpy as np
import pandas as pd

N = 2_000_000

source, sortie = sys.argv[1], sys.argv[2]
base = pd.read_csv(source, usecols=["service", "canal", "texte"])
rng = np.random.default_rng(2026)
idx = rng.integers(0, len(base), N)
hist = base.iloc[idx].reset_index(drop=True)
hist.insert(0, "id_avis", [f"H-{i:07d}" for i in range(N)])
hist.to_csv(sortie, index=False)
print(f"{len(hist)} avis écrits dans {sortie}")
