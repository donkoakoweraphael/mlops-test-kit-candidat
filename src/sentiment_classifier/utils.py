import unicodedata


def nettoyer(texte):
    texte = texte.lower()
    texte = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode("ascii")
    return texte.strip()

def normaliser_score(x):
    return x / 5.0
