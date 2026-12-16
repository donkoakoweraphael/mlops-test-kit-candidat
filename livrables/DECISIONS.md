Les choix que nous avons effectué lors du developpement sont les suivant :
- Nous avons initialié le dépot github ainsi que dvc pour suivre à la fois l'evolution du code et des fichiers non comités sur git (données et modèles)
- Nous avons modifié le notebook pour produire un pipeline reproductible pour l'entrainement et l'utilisation du modele. Elle a été configuré de manière à prendre en entrée les données brutes et produire directement la prédiction. Tous les traiments intermediaires sont encapsulé dans l'objet Pipeline que nous enrégistrons dans le finckier model.joblib
- Nous avons centralisé les configurations utilisés dans le code dans le fichier config.yaml que nous suivons avec git. Les résultats de l'entrainement du model sont stockées dans metrics.json, suivi de même par git. Nous pouvons ainsi savoir à tout moment,  quel configuration du model a donné un resulat.
- Nous avons créé le package sentiment_classifier en le configurant avec pyproject.toml. il contient les fichiers d'entrainement et d'inférence du modèle
- Des test (pytest) ont étté écrit pour tester les fonctions de nétoyage et d'entrainement
