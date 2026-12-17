| Les choix que nous avons effectués lors de la prise en main de ce projet sont les suivants :

# Partie 1 : mise en production et monitoring
## 1.1. Industrialisation
### 1.1.1. Code
- Nous avons initialié le dépot github ainsi que dvc pour suivre à la fois l'evolution du code et des fichiers non comités sur git (données et modèles) ;
- Nous avons modifié le notebook pour produire un pipeline reproductible pour l'entrainement et l'utilisation du modele. Elle a été configuré de manière à prendre en entrée les données brutes et produire directement la prédiction. Tous les traiments intermediaires sont encapsulé dans l'objet Pipeline que nous enrégistrons dans le finckier model.joblib ;
- Nous avons centralisé les configurations utilisés dans le code dans le fichier config.yaml que nous suivons avec git. Les résultats de l'entrainement du model sont stockées dans metrics.json, suivi de même par git. Nous pouvons ainsi savoir à tout moment,  quel configuration du model a donné un resulat ;
- Nous avons créé le package sentiment_classifier en le configurant avec pyproject.toml. il contient les fichiers d'entrainement et d'inférence du modèle ;
- Des test (pytest) ont étté écrit pour tester les fonctions de nétoyage et d'entrainement.

### 1.1.2. Suivi des expériences
- Nous avons configurer mlflow pour le suivi des entrainemments du model. Il enregistre à chaque fois les hyperparametres de l'entrainnement et les metriques resultantes ;
- mlflow a été réglé pour stocker les modeles et les donnés de chaque execution dans un stockage s3 (minio en local dans notre cas) dans le but de simuler un environnement proche de la production ;
- le fichier d'inférence du modele a été modifié pour cette fois charger le modele avec mlflow plutot que joblib que nous utilisions au depart. De cette manière, pour charger le modele, notre code interroge directement le stockage s3 ;
- Par la suite il ne nous est plus utile de suivre les versions du fichier model.joblib dvc pour versionner le model car mlflow gere cela de manière plus efficace et nous fourni en plus les options de comparaison des performances des modèles.

### 1.1.3. Service
- Pendant l'entrainement, nous n'enregistrons pas le model en local. Nous chargeons les infos affichés par l'API directement depuis mlflow.

### 1.1.4. Conteneurisation
- Nous avons utilisé uv pour resoudre les dépendances du projet et fixer un requirements.lock afin de rendre les builds reproductibles pour chaque commit.

### 1.1.5. Intégration continue
- Nous avons executé lint avec ruff. Un check à été fait sur les fichiers du dossier src et test pour éliminer les imports inutiles et resoudre un probleme de déclaration des exceptions ;
- Nous avons ajouté un workflow d'integration continu qui lances les tests et les services pour verifier que tout marche bien.

### 1.1.6. Contraintes pour le conteneur de l'API
- Nous avons configuré le docker compose pour limiter la RAM consomé à 1GB ;
- Pour reduire la taille de l'image, nous avons remplacé mlflow par mlflow-skinny qui contient les dependances utiles.

# Etapes suivantes qu'on aurait éffectué
- Reduire la taille de l'image en y copiant uniquement que le fichier du modele et en installant que les dependances nécessaires à sont execution ;
- Pour le démarrage sans réseau, dès le moment ou l'image est construite, les requètes peuvent lui etre envoyé même si le conteneur n'est pas connecté à internet ;
- Pour réduire la latence il faudra que nous ne chargions les modeles et les configurations qu'une seule fois en mémoire : au demarrage du service.
