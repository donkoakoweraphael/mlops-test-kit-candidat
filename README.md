# Test technique – Département MLOps, Togo AI Lab

## Contexte

L'équipe Data Science a mis au point un prototype qui classe automatiquement les avis laissés par les usagers des services publics en ligne : positif, neutre ou négatif. Le prototype est jugé prometteur. On vous confie son passage en production (partie 1), puis la préparation de sa montée en charge (partie 2).

Vous recevez ce que l'équipe vous a transmis, en l'état :

| Élément | Description |
|---|---|
| `notebooks/prototype_sentiment.ipynb` | Notebook d'entraînement du prototype |
| `src/inference.py` | Code d'inférence écrit pour la première démo |
| `data/avis_citoyens.csv` | Avis annotés ayant servi à l'entraînement (janvier à septembre 2026) |
| `data/lot_production_2026-11.csv` | Avis reçus en production en octobre et novembre 2026, non annotés |
| `data/csat_differe_2026-11.csv` | Scores de satisfaction (1 à 5) reçus par enquête sept jours après l'avis, pour une partie du lot de production |
| `charge/generer_historique.py` | Script qui génère l'historique de 2 millions d'avis utilisé en partie 2 |
| `requirements.txt` | Dépendances indiquées par l'équipe |

Cible d'exécution : Python 3.11.

## Partie 1 – Mise en production et monitoring

### 1.1 Industrialisation

1. **Code :** structurer l'entraînement et l'évaluation en package Python, avec une configuration externalisée et des tests.
2. **Suivi des expériences :** tracer les entraînements et versionner le modèle avec l'outil de votre choix (MLflow recommandé).
3. **Service :** exposer le modèle via une API (FastAPI recommandé) avec au minimum `/predict`, `/health` et `/model-info`.
4. **Conteneurisation :** fournir un Dockerfile et un `docker-compose.yml` permettant de tout lancer en une commande.
5. **Intégration continue :** fournir un workflow GitHub Actions qui exécute lint, tests, build de l'image et un test de bon fonctionnement de l'API.

Contraintes pour le conteneur de l'API :

- **Mémoire :** 1 Go de RAM.
- **Image :** moins de 300 Mo.
- **Réseau :** démarrage sans accès internet.
- **Latence :** p95 inférieur à 100 ms par requête unitaire.

### 1.2 Monitoring

Le service doit pouvoir être surveillé en continu, et pas seulement analysé après coup.

1. **Journalisation des prédictions :** chaque prédiction est conservée de façon persistante, avec les informations nécessaires pour l'analyser plus tard. Le choix de ces informations vous revient et doit être justifié.
2. **Métriques techniques :** exposer un endpoint `/metrics` au format Prometheus (trafic, latence, erreurs, et tout ce qui vous semble utile).
3. **Qualité des données et dérive :** mettre en place un contrôle, déclenché périodiquement ou à la demande, qui compare les données reçues aux données de référence et signale les écarts.
4. **Performance du modèle :** exploiter les scores de satisfaction reçus en différé pour estimer la performance réelle du modèle en production.
5. **Tableau de bord et alertes :** fournir un tableau de bord (Grafana recommandé, provisionné dans le `docker-compose`) et au moins trois règles d'alerte, chacune avec un seuil justifié.

Pour valider le dispositif, rejouez le lot de production à travers votre API dans l'ordre chronologique. Votre tableau de bord et vos contrôles doivent permettre de voir ce qui s'est passé pendant cette période. Rédigez ensuite `RAPPORT_PRODUCTION.md` (une à deux pages) : ce que vous observez, comment vous l'avez détecté, et ce que vous recommandez.

## Partie 2 – Montée en charge

Le service va être étendu à vingt ministères. On attend :

- **Trafic soutenu :** 400 requêtes par seconde en continu sur `/predict`.
- **Pics :** jusqu'à 800 requêtes par seconde pendant 5 minutes, par exemple au moment de la rentrée scolaire.
- **Rescoring nocturne :** chaque nuit, l'historique complet (environ 2 millions d'avis, généré par `charge/generer_historique.py`) doit être rescoré avec le modèle en vigueur.

La plateforme cible est un serveur unique de 4 vCPU et 8 Go de RAM. Il héberge l'API, le monitoring et le traitement nocturne.

Objectifs :

- **Latence :** p95 inférieur à 150 ms et moins de 0,5 % d'erreurs au trafic soutenu.
- **Pics :** le service ne tombe pas. Une dégradation contrôlée est acceptable si vous l'expliquez.
- **Rescoring :** terminé en moins de 20 minutes, sans dégrader l'API pendant ce temps.
- **Monitoring :** le dispositif de la partie 1 reste juste et complet quand le service tourne sur plusieurs processus ou plusieurs instances.

Ce qui est attendu :

1. **Test de charge :** un scénario de charge reproductible (Locust, k6 ou équivalent) couvrant le trafic soutenu et le pic.
2. **Mesure initiale :** les performances de votre service de la partie 1, avant toute optimisation, et l'identification du goulot d'étranglement.
3. **Optimisation :** les modifications apportées et les mesures obtenues après chacune d'elles.
4. **Rescoring :** une implémentation du rescoring nocturne qui respecte la contrainte de temps et la cohabitation avec l'API.
5. **`CAPACITE.md` :** les résultats chiffrés, les limites du dispositif et, au-delà de ce serveur, ce que vous feriez pour passer à cinq fois ce trafic.

Les mesures doivent pouvoir être reproduites. Indiquez la machine sur laquelle vous les avez faites, et comment vous avez simulé la cible de 4 vCPU si votre machine est différente (limites de ressources Docker, par exemple).

## Signalement des anomalies

Le matériel fourni n'a pas été audité. Si vous constatez quoi que ce soit qui vous semble problématique, dans le code, les données ou la démarche, signalez-le dans `ANOMALIES.md` : ce que vous avez constaté, comment vous l'avez constaté, l'impact et ce que vous avez fait. Cette partie compte autant que le reste.

## Livrables

Un dépôt Git (lien GitHub ou archive) contenant :

- **Le code et la configuration** des parties 1 et 2.
- **`ANOMALIES.md`** : les problèmes identifiés dans le matériel fourni.
- **`RAPPORT_PRODUCTION.md`** : l'analyse de la période de production.
- **`CAPACITE.md`** : les résultats de la montée en charge.
- **`DECISIONS.md`** : une page, rédigée par vous, sur les choix faits, les options écartées et pourquoi.

## Ce sur quoi vous serez évalué

- **Le fonctionnement :** le service démarre, répond et se mesure comme annoncé.
- **La rigueur :** le regard critique sur le matériel fourni et la qualité des données.
- **L'honnêteté des chiffres :** des résultats reproductibles, y compris quand ils sont moins bons qu'espéré.
- **La maîtrise :** votre capacité à expliquer, défendre et modifier votre travail en entretien.

Un rendu partiel, bien justifié, vaut mieux qu'un rendu complet que vous ne maîtrisez pas. Si vous manquez de temps, indiquez ce que vous auriez fait ensuite.

## Déroulement et informations pratiques

- **Date limite :** mercredi 16 décembre 2026 à 23 h 59. Le travail est calibré pour environ 10 heures : 6 pour la partie 1 et 4 pour la partie 2.
- **Rendu :** envoyez le lien du dépôt ou de l'archive avec le formulaire indiqué dans le courriel d'envoi, avant la date limite.
- **Questions :** vous pouvez poser vos questions à contact@datalab.gouv.tg. Les réponses d'intérêt général sont partagées avec tous les candidats.
- **IA interdite :** l'utilisation de l'intelligence artificielle (ChatGPT, Gemini, Copilot, Claude, etc.) est strictement interdite pour ce test. Tout rendu ne respectant pas cette règle pourra être écarté.
- **Environnement :** si vous n'avez pas de compte GitHub, fournissez le workflow sans l'exécuter et indiquez comment vous l'avez vérifié. Si vous ne pouvez pas utiliser Docker, prévenez-nous dès réception.
- **Restitution :** un entretien de 20 minutes en partage d'écran, dont la date vous sera communiquée, comprenant une démonstration, des questions sur votre code, une modification en direct, le diagnostic d'une panne et un échange sur un scénario d'incident.

Bon courage.
