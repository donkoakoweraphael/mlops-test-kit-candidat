En explorant puis en executant le code pour la première fois, certains problèmes sont survenus :
- La version numpy du requirements.txt était incompatible avec la version de pandas. Nous avons donc retirer la version fixe de numpy précisé pour qu'il se resolve et s'installe automatiquement.
- Le chemin vers le model a du etre modifié pour pointer vers l'emplacement réel du fichier model.joblib

En analysant le notebook, nous avons remarqué que
- Le tfidf appliquait son fit_transform sur tous l'ensemble de données ce qui causerait une fuite de donnéees du jeu de test
- Le prototype n'utilisasait pas un pipeline pour les prétraitements et l'entrainement du modèle ce qui ferait qu'à chaque fois que l'on voudrais utilisilser le modèle, il faudrait appliquer manuellement les transformations
