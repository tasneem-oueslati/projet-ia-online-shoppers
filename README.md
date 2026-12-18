# Projet IA — Prédire l'achat d'un visiteur d'un site e-commerce

Projet de machine learning réalisé en Python dans le cadre de ma formation en Business Computing à l'ESSECT (Tunis). Projet individuel.

**Question :** à partir du comportement de navigation d'un visiteur pendant sa session, peut-on prédire s'il va effectuer un achat ? Ce type de modèle sert en marketing pour cibler les visiteurs à fort potentiel (offres, relances).

## Données

*Online Shoppers Purchasing Intention Dataset* (UCI Machine Learning Repository, Sakar et al., 2018) : 12 330 sessions, 17 variables explicatives, 1 variable cible (`Revenue`). Seulement environ 15 % des sessions finissent par un achat (classes déséquilibrées).

Le fichier de données n'est pas inclus dans ce dépôt. Téléchargez-le ici : https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset puis placez `online_shoppers_intention.csv` à côté du notebook.

## Méthode

- Exploration des données (distributions, corrélations, lien entre variables et achat)
- Prétraitement : suppression de 125 doublons, analyse des valeurs aberrantes, séparation train/test stratifiée **avant** toute transformation (pour éviter la fuite d'information), standardisation et encodage one-hot dans un `Pipeline`
- Quatre modèles comparés : régression logistique, KNN, arbre de décision, forêt aléatoire
- Réglage des hyperparamètres par validation croisée (5 plis, `GridSearchCV`) et gestion du déséquilibre (`class_weight='balanced'`)
- Évaluation sur un jeu de test : précision, rappel, F1, AUC-ROC, matrices de confusion, courbes ROC, importance des variables, effet du seuil de décision

## Résultats (jeu de test)

| Modèle | F1 | Remarque |
| --- | --- | --- |
| Forêt aléatoire | 0,681 | Meilleur modèle : AUC 0,929, précision 0,638, rappel 0,730 |
| Arbre de décision | 0,639 | Meilleur rappel (0,861) mais précision plus faible (0,508) |
| Régression logistique | 0,637 | AUC 0,910 |
| KNN | 0,493 | Le moins performant |

L'accuracy seule est trompeuse ici : un modèle qui prédit toujours « pas d'achat » atteint environ 84 %. La variable la plus liée à l'achat est `PageValues`.

## Lancer le projet

```
pip install -r requirements.txt
jupyter notebook Projet_IA.ipynb
```

Le notebook peut aussi être ouvert dans Google Colab.

## Technologies

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.

## Auteure

Tasnim Oueslati — https://www.linkedin.com/in/tasnim-oueslatii/
