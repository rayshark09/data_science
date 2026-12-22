# Détection de fraude par carte bancaire : Modélisation Prédictive et Stratégies face au Déséquilibre de Classes avec Random Forest & XGBoost

## 1. Présentation du jeu de données

Ce notebook s'appuie sur le jeu de données **Credit Card Fraud Detection** (ULB Machine Learning Group), qui regroupe **284 807 transactions** effectuées par cartes bancaires en **septembre 2013** sur une période de **deux jours** par des porteurs européens. Vous pouvez le consulter sur https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud.

Le jeu de données présente un **fort déséquilibre de classes** : seules **492 transactions sont frauduleuses**, soit environ **0,172 %** de l'ensemble (`Class = 1`), contre **99,828 %** de transactions légitimes (`Class = 0`). Il contient 31 colonne **`Time`**, **`Amount`**, **`class`** ainsi que **`28`** autres composants **`V1` à `V28`**, issues d'une **ACP** (analyse en composantes principales).
Cette transformation répond à un impératif de **confidentialité et de sécurité** : des informations sensibles (comme des identifiants liés au client, au marchand, à la localisation ou à l'historique de paiement) ne peuvent pas être exposées directement. L'ACP permet ainsi de conserver une représentation numérique exploitable tout en masquant les attributs d'origine et en réduisant la corrélation linéaire entre composantes en contrepartie de cette anonymisation, les variables **`V1` à `V28`** perdent leur interprétation métier directe : on peut observer des écarts statistiques entre fraudes et transactions normales, mais sans savoir quelle variable réelle se cache derrière chaque composante.

Dans ce travail il ne sera donc pas question de faire du pré-trétaitement de données, cependant nous pouvons noter en passant que le passage des variables d'origine (identifiant client, pays, marchand, etc) aux composantes principales (qui ne sont pas obligatoires) peux se faire de la manière suivante (ces techniques ne pas exhaustives, pour en savoir plus voir vous pouvez consulter cette page : https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_7_DeepLearning/SequentialModeling.html) :
1. **Encodage numérique des variables non numériques ou catégorielles** : les attributs textuels ou identifiants (par exemple un pays, une catégorie de marchand ou un identifiant encodé) sont convertis en valeurs numériques (encodage *one-hot*, encodage fréquentiel, *hashing* ou représentations vectorielles / *embeddings*).
2. **Construction d'un vecteur numérique unique par transaction** : les variables numériques continues (montants, fréquences, délais, etc.) et les variables encodées sont mises à l'échelle (centrage et réduction, indispensables pour l'ACP) puis **concaténées** dans un unique vecteur $\mathbf{x}_i \in \mathbb{R}^p$.
3. **Projection sur les axes principaux** : l'ACP calcule les directions orthogonales de **variance maximale** sur cet espace vectoriel et projette chaque transaction sur les 28 premières composantes (`V1` à `V28`).


---


## 2. Objectif du notebook

L'objectif de ce notebook est de construire, comparer et analyser des modèles de classification **Random Forest** et **XGBoost** (qui sont les standards dans le domaine bien que nouvelles techniques basées sur l'apprentissage profond émergent) capables de **détecter les transactions frauduleuses** (**`Class = 1`**) malgré un déséquilibre très marqué en utilisant divers stratégies dont le réchantillonnage et l'apprentissage sensible au coût (cost sensitive learning).

L'évaluation se concentrera volontairement sur deux métriques complémentaires :
* **PR-AUC** (*Area Under the Precision-Recall Curve*) : la métrique principale à privilégier sur ce problème déséquilibré, car elle évalue la capacité du modèle à repérer les fraudes (**`Rappel`**) tout en limitant les fausses alertes (**`Précision`**), sans être artificiellement flattée par l'abondance des transactions légitimes.
* **ROC-AUC** (*Area Under the Receiver Operating Characteristic Curve*) : un indicateur complémentaire pour mesurer la capacité globale du modèle à ordonner les transactions frauduleuses au-dessus des transactions légitimes.

Ce travail explorera également plusieurs leviers face au déséquilibre des classes, **undersampling**, **oversampling** et **cost-sensitive learning**, afin de comprendre leurs effets concrets sur les performances des deux modèles.

---

## 3. Structure du travail

1. **Cadrage du problème et prise en main**
   * Objectif métier, compromis entre fraudes manquées et fausses alertes, et rappel sur les métriques **PR-AUC** et **ROC-AUC**.
2. **Analyse exploratoire des données (EDA)**
   * Vérification de la qualité des données (valeurs manquantes, doublons, types).
   * Analyse du déséquilibre de `Class`, de la dynamique temporelle (`Time`), de la distribution de `Amount` et du comportement des composantes `V1` à `V28`.
3. **Stratégie de validation et prétraitement**
   * Découpage stratifié (et réflexion sur la contrainte temporelle) sans fuite de données (*fit* uniquement sur l'entraînement).
   * Mise à l'échelle ciblée (`Amount`, `Time`) et préparation propre des jeux d'entraînement et de test.
4. **Modèles de référence (*Baseline*)**
   * Entraînement d'une **Random Forest** et d'un **XGBoost** de base.
   * Évaluation comparative via **PR-AUC** et **ROC-AUC** et lecture des courbes.
5. **Stratégies face au déséquilibre de classes**
   * **Undersampling** : réduction de la classe majoritaire, gain de vitesse et perte potentielle d'information.
   * **Oversampling** : augmentation de la classe minoritaire, vigilance face au surapprentissage et au coût de calcul.
   * **Cost-sensitive learning** : pondération des erreurs directement dans l'apprentissage (et lien avec le coût financier lié à `Amount`).
6. **Comparaison des approches et des modèles (Random Forest vs XGBoost)**
   * Synthèse chiffrée des performances (**PR-AUC** et **ROC-AUC**) selon la technique de rééquilibrage / pondération.
   * Analyse des compromis précision / rappel et rôle du seuil de décision.
7. **Limites, et pistes d'amélioration**
   * Limites liées à l'anonymisation ACP, à l'ancienneté des données (septembre 2013) et à l'absence de variables métier explicites.
   * Bilan des approches les plus efficaces et pistes d'évolution (ajustement de seuil, prise en compte explicite du montant `Amount`, réglage fin).


## Principaux resultats
### Tableaux recapitulatifs

|strategie|	XGBoost|	Randon Forest with SMOTE Oversampling|	XGBoost (Class Weighted)|	XGBOOST with ENN Undersampling	|XGBoost (Amount Weighted)|	XGBOOST with SMOTE Oversampling|	Random Forest|	Random Forest with ENN Undersampling|	Random Forest (Class Weighted)|	Random Forest (Amount Weighted)|
|---|---|---|---|---|---|---|---|---|---|---|
|pr_auc_train|	1.000000|	0.982564|	1.000000|	0.982383|	0.999725|	1.000000|	0.987002|	0.975017|	0.979697|	0.980475|
|roc_auc_train|	1.000000|	0.999921|	1.000000|	0.999980|	0.999999|	1.000000|	0.999970|	0.999949|	0.999961|	0.999963|
|precision@100_train|	1.000000|	1.000000|	1.000000|	0.980000|	1.000000|	1.000000|	1.000000|	1.000000|	1.000000|	1.000000|
|pr_auc_cv|	0.869802|	0.865225|	0.863718|	0.863271|	0.862179|	0.860663|	0.858231|	0.848655|	0.837471|	0.830550|
|pr_auc_std_cv|	0.037900|	0.042790|	0.040519|	0.036691|	0.050393|	0.040021|	0.047887|	0.036707|	0.050078|	0.039519|
|roc_auc_cv|	0.965334|	0.970336|	0.971824|	0.964062|	0.967376|	0.978485|	0.971171|	0.974569|	0.968548|	0.968994|
|roc_auc_std_cv|	0.013134|	0.016899|	0.013046|	0.013982|	0.015662|	0.007144|	0.011253|	0.013673|	0.020272|	0.015868|
|precision@100_cv|	0.990000|	0.990000|	0.970000|	0.980000|	0.970000|	0.980000|	0.980000|	0.960000|	0.980000|	0.980000|
|pr_auc_test|	0.745852|	0.773086|	0.759127|	0.751530|	0.773627|	0.751323|	0.775807|	0.769407|	0.779847|	0.760840|
|roc_auc_test|	0.979601|	0.982473|	0.980263|	0.982980|	0.978430|	0.978749|	0.980705|	0.982352|	0.960368|	0.970617|
|precision@100_test|	0.900000|	0.930000|	0.970000|	0.930000|	0.970000|	0.970000|	0.950000|	0.920000|	0.920000|	0.940000|
|duree_s|	18.958218|	495.910547|	21.049247|	635.035998|	19.951951|	33.048043|	404.248613|	1023.423316|	295.785378|	246.355320|


### Principaux Enseignements et Vainqueur
* **Le modèle XGBoost (Amount Weighted)** s'impose comme le **grand vainqueur** de cette étude, suivi de très près par la **Random Forest de base (Baseline)**.
* Pour la forêt aléatoire, l'application de méthodes de rééchantillonnage comme le suréchantillonnage (SMOTE) ou le sous-échantillonnage (ENN) n'a pas apporté d'amélioration significative, dégradant même parfois la précision de test. La version de base (baseline) reste donc la plus adaptée dans cette catégorie.
* À l'inverse, pour le Boosting (XGBoost), l'ajustement du déséquilibre à travers les pondérations (notamment en combinant le poids des classes avec le montant de la transaction) et le rééchantillonnage a toujours accru sa capacité de généralisation sur les données de test.

### Limites Identifiées
* **Hyperparamètres figés :** L'évaluation s'est concentrée sur des configurations fixes (100 estimateurs, profondeur de 10). Une exploration approfondie des hyperparamètres pourrait révéler un potentiel différent pour les techniques de rééchantillonnage.
* **Contrainte temporelle restreinte :** Le jeu de données ne couvrant que 48 heures, l'impact des stratégies de rééchantillonnage est difficile à généraliser sur le long terme.
* **Performance globale :** Aucun des modèles testés n'est parvenu à franchir la barre des 80 % de PR-AUC sur le jeu de test.

### Pistes d'Amélioration Futures
Pour dépasser ces limites et optimiser la détection de fraudes, plusieurs perspectives se dessinent :
1. Procéder à une **recherche systématique d'hyperparamètres (tuning)** guidée uniquement par la validation croisée.
2. Élargir l'exploration à **d'autres techniques de rééchantillonnage**.
3. Opérer une **sélection de variables plus restrictive** en se focalisant sur les composantes les plus discriminantes isolées lors de l'analyse exploratoire (via les tests de Kolmogorov-Smirnov et Cramér-von Mises).
4. Évaluer **d'autres familles d'algorithmes** comme les machines à vecteurs de support (SVM) ou des architectures de Deep Learning (Autoencodeurs).