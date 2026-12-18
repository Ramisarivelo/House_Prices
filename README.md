# House Prices · Estimer le prix de vente d’une maison à Ames

**Sur les 292 ventes réservées à la validation, XGBoost réduit l’erreur absolue moyenne de 59 568 à 14 293 USD** par rapport à une estimation constante au prix médian. L’étude porte sur des ventes de 2006 à 2010 à Ames, dans l’Iowa.

[Notebook CRISP-DM](notebooks/projet_house_prices.ipynb) · [Données et schéma](data/README.md) · [Résultats détaillés](reports/metrics/evaluation.json) · [Modèle entraîné](models/house_prices.joblib)

![Prix selon la qualité, la surface, l’âge et la capacité du garage](reports/figures/dashboard.png)

## Ce que mesure l’expérience

À partir de 79 caractéristiques, le modèle estime le prix de vente en dollars. Le quartier, la surface habitable, la qualité du bâtiment et les équipements décrivent le bien. La date et les conditions de la vente font également partie du jeu de données. Leur disponibilité doit être vérifiée pour toute estimation effectuée avant la transaction.

Les 1 460 ventes étiquetées servent à l’étude. Les 1 459 maisons du fichier de test Kaggle ne disposent d’aucun prix observé dans ce dépôt. Les métriques ci-dessous proviennent de la validation locale.

| Mesure sur 292 ventes | Médiane du jeu d’apprentissage | XGBoost |
|---|---:|---:|
| Erreur absolue moyenne (MAE) | 59 568 USD | **14 293 USD** |
| Erreur quadratique moyenne, racine (RMSE) | 88 667 USD | **24 478 USD** |
| Erreur absolue relative moyenne (MAPE) | 35,97 % | **8,35 %** |
| RMSE sur le logarithme naturel du prix | 0,4323 | **0,1220** |
| R² sur les prix en dollars | −0,0250 | **0,9219** |
| R² sur les logarithmes | −0,0014 | **0,9203** |

La baisse de MAE atteint **76,0 %** par rapport à cette référence simple. La moitié des écarts absolus restent inférieurs à 8 757 USD. Le dixième le plus difficile commence vers 29 426 USD d’erreur. Sur les 24 ventes d’au moins 300 000 USD, le modèle sous-estime les prix de 23 539 USD en moyenne. Cette dernière mesure décrit un petit sous-groupe.

![Prix réels et estimés, puis résidus sur les 292 ventes réservées](reports/figures/prediction_vs_reel.png)

## Reproduire le projet

Utiliser **Python 3.13**. Les versions des bibliothèques de calcul sont fixées dans [pyproject.toml](pyproject.toml). Les commandes suivantes s’exécutent depuis la racine du dépôt, dans l’invite de commandes Windows.

```bat
git clone https://github.com/Ramisarivelo/House_Prices.git
cd House_Prices
py -3.13 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -e ".[dev]"
python -m pytest -q
```

Sous macOS ou Linux, utiliser `python3.13 -m venv .venv` puis `source .venv/bin/activate`. Les tests sans les fichiers Kaggle restent exécutables. Le contrôle de prédiction sur les données réelles se lance lorsque les deux CSV sont présents.

### Estimer un nouveau lot

Le [modèle](models/house_prices.joblib) inclut le prétraitement et la conversion du logarithme en dollars. Son [manifeste](models/house_prices.json) répertorie les variables attendues, l’environnement d’entraînement et l’empreinte SHA-256. Charger uniquement un artefact Joblib de confiance. L’empreinte détecte les incohérences entre le fichier et son manifeste.

Placer un CSV avec `Id` et les 79 variables dans `data/raw/`. Voir [les instructions de téléchargement et le contrat des colonnes](data/README.md).

```bat
house-prices predict --input data/raw/test.csv --output outputs/predictions.csv
```

Le fichier de sortie conserve l’ordre des lignes. Il contient un identifiant et un prix positif en dollars par maison, arrondi au centime. Le même calcul fonctionne pour une seule ligne.

### Réentraîner et examiner les résultats

Après téléchargement de [House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), placer `train.csv` et `test.csv` dans `data/raw/`. Si `sample_submission.csv` est présent, le programme vérifie aussi l’ordre des identifiants.

```bat
house-prices train
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

L’entraînement régénère le modèle, son manifeste, les graphiques, les métriques et deux fichiers locaux. `outputs/validation.csv` permet d’examiner les erreurs sur la réserve. `outputs/submission.csv` contient les 1 459 estimations au format Kaggle. Aucune soumission en ligne n’est effectuée.

Pour parcourir le [notebook](notebooks/projet_house_prices.ipynb), ouvrir le fichier avec le noyau de l’environnement virtuel ou installer JupyterLab.

```bat
python -m pip install -e ".[dev,notebook]"
jupyter lab notebooks/projet_house_prices.ipynb
```

## Comment le modèle est sélectionné

1. **Contrôler les entrées.** Vérifier les colonnes, les prix positifs, l’unicité des identifiants et la séparation des deux CSV. `Id` sert uniquement au rapprochement des sorties.
2. **Réserver 20 % des ventes.** Le découpage aléatoire, avec une graine de 42, conserve 1 168 ventes pour la comparaison et 292 pour la validation. Les données de test Kaggle restent à part.
3. **Préparer chaque pli.** Les façades manquantes utilisent les médianes par quartier apprises dans le pli d’entraînement. Le dictionnaire distingue les équipements absents des valeurs inconnues. Les qualités sont ordonnées, les catégories nominales sont encodées par indicateurs, puis le calcul inclut les surfaces cumulées, l’âge et les équipements. Deux grandes maisons vendues à un prix atypiquement bas sont écartées des ajustements selon la règle historique `GrLivArea > 4000` et `SalePrice < 300000`. Les lignes évaluées ne sont jamais filtrées sur leur prix.
4. **Comparer six configurations fixes.** Les cinq plis sont identiques pour tous les candidats. La plus faible moyenne des RMSE logarithmiques détermine le choix. Les réglages sont définis dans [model.py](src/house_prices/model.py).
5. **Évaluer puis réentraîner.** Le modèle choisi est évalué sur les 292 ventes réservées. La version livrée est ensuite ajustée sur les 1 458 ventes admissibles. Le programme recharge le fichier Joblib et vérifie la parité des estimations avant d’écrire la soumission.

| Modèle | RMSE logarithmique moyenne | Écart-type entre plis |
|---|---:|---:|
| XGBoost | 0,1240 | 0,0215 |
| Gradient Boosting | 0,1309 | 0,0214 |
| Random Forest | 0,1436 | 0,0170 |
| Lasso | 0,1465 | 0,0374 |
| Ridge | 0,1510 | 0,0341 |
| Régression linéaire | 0,1562 | 0,0333 |

[Distribution des prix](reports/figures/distribution.png) · [Comparaison graphique](reports/figures/comparaison_modeles.png) · [Influence des variables par permutation](reports/figures/importance_variables.png)

## Organisation du dépôt

```text
House_Prices/
├── data/
│   ├── README.md                  Guide de téléchargement et contrat des entrées
│   └── raw/                       Fichiers Kaggle locaux
├── notebooks/
│   └── projet_house_prices.ipynb  Étude CRISP-DM et reproduction
├── src/house_prices/
│   ├── cli.py                     Commandes train et predict
│   ├── data.py                    Schéma, lecture et contrôles
│   ├── features.py                Prétraitement et variables dérivées
│   ├── model.py                   Comparaison et évaluation
│   ├── train.py                   Réentraînement et sauvegarde
│   ├── predict.py                 Chargement et inférence
│   └── plots.py                   Figures du rapport
├── models/                        Pipeline Joblib et manifeste JSON
├── reports/
│   ├── figures/                   Graphiques et miniature
│   └── metrics/                   Mesures de validation et résultats par pli
├── outputs/                       Estimations individuelles locales
├── tests/                         Tests du pipeline et de l’artefact
└── pyproject.toml                 Dépendances, commandes et outils de qualité
```

## Limites et réutilisation

La validation aléatoire décrit un marché historique local. Les ventes avaient déjà été explorées dans une première version du projet. Le protocole actuel sépare les étapes d’apprentissage et de validation, mais il ne constitue pas une évaluation prospective sur un nouveau marché. Les scores ne garantissent donc ni la précision sur les prix actuels ni celle d’un bien particulier. Pour étudier ce cas, il faudrait réserver une période ultérieure, contrôler la disponibilité des variables au jour de l’estimation et mesurer les erreurs par tranche de prix.

Les fichiers bruts de la compétition, les archives de travail et les sorties individuelles sont exclus de Git. Le dépôt présente un projet d’étude en science des données.
