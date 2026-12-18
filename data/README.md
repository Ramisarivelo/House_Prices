# Données d’entrée

Le projet utilise le jeu de données **House Prices – Advanced Regression Techniques**. Les fichiers d’origine restent en local. Le modèle enregistré s’utilise avec un CSV conforme sans devoir recharger le jeu d’entraînement.

1. Ouvrir [les données de la compétition Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) avec son compte.
2. Consulter les conditions de la compétition puis télécharger et extraire les fichiers.
3. Créer `data/raw/` à la racine du projet et y placer les fichiers ci-dessous, sans renommer les colonnes.

| Fichier | Nécessité | Contenu |
|---|---|---|
| `train.csv` | Entraînement | 1 460 ventes, 79 variables, `Id` et `SalePrice` en USD |
| `test.csv` | Entraînement complet et soumission | 1 459 observations, mêmes variables et identifiant, sans cible |
| `sample_submission.csv` | Facultatif | Contrôle des colonnes et de l’ordre des identifiants |
| `data_description.txt` | Référence | Définition des codes et des unités, dont les surfaces en pieds carrés |

## Contrat de prédiction

Les 79 noms attendus figurent dans [le manifeste](../models/house_prices.json). Le CSV doit contenir en plus la colonne `Id`, avec des entiers uniques et renseignés. L’ordre des colonnes peut varier. Les séparateurs sont la virgule pour les champs et le point pour les décimales. Une cellule vide ou le marqueur `NA` représente une valeur manquante. La chaîne `None` reste une modalité explicite.

Une colonne entièrement absente produit une erreur. Une catégorie nominale inconnue reçoit un vecteur d’indicateurs nuls dans son bloc. Une nouvelle modalité ne bénéficie donc d’aucun apprentissage spécifique. Vérifier la complétude des biens avant d’interpréter leur estimation.

Les sorties individuelles restent dans `outputs/`. Les données transformées sont calculées en mémoire. Aucun export de la matrice des ventes n’est nécessaire pour prédire.
