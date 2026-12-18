"""Contrat des CSV Kaggle et contrôle des identifiants avant apprentissage."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "SalePrice"
NUMERIC = [
    "MSSubClass",
    "LotFrontage",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    "MoSold",
    "YrSold",
]
CATEGORICAL = [
    "MSZoning",
    "Street",
    "Alley",
    "LotShape",
    "LandContour",
    "Utilities",
    "LotConfig",
    "LandSlope",
    "Neighborhood",
    "Condition1",
    "Condition2",
    "BldgType",
    "HouseStyle",
    "RoofStyle",
    "RoofMatl",
    "Exterior1st",
    "Exterior2nd",
    "MasVnrType",
    "ExterQual",
    "ExterCond",
    "Foundation",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "Heating",
    "HeatingQC",
    "CentralAir",
    "Electrical",
    "KitchenQual",
    "Functional",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PavedDrive",
    "PoolQC",
    "Fence",
    "MiscFeature",
    "SaleType",
    "SaleCondition",
]
FEATURES = NUMERIC + CATEGORICAL


def read_houses(path: Path, *, training: bool = False) -> pd.DataFrame:
    """Conserve la modalité 'None' de MasVnrType. Seuls NA et le vide sont manquants."""
    frame = pd.read_csv(path, keep_default_na=False, na_values=["", "NA"])
    if frame.empty:
        raise ValueError(f"{path.name} est vide.")
    required = {"Id", *FEATURES}
    if training:
        required.add(TARGET)
    if missing := required.difference(frame.columns):
        raise ValueError(f"{path.name} — colonnes manquantes : {sorted(missing)}")
    if unexpected := set(frame.columns).difference(required):
        raise ValueError(f"{path.name} — colonnes inattendues : {sorted(unexpected)}")
    for column in ["Id", *NUMERIC, *([TARGET] if training else [])]:
        try:
            values = pd.to_numeric(frame[column], errors="raise")
        except ValueError as exc:
            raise ValueError(f"{column} contient une valeur non numérique.") from exc
        if np.isinf(values).any():
            raise ValueError(f"{column} contient une valeur infinie.")
        frame[column] = values
    ids = frame["Id"]
    if ids.isna().any() or ids.duplicated().any() or (ids % 1 != 0).any():
        raise ValueError("Chaque Id doit être entier, renseigné et unique.")
    if training and (frame[TARGET].isna().any() or (frame[TARGET] <= 0).any()):
        raise ValueError("SalePrice doit être renseigné et strictement positif.")
    return frame


def read_competition(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = read_houses(folder / "train.csv", training=True)
    test = read_houses(folder / "test.csv")
    if set(train.Id).intersection(test.Id):
        raise ValueError("Des Id sont communs à train et test.")
    sample_path = folder / "sample_submission.csv"
    if sample_path.is_file():
        sample = pd.read_csv(sample_path)
        if list(sample.columns) != ["Id", TARGET] or not sample.Id.equals(test.Id):
            raise ValueError("Le modèle de soumission ne correspond pas aux Id du test.")
    return train, test
