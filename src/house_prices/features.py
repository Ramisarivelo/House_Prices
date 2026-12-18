"""Transformations apprises indépendamment dans chaque pli de validation."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from .data import FEATURES, NUMERIC

QUALITY = [
    "ExterQual",
    "ExterCond",
    "BsmtQual",
    "BsmtCond",
    "HeatingQC",
    "KitchenQual",
    "FireplaceQu",
    "GarageQual",
    "GarageCond",
    "PoolQC",
]
ORDERS = {
    **{col: ["Po", "Fa", "TA", "Gd", "Ex"] for col in QUALITY},
    "BsmtExposure": ["No", "Mn", "Av", "Gd"],
    "BsmtFinType1": ["Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "BsmtFinType2": ["Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "GarageFinish": ["Unf", "RFn", "Fin"],
}
ABSENT = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
]
ZERO = [
    "GarageYrBlt",
    "GarageArea",
    "GarageCars",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
]


class AmesFeatures(TransformerMixin, BaseEstimator):
    """Apprend les façades médianes, puis ajoute les variables immobilières."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        self.n_features_in_ = len(FEATURES)
        self.frontages_ = X.groupby("Neighborhood")["LotFrontage"].median()
        self.default_frontage_ = X["LotFrontage"].median()
        return self

    def transform(self, X):
        check_is_fitted(self, "frontages_")
        df = X.loc[:, FEATURES].copy()
        df["LotFrontage"] = df.LotFrontage.fillna(df.Neighborhood.map(self.frontages_)).fillna(
            self.default_frontage_
        )
        df[ZERO] = df[ZERO].fillna(0)
        for column in ABSENT:
            df[column] = df[column].astype(object).fillna("Absent")
        for column, levels in ORDERS.items():
            # Les codes inconnus restent manquants et suivent l'imputation du pli.
            mapping = {"Absent": 0, **dict(zip(levels, range(1, len(levels) + 1)))}
            df[column] = df[column].map(mapping)

        df["TotalSF"] = df.TotalBsmtSF + df["1stFlrSF"] + df["2ndFlrSF"]
        df["HouseAge"] = (df.YrSold - df.YearBuilt).clip(lower=0)
        df["RemodAge"] = (df.YrSold - df.YearRemodAdd).clip(lower=0)
        df["TotalBath"] = df.FullBath + df.BsmtFullBath + 0.5 * (df.HalfBath + df.BsmtHalfBath)
        df["TotalPorchSF"] = df.OpenPorchSF + df.EnclosedPorch + df["3SsnPorch"] + df.ScreenPorch
        for name, col in {
            "Pool": "PoolArea",
            "Garage": "GarageArea",
            "2ndFloor": "2ndFlrSF",
            "Bsmt": "TotalBsmtSF",
            "Fireplace": "Fireplaces",
        }.items():
            df["Has" + name] = (df[col] > 0).astype(int)
        # Type du logement, même si le code est numérique. Stabilise aussi les lots
        # d'une seule ligne où pandas peut inférer un type numérique pour une colonne vide.
        df["MSSubClass"] = df.MSSubClass.astype("Int64").astype("string").astype(object)
        for col in set(FEATURES) - (set(NUMERIC) | set(ORDERS)) | {"MSSubClass"}:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
        return df


def preprocessing() -> Pipeline:
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [
            (
                "numeric",
                SimpleImputer(strategy="median", keep_empty_features=True),
                make_column_selector(dtype_include=np.number),
            ),
            ("category", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", AmesFeatures()), ("columns", columns)])
