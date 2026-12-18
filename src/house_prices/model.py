"""Sélection sur cinq plis internes, puis estimation sur la réserve intacte."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from .data import FEATURES, TARGET
from .features import preprocessing

SEED = 42


def candidates():
    """Grille fixée avant l'évaluation. Les modèles linéaires utilisent une échelle commune."""

    def scaled(model):
        return Pipeline([("scale", StandardScaler()), ("regressor", model)])

    return {
        "Linéaire": scaled(LinearRegression()),
        "Ridge": scaled(Ridge(alpha=10)),
        "Lasso": scaled(Lasso(alpha=0.0005, max_iter=50000)),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=2),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
        "XGBoost": XGBRegressor(
            n_estimators=800,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.7,
            colsample_bytree=0.7,
            n_jobs=2,
            random_state=SEED,
        ),
    }


def split_data(train):
    return train_test_split(train, test_size=0.20, random_state=SEED)


def training_rows(frame):
    """La règle historique sur les ventes atypiques ne filtre jamais les évaluations."""
    return frame.loc[~((frame.GrLivArea > 4000) & (frame.SalePrice < 300000))]


def build_estimator(regressor):
    # Toute l'inférence, y compris le retour en USD, est enregistrée dans un même objet.
    return TransformedTargetRegressor(
        regressor=Pipeline([("prepare", preprocessing()), ("model", clone(regressor))]),
        func=np.log,
        inverse_func=np.exp,
    )


def fit_estimator(regressor, frame):
    clean = training_rows(frame)
    with threadpool_limits(limits=1, user_api="blas"):
        return build_estimator(regressor).fit(clean[FEATURES], clean[TARGET])


def compare_models(development, models):
    """Un même prétraitement est ajusté par pli et partagé entre les candidats."""
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {name: [] for name in models}
    with threadpool_limits(limits=1, user_api="blas"):
        for fit_idx, eval_idx in cv.split(development):
            fit = training_rows(development.iloc[fit_idx])
            evaluation = development.iloc[eval_idx]
            prep = preprocessing()
            x_fit = prep.fit_transform(fit[FEATURES])
            x_val = prep.transform(evaluation[FEATURES])
            for name, regressor in models.items():
                model = clone(regressor).fit(x_fit, np.log(fit[TARGET]))
                score = root_mean_squared_error(np.log(evaluation[TARGET]), model.predict(x_val))
                scores[name].append(float(score))
    results = [
        {
            "name": name,
            "rmse_log": float(np.mean(folds)),
            "std_log": float(np.std(folds)),
            "folds": folds,
        }
        for name, folds in scores.items()
    ]
    return sorted(results, key=lambda row: row["rmse_log"])


def score_prices(y, estimated):
    if not np.isfinite(estimated).all() or np.any(estimated <= 0):
        raise ValueError("Prix calculés invalides.")
    return {
        "rmse_log": float(root_mean_squared_error(np.log(y), np.log(estimated))),
        "r2_log": float(r2_score(np.log(y), np.log(estimated))),
        "rmse_usd": float(root_mean_squared_error(y, estimated)),
        "mae_usd": float(mean_absolute_error(y, estimated)),
        "mape_pct": float(100 * mean_absolute_percentage_error(y, estimated)),
        "r2_usd": float(r2_score(y, estimated)),
    }


def evaluate(train):
    development, reserve = split_data(train)
    models = candidates()
    results = compare_models(development, models)
    best = results[0]["name"]
    model = fit_estimator(models[best], development)
    estimated = model.predict(reserve[FEATURES])
    baseline = np.full(len(reserve), training_rows(development)[TARGET].median())
    report = {
        "seed": SEED,
        "development_rows": len(development),
        "development_fit_rows": len(training_rows(development)),
        "validation_rows": len(reserve),
        "eligible_final_rows": len(training_rows(train)),
        "features": len(FEATURES),
        "selected": best,
        "cross_validation": results,
        "validation": score_prices(reserve[TARGET], estimated),
        "median_baseline": score_prices(reserve[TARGET], baseline),
    }
    comparison = pd.DataFrame({"Id": reserve.Id, "actual": reserve[TARGET], "predicted": estimated})
    return report, comparison, model, models[best]
