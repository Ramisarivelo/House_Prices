"""Exécution de l'expérience, traçabilité et réentraînement final."""

import json
import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

from .data import FEATURES, read_competition
from .model import evaluate, fit_estimator
from .predict import load_model, predict_frame


def write_json(path, content):
    path.write_text(
        json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def train(root: Path):
    raw = root / "data" / "raw"
    train_data, test = read_competition(raw)
    models, reports, outputs = root / "models", root / "reports", root / "outputs"
    for folder in (models, reports / "metrics", reports / "figures", outputs):
        folder.mkdir(parents=True, exist_ok=True)

    report, comparisons, validation_model, winner = evaluate(train_data)
    print(f"Choix en validation croisée : {report['selected']}", flush=True)
    report.update(train_rows=len(train_data), test_rows=len(test))
    final = fit_estimator(winner, train_data)
    path = models / "house_prices.joblib"
    joblib.dump(final, path, compress=3)
    manifest = {
        "model": report["selected"],
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "packages": {
            pkg: version(pkg)
            for pkg in ("joblib", "numpy", "pandas", "scikit-learn", "scipy", "xgboost")
        },
        "target": "SalePrice",
        "output": "USD",
        "target_transform": "log / exp",
        "features": FEATURES,
        "fit_rows": report["eligible_final_rows"],
        "train_sha256": sha256((raw / "train.csv").read_bytes()).hexdigest(),
    }
    write_json(path.with_suffix(".json"), manifest)
    recovered = load_model(path)
    np.testing.assert_allclose(
        final.predict(test[FEATURES]), recovered.predict(test[FEATURES]), rtol=1e-9, atol=1e-6
    )
    submission = predict_frame(recovered, test)
    submission.to_csv(outputs / "submission.csv", index=False, float_format="%.2f")
    comparisons.to_csv(outputs / "validation.csv", index=False)
    write_json(reports / "metrics" / "evaluation.json", report)
    from .plots import make_figures

    make_figures(train_data, comparisons, report, validation_model, reports / "figures")
    print(json.dumps(report["validation"], indent=2))
    print(f"{len(submission)} prédictions. Modèle rechargé et vérifié.")
    return report
