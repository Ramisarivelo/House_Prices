"""Sauvegarde contrôlée et prédiction sur les colonnes brutes d'Ames."""

import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import FEATURES, TARGET


def predict_frame(model, frame):
    prices = np.asarray(model.predict(frame[FEATURES]), dtype=float)
    if len(prices) != len(frame) or not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Le modèle doit produire exactement un prix positif et fini par ligne.")
    return pd.DataFrame({"Id": frame.Id.to_numpy(), TARGET: prices.round(2)})


def load_model(path: Path):
    """Charger uniquement un fichier de confiance. Le manifeste sert au contrôle d'intégrité."""
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["sha256"] != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Empreinte du modèle différente de celle du manifeste.")
    if metadata["features"] != FEATURES:
        raise ValueError("Le schéma du modèle est incompatible avec cette version.")
    return joblib.load(path)
