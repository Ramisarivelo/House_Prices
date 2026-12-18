"""Interface de commande du projet House Prices."""

import argparse
from pathlib import Path

from .data import read_houses
from .predict import load_model, predict_frame


def main():
    parser = argparse.ArgumentParser(description="Estimer les prix de vente à Ames.")
    commands = parser.add_subparsers(dest="action", required=True)
    fit = commands.add_parser("train", help="Comparer six modèles et entraîner le meilleur.")
    fit.add_argument("--root", type=Path, default=Path.cwd())
    predict = commands.add_parser("predict", help="Estimer les prix d'un lot sans réentraîner.")
    predict.add_argument("--model", type=Path, default=Path("models/house_prices.joblib"))
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    args = parser.parse_args()
    try:
        if args.action == "train":
            from .train import train

            train(args.root)
        else:
            if args.output.resolve() in {
                args.input.resolve(),
                args.model.resolve(),
                args.model.with_suffix(".json").resolve(),
            }:
                raise ValueError("Choisissez une sortie différente des fichiers d'entrée.")
            result = predict_frame(load_model(args.model), read_houses(args.input))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(args.output, index=False, float_format="%.2f")
            print(f"{len(result)} prix enregistrés dans {args.output}")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
