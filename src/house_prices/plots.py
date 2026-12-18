"""Figures publiques du rapport. Aucune adresse ni aucun identifiant individuel."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance

from .data import FEATURES, TARGET
from .model import split_data

INK = "#143044"
TEAL = "#087E78"
ORANGE = "#D06837"
BLUE = "#447793"
GRAY = "#536B7D"
PAPER = "#F7F8F4"


def canvas(title, subtitle, ncols=1, nrows=1):
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 7.5), squeeze=False, facecolor=PAPER)
    fig.text(0.07, 0.947, "HOUSE PRICES     /     AMES, IOWA", color=TEAL, weight="bold", size=10)
    fig.text(0.07, 0.877, title, color=INK, weight="bold", size=22)
    fig.text(0.07, 0.827, subtitle, color=GRAY, size=12)
    fig.subplots_adjust(left=0.08, right=0.955, top=0.74, bottom=0.13, hspace=0.64, wspace=0.25)
    for ax in axes.flat:
        ax.set_facecolor(PAPER)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#D9E2E3", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=GRAY, length=0, pad=6, labelsize=10)
        ax.xaxis.label.set_color(GRAY)
        ax.yaxis.label.set_color(GRAY)
    return fig, list(axes.flat)


def save(fig, folder, name, footer):
    fig.text(0.07, 0.035, footer, fontsize=9, color=GRAY)
    fig.savefig(folder / f"{name}.png", dpi=120, facecolor=PAPER)
    if name == "dashboard":
        fig.savefig(folder / "dashboard-thumb.png", dpi=56, facecolor=PAPER)
    plt.close(fig)


def dashboard(frame, folder):
    fig, axes = canvas(
        "Le marché immobilier d’Ames",
        "Ventes observées de 2006 à 2010  •  Prix en milliers de dollars",
        2,
        2,
    )
    fig.subplots_adjust(wspace=0.18)
    prices = frame[TARGET] / 1000
    groups = frame.groupby("OverallQual")[TARGET].median() / 1000
    axes[0].bar(groups.index, groups, color=TEAL)
    axes[0].set_xticks(groups.index)
    axes[0].set_title(
        "Prix médian par note de qualité", loc="left", color=INK, weight="bold", pad=10
    )
    axes[1].scatter(frame.GrLivArea, prices, s=10, c=BLUE, alpha=0.46, edgecolors="none")
    axes[1].set_title(
        "Prix et surface habitable en pi²", loc="left", color=INK, weight="bold", pad=10
    )
    ages = (frame.YrSold - frame.YearBuilt).clip(lower=0)
    axes[2].scatter(ages, prices, c=BLUE, alpha=0.46, s=10, edgecolors="none")
    axes[2].set_title("Prix et âge du bien en années", loc="left", color=INK, weight="bold", pad=10)
    cars = frame.groupby("GarageCars")[TARGET].median() / 1000
    axes[3].bar(cars.index, cars, color=TEAL, width=0.7)
    axes[3].set_xticks(cars.index)
    axes[3].set_title(
        "Prix médian par capacité du garage", loc="left", color=INK, weight="bold", pad=10
    )
    save(
        fig,
        folder,
        "dashboard",
        f"{len(frame):,} ventes".replace(",", " ")
        + "  •  Source : Kaggle, House Prices  •  Associations descriptives, sans interprétation causale.",
    )


def distribution(frame, folder):
    fig, (left, right) = canvas(
        "La distribution des prix de vente",
        "La transformation logarithmique réduit le poids des prix extrêmes dans la mesure d’erreur.",
        2,
    )
    for ax, values, label, color in [
        (left, frame[TARGET] / 1000, "Prix en milliers de dollars", BLUE),
        (right, np.log(frame[TARGET]), "Logarithme naturel du prix en dollars", TEAL),
    ]:
        ax.hist(values, bins=30, color=color, edgecolor=PAPER)
        ax.axvline(values.median(), color=ORANGE, linestyle="--", lw=2)
        ax.set_xlabel(label, labelpad=10)
        ax.set_title(
            f"Asymétrie de {values.skew():.2f}".replace(".", ","),
            color=INK,
            loc="left",
            pad=10,
            weight="bold",
        )
    left.set_ylabel("Nombre de ventes")
    save(fig, folder, "distribution", "Le trait orange indique la médiane de chaque distribution.")


def comparison(report, folder):
    scores = report["cross_validation"]
    fig, (ax,) = canvas(
        "Six modèles de régression comparés",
        "RMSE logarithmique moyenne sur cinq plis  •  Une valeur plus faible indique une meilleure précision.",
    )
    fig.subplots_adjust(left=0.20)
    ax.grid(False)

    def label(v):
        return f"{v:.4f}".replace(".", ",")

    values = [r["rmse_log"] for r in scores]
    names = [r["name"] for r in scores]
    bars = ax.barh(names, values, color=[TEAL] + [BLUE] * (len(values) - 1), height=0.6)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[label(v) for v in values], color=INK, padding=9, weight="bold")
    ax.set_xlim(0, max(values) * 1.15)
    ax.set_xticks([])
    save(
        fig,
        folder,
        "comparaison_modeles",
        f"Sélection sur {report['development_rows']} ventes  •  La réserve de validation reste à l’écart du classement.",
    )


def validation(frame, report, folder):
    fig, (left, right) = canvas(
        "Estimations et erreurs sur la réserve",
        f"{report['selected']}  •  {len(frame)} ventes écartées de l’entraînement  •  Montants en milliers de dollars",
        2,
    )
    actual, predicted = frame.actual / 1000, frame.predicted / 1000
    bound = max(actual.max(), predicted.max()) * 1.04
    left.scatter(actual, predicted, color=TEAL, alpha=0.7, s=23, edgecolors="none")
    left.plot([0, bound], [0, bound], color=ORANGE, ls="--")
    left.set(xlabel="Prix de vente observé", ylabel="Prix estimé", xlim=(0, bound), ylim=(0, bound))
    right.scatter(predicted, actual - predicted, color=BLUE, alpha=0.7, s=23, edgecolors="none")
    right.axhline(0, color=ORANGE, ls="--")
    right.set(xlabel="Prix estimé", ylabel="Prix observé moins prix estimé")
    for ax, label in [(left, "Prix observé et estimation"), (right, "Écart de prédiction")]:
        ax.set_title(label, loc="left", pad=12, color=INK, weight="bold")
    save(
        fig,
        folder,
        "prediction_vs_reel",
        "À droite, un point au-dessus du trait orange correspond à une sous-estimation.",
    )


def importance(train, model, folder):
    _, reserve = split_data(train)
    # La permutation agit sur les colonnes brutes, avant toutes les variables dérivées.
    scores = permutation_importance(
        model,
        reserve[FEATURES],
        reserve[TARGET],
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    idx = np.argsort(scores.importances_mean)[-10:]
    fig, (ax,) = canvas(
        "Quelles variables influencent les estimations ?",
        "Hausse moyenne de l’erreur absolue après permutation d’une variable, en dollars.",
    )
    fig.subplots_adjust(left=0.19)
    ax.grid(False)
    bars = ax.barh(
        [FEATURES[i] for i in idx], scores.importances_mean[idx], color=TEAL, height=0.56
    )
    ax.bar_label(
        bars,
        labels=[f"{v:,.0f}".replace(",", " ") for v in scores.importances_mean[idx]],
        padding=6,
        color=INK,
    )
    ax.set_xlim(0, scores.importances_mean[idx].max() * 1.14)
    ax.set_xticks([])
    save(
        fig,
        folder,
        "importance_variables",
        "Cinq permutations par variable sur la réserve  •  Les variables corrélées peuvent se partager l’importance.",
    )


def make_figures(train, comparisons, report, validation_model, folder):
    dashboard(train, folder)
    distribution(train, folder)
    comparison(report, folder)
    validation(comparisons, report, folder)
    importance(train, validation_model, folder)
