"""Tests isolés du contrat, du prétraitement et de l'artefact livré."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from house_prices.data import FEATURES, TARGET, read_competition, read_houses
from house_prices.features import AmesFeatures
from house_prices.model import fit_estimator, score_prices, split_data, training_rows
from house_prices.predict import load_model, predict_frame

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sample():
    # Ces cas techniques ne servent qu'aux tests de contrat.
    from house_prices.data import NUMERIC

    data = {name: [1, 2, 3, 4] if name in NUMERIC else ["TA"] * 4 for name in FEATURES}
    data.update(
        Id=[10, 20, 30, 40],
        LotFrontage=[50.0, 70.0, 80.0, np.nan],
        Neighborhood=["A", "A", "B", "B"],
        SalePrice=[90000, 120000, 130000, 200000],
        MasVnrType=["None"] * 4,
    )
    return pd.DataFrame(data)


def test_schema(sample, tmp_path):
    path = tmp_path / "train.csv"
    sample.to_csv(path, index=False)
    clean = read_houses(path, training=True)
    assert clean.MasVnrType.iloc[0] == "None"
    with pytest.raises(ValueError, match="SalePrice"):
        read_houses(path)
    sample.drop(columns="GarageCars").to_csv(path, index=False)
    with pytest.raises(ValueError, match="GarageCars"):
        read_houses(path, training=True)


@pytest.mark.parametrize(
    "col,value",
    [("Id", 10), ("Id", np.nan), ("SalePrice", 0), ("SalePrice", np.nan), ("LotArea", "surface")],
)
def test_bad_data(sample, tmp_path, col, value):
    sample[col] = sample[col].astype(object)
    sample.loc[1, col] = value
    path = tmp_path / "bad.csv"
    sample.to_csv(path, index=False)
    with pytest.raises(ValueError, match=col):
        read_houses(path, training=True)


def test_no_contamination_between_sources(sample, tmp_path):
    sample.to_csv(tmp_path / "train.csv", index=False)
    sample.drop(columns=TARGET).to_csv(tmp_path / "test.csv", index=False)
    with pytest.raises(ValueError, match="communs"):
        read_competition(tmp_path)
    sample.drop(columns=TARGET).assign(Id=[5, 6, 7, 8]).to_csv(tmp_path / "test.csv", index=False)
    sample[["Id", TARGET]].to_csv(tmp_path / "sample_submission.csv", index=False)
    with pytest.raises(ValueError, match="soumission"):
        read_competition(tmp_path)


def test_frontage_uses_training_only(sample):
    prep = AmesFeatures().fit(sample[FEATURES])
    batch = sample[FEATURES].copy()
    batch["Neighborhood"] = ["A", "B", "unknown", "A"]
    batch["LotFrontage"] = [np.nan, np.nan, np.nan, 999.0]
    transformed = prep.transform(batch)
    assert transformed.LotFrontage.tolist() == [60, 80, 70, 999]
    assert batch.LotFrontage.isna().sum() == 3


def test_outlier_rule_applies_after_split(sample):
    train, validation = split_data(sample)
    assert not set(train.Id).intersection(validation.Id)
    changed = train.assign(GrLivArea=4100)
    assert training_rows(changed).empty
    assert len(validation) == 1


def test_prediction_keeps_order_and_has_no_target(sample):
    model = fit_estimator(Ridge(), sample)
    frame = sample.drop(columns=TARGET).iloc[::-1].assign(Neighborhood="Unseen")
    result = predict_frame(model, frame)
    assert result.Id.tolist() == [40, 30, 20, 10]
    assert result.SalePrice.gt(0).all()
    assert list(model.feature_names_in_) == FEATURES
    assert not {"Id", TARGET}.intersection(model.feature_names_in_)
    assert predict_frame(model, frame.iloc[:1]).SalePrice.iloc[0] == result.SalePrice.iloc[0]


def test_invalid_estimate():
    with pytest.raises(ValueError, match="invalides"):
        score_prices([1.0, 2.0], np.array([0.0, 1.0]))


def test_integrity_checked_before_deserialization(tmp_path):
    path = tmp_path / "fake.joblib"
    path.write_bytes(b"invalid")
    path.with_suffix(".json").write_text(json.dumps({"sha256": "incorrect"}))
    with pytest.raises(ValueError, match="Empreinte"):
        load_model(path)


def test_distributed_model_and_report(sample):
    model = load_model(ROOT / "models" / "house_prices.joblib")
    metrics = json.loads(
        (ROOT / "reports" / "metrics" / "evaluation.json").read_text(encoding="utf-8")
    )
    assert metrics["development_rows"] + metrics["validation_rows"] == metrics["train_rows"]
    assert len(metrics["cross_validation"]) == 6
    assert all(len(row["folds"]) == 5 for row in metrics["cross_validation"])
    assert (
        metrics["selected"] == min(metrics["cross_validation"], key=lambda r: r["rmse_log"])["name"]
    )
    assert np.isfinite(predict_frame(model, sample).SalePrice).all()


@pytest.mark.skipif(
    not (ROOT / "data" / "raw" / "train.csv").exists(), reason="Données Kaggle absentes"
)
def test_real_batch_and_single_row(tmp_path):
    train, test = read_competition(ROOT / "data" / "raw")
    assert len(train) == 1460 and len(test) == 1459
    model = load_model(ROOT / "models" / "house_prices.joblib")
    prices = predict_frame(model, test)
    assert prices.Id.equals(test.Id)
    assert list(prices) == ["Id", "SalePrice"]
    one = tmp_path / "one.csv"
    test.iloc[[0]].to_csv(one, index=False)
    assert predict_frame(model, read_houses(one)).SalePrice.iloc[0] == prices.SalePrice.iloc[0]
    if (ROOT / "outputs" / "submission.csv").exists():
        pd.testing.assert_frame_equal(prices, pd.read_csv(ROOT / "outputs" / "submission.csv"))
