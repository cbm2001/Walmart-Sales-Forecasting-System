import numpy as np
import pandas as pd
import pytest
from retail_planning.data import make_demo, load_sales
from retail_planning.backtest import BASELINES, backtest, forecast, metrics, croston_sba


def test_multistep_weekday_alignment():
    values = pd.Series(np.tile(np.arange(7), 8))
    for model in ["seasonal_naive", "weekday_mean"]:
        np.testing.assert_array_equal(forecast(values, 28, model), np.tile(np.arange(7), 4))


def test_future_targets_do_not_change_forecasts(tmp_path):
    make_demo(tmp_path)
    data = load_sales(tmp_path, 2)
    original = backtest(data, horizon=28, folds=1)
    changed = data.copy()
    changed.loc[changed.date >= data.date.max() - pd.Timedelta(days=27), "units"] += 10000
    rerun = backtest(changed, horizon=28, folds=1)
    np.testing.assert_array_equal(original.prediction, rerun.prediction)
    assert not original.units.equals(rerun.units)


def test_fold_origins_and_disjoint_windows(tmp_path):
    make_demo(tmp_path)
    result = backtest(load_sales(tmp_path, 2))
    assert (result.date > result.origin).all()
    assert not result.duplicated(["id", "model", "date"]).any()
    assert len(result) == 2 * len(BASELINES) * 3 * 28


def test_reject_missing_calendar_mapping(tmp_path):
    make_demo(tmp_path)
    path = tmp_path / "calendar.csv"
    pd.read_csv(path).iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing from calendar"):
        load_sales(tmp_path)


def test_reject_negative_sales(tmp_path):
    make_demo(tmp_path)
    path = tmp_path / "sales_train_validation.csv"
    wide = pd.read_csv(path)
    wide.loc[0, "d_1"] = -1
    wide.to_csv(path, index=False)
    with pytest.raises(ValueError, match="nonnegative"):
        load_sales(tmp_path)


def test_zero_sales_wape_is_undefined():
    frame = pd.DataFrame({"model": ["x"], "fold": [1], "units": [0], "prediction": [2]})
    score = metrics(frame).iloc[0]
    assert score.mae_units == 2
    assert pd.isna(score.wape)


@pytest.mark.parametrize("learned", [False, True])
def test_cli_reserves_final_holdout(tmp_path, monkeypatch, learned):
    import json
    from retail_planning.__main__ import main
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["retail_planning", "demo"] + (["--learned-model"] if learned else []))
    main()
    folder = tmp_path / "artifacts" / "demo"
    metadata = json.loads((folder / "metadata.json").read_text())
    holdout_start = pd.Timestamp(metadata["reserved_holdout_start"])
    for filename in ["history.csv", "backtest.csv"]:
        exported = pd.read_csv(folder / filename, parse_dates=["date"])
        assert exported.date.max() < holdout_start
    assert metadata["holdout_days"] == 28
    expected_models = set(BASELINES) | ({"ridge", "poisson_boosting"} if learned else set())
    assert set(metadata["models"]) == expected_models
    assert (folder / "ridge_coefficients.csv").exists() == learned
    scores = pd.read_csv(folder / "metrics_overall.csv")
    assert scores.revenue_weighted_rmsse.notna().all()
    assert scores.minimum_valid_weight_coverage.eq(1).all()
    weights = pd.read_csv(folder / "revenue_weights.csv", parse_dates=["weight_window_end"])
    assert (weights.weight_window_end < holdout_start).all()


def test_stratified_sample_is_repeatable_and_covers_groups(tmp_path):
    make_demo(tmp_path)
    first = load_sales(tmp_path, sample_per_group=2, seed=42)
    repeated = load_sales(tmp_path, sample_per_group=2, seed=42)
    pd.testing.assert_frame_equal(first, repeated)
    counts = first.drop_duplicates("id").groupby(["store_id", "dept_id"]).size()
    assert len(counts) == 3
    assert counts.eq(2).all()


def test_average_and_zero_forecasts_are_fixed_at_origin():
    values = pd.Series(np.arange(56, dtype=float))
    np.testing.assert_array_equal(forecast(values, 28, "zero"), np.zeros(28))
    np.testing.assert_allclose(forecast(values, 28, "mean_28"), np.full(28, np.arange(28, 56).mean()))


def test_croston_sba_hand_calculated_and_no_event_cases():
    assert croston_sba(np.zeros(40)) == 0
    # First sale size=4, interval=3; next sale size=2 after another 3 days.
    assert croston_sba(np.array([0, 0, 4, 0, 0, 2])) == pytest.approx(0.95 * 3.8 / 3)
    assert croston_sba(np.array([0, 0, 4, 0, 0, 2, 0, 0])) == pytest.approx(0.95 * 3.8 / 3)


def test_spaced_windows_are_nonoverlapping_and_use_requested_stride(tmp_path):
    make_demo(tmp_path)
    result = backtest(load_sales(tmp_path, 2), folds=3, fold_stride_days=56)
    origins = result.groupby("fold").origin.first()
    assert origins.diff().dropna().eq(pd.Timedelta(days=56)).all()
    assert not result.duplicated(["model", "id", "date"]).any()
    with pytest.raises(ValueError, match="at least"):
        backtest(load_sales(tmp_path, 2), fold_stride_days=7)
