import pandas as pd
import pytest
from retail_planning.reporting import summary, segmented_metrics, apply_revenue_score


def test_pooled_wape_weights_by_units_not_series_count():
    values = pd.DataFrame({"model": ["a", "a"], "units": [1, 100], "prediction": [2, 90]})
    result = summary(values, ["model"]).iloc[0]
    assert result.wape == pytest.approx(11 / 101)
    assert result.mae_units == 5.5
    assert result.bias_fraction == pytest.approx(-9 / 101)


def test_rmsse_scale_uses_past_active_history_only():
    dates = pd.date_range("2020-01-01", periods=7)
    history = pd.DataFrame({"id": ["a"] * 7, "date": dates, "units": [0, 0, 1, 3, 2, 9000, 9000],
                            "dept_id": "d", "cat_id": "c", "state_id": "s"})
    predictions = pd.DataFrame({"id": ["a", "a"], "fold": [1, 1], "model": ["x", "x"],
        "origin": [dates[4], dates[4]], "date": [dates[5], dates[6]], "units": [3, 1],
        "prediction": [1, 1], "store_id": ["store", "store"]})
    tables = segmented_metrics(predictions, history)
    # Active pre-origin differences are 2 and -1: scale=(4+1)/2=2.5.
    row = tables["metrics_by_series_fold"].iloc[0]
    assert row.training_scale == 2.5
    assert row.rmsse == pytest.approx((2 / 2.5) ** 0.5)


def test_rmsse_constant_training_series_is_undefined():
    dates = pd.date_range("2020-01-01", periods=3)
    history = pd.DataFrame({"id": ["a"] * 3, "date": dates, "units": [1, 1, 1],
                            "dept_id": "d", "cat_id": "c", "state_id": "s"})
    forecast = pd.DataFrame({"id": ["a"], "fold": [1], "model": ["x"], "origin": [dates[1]],
        "date": [dates[2]], "units": [1], "prediction": [0], "store_id": ["store"]})
    result = segmented_metrics(forecast, history)["metrics_overall"].iloc[0]
    assert pd.isna(result.mean_rmsse)
    assert result.valid_rmsse_series_folds == 0


def test_weekly_and_horizon_errors_score_summed_quantities():
    dates = pd.date_range("2020-01-01", periods=4)
    history = pd.DataFrame({"id": ["a", "a"], "date": dates[:2], "units": [1, 2],
                            "dept_id": "d", "cat_id": "c", "state_id": "s"})
    predictions = pd.DataFrame({"id": ["a", "a"], "fold": 1, "model": "x", "origin": dates[1],
        "date": dates[2:], "units": [1, 1], "prediction": [0, 2], "store_id": "store"})
    result = segmented_metrics(predictions, history)
    overall = result["metrics_overall"].iloc[0]
    assert overall.mae_units == 1
    assert overall.weekly_mae_units == 0
    assert overall.horizon_total_mae_units == 0
    assert overall.bias_fraction == 0
    assert "bias_fraction" not in result["metrics_by_department"].columns
