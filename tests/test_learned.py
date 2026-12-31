import numpy as np
import pandas as pd
import pytest
from retail_planning.data import make_demo, load_sales
from retail_planning.learned import features, recursive_forecast, learned_backtest
from retail_planning.backtest import backtest


def test_features_ignore_current_and_future_values():
    values = np.tile(np.arange(50, dtype=float), (2, 1))
    static = np.zeros((2, 5))
    calendar = np.zeros((50, 5))
    before = features(values, 30, static, calendar)
    values[:, 30:] = 100000
    np.testing.assert_array_equal(before, features(values, 30, static, calendar))


@pytest.mark.parametrize("model_name", ["poisson_boosting", "ridge"])
def test_recursive_forecast_and_no_future_target_leakage(tmp_path, model_name):
    make_demo(tmp_path)
    data = load_sales(tmp_path, 2)
    origin = data.date.max() - pd.Timedelta(days=28)
    history = data[data.date <= origin]
    predicted, metadata = recursive_forecast(history, horizon=28, max_iter=5, model_name=model_name)
    assert len(predicted) == 56
    assert (predicted.date > origin).all()
    assert np.isfinite(predicted.prediction).all()
    assert (predicted.prediction >= 0).all()
    changed = data.copy()
    changed.loc[changed.date > origin, "units"] += 100000
    repeated, _ = recursive_forecast(changed[changed.date <= origin], horizon=28, max_iter=5, model_name=model_name)
    np.testing.assert_array_equal(predicted.prediction, repeated.prediction)
    assert metadata["training_rows"] > 0
    if model_name == "ridge":
        assert metadata["ridge_alpha"] == 1.0
        assert len(metadata["coefficients"]) > 0
        assert any(row["feature"].startswith("store_id=DEMO_STORE") for row in metadata["coefficients"])


def test_boosting_accepts_expanded_product_vocabulary():
    ids = [f"item_{i}" for i in range(260)]
    dates = pd.date_range("2020-01-01", periods=35)
    history = pd.MultiIndex.from_product([ids, dates], names=["id", "date"]).to_frame(index=False)
    history["item_id"] = history.id
    history["store_id"] = "s"
    history["dept_id"] = "d"
    history["cat_id"] = "c"
    history["state_id"] = "CA"
    history["units"] = np.tile(np.arange(35) % 5, len(ids))
    forecast, metadata = recursive_forecast(history, horizon=2, max_iter=2)
    assert len(forecast) == 520
    assert metadata["item_hash_buckets"] == 128
    assert np.isfinite(forecast.prediction).all()
