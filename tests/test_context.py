import numpy as np
import pandas as pd
import pytest
from retail_planning.context import origin_context
from retail_planning.uncertainty import intervals


def test_future_prices_are_not_used():
    dates = pd.date_range("2020-01-01", periods=14)
    history = pd.DataFrame({"id": "x", "store_id": "s", "item_id": "i", "state_id": "CA", "date": dates[:10], "units": 1})
    calendar = pd.DataFrame({"date": dates, "wm_yr_wk": [1] * 7 + [2] * 7})
    prices = pd.DataFrame({"store_id": "s", "item_id": "i", "wm_yr_wk": [1, 2], "sell_price": [2, 999]})
    result = origin_context(history, 4, calendar, prices, price=True)
    prices.loc[1, "sell_price"] = 100000
    pd.testing.assert_frame_equal(result, origin_context(history, 4, calendar, prices, price=True))
    assert result.last_known_price.iloc[10:].eq(2).all()
    assert result.price_missing.iloc[0] == 1


def test_evaluation_targets_cannot_change_interval_limits():
    dates = pd.date_range("2020-01-01", periods=60)
    history = pd.DataFrame({"id": "x", "date": dates, "units": 2})
    predictions = pd.DataFrame({"id": "x", "model": "m", "fold": [1, 2],
        "origin": [dates[29], dates[39]], "date": [dates[30], dates[40]], "units": [3, 3], "prediction": [2, 2]})
    before, _ = intervals(predictions, history, calibration_folds=(1,))
    predictions.loc[predictions.fold == 2, "units"] = 500
    after, _ = intervals(predictions, history, calibration_folds=(1,))
    np.testing.assert_array_equal(before.lower, after.lower)
    np.testing.assert_array_equal(before.upper, after.upper)
    with pytest.raises(ValueError, match="Calibration"):
        intervals(predictions, history, calibration_folds=(2,))
