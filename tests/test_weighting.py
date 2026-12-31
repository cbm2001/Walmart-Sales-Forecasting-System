import numpy as np
import pandas as pd
import pytest
from retail_planning.weighting import revenue_weights
from retail_planning.reporting import apply_revenue_score


def inputs():
    dates = pd.date_range("2020-01-01", periods=4)
    history = pd.DataFrame({"id": ["a"] * 4 + ["b"] * 4,
        "date": list(dates) * 2, "units": [4, 6, 9999, 9999, 2, 3, 9999, 9999],
        "store_id": "store", "item_id": ["a"] * 4 + ["b"] * 4})
    predictions = pd.DataFrame({"id": ["a", "b"], "fold": 1, "origin": dates[1],
                                "date": dates[2], "prediction": 0, "units": 9999})
    calendar = pd.DataFrame({"date": dates, "wm_yr_wk": [1, 1, 2, 2]})
    prices = pd.DataFrame({"store_id": "store", "item_id": ["a", "b", "a", "b"],
                           "wm_yr_wk": [1, 1, 2, 2], "sell_price": [2, 10, 9999, 9999]})
    return history, predictions, calendar, prices


def test_weights_combine_volume_and_selling_price_using_only_past():
    history, predictions, calendar, prices = inputs()
    result = revenue_weights(history, predictions, calendar, prices, lookback=2).set_index("id")
    # a sells more units but b generates more revenue: 10*2 versus 5*10.
    assert result.loc["a", "recent_revenue"] == 20
    assert result.loc["b", "recent_revenue"] == 50
    assert result.loc["a", "revenue_weight"] == pytest.approx(2 / 7)
    assert result.loc["b", "revenue_weight"] == pytest.approx(5 / 7)
    changed = history.copy()
    changed.loc[changed.date > predictions.origin.iloc[0], "units"] = 1_000_000
    prices.loc[prices.wm_yr_wk == 2, "sell_price"] = 1_000_000
    pd.testing.assert_frame_equal(result, revenue_weights(changed, predictions, calendar, prices, lookback=2).set_index("id"))


def test_zero_revenue_is_not_replaced_by_equal_weights():
    history, predictions, calendar, prices = inputs()
    history.loc[history.date <= predictions.origin.iloc[0], "units"] = 0
    result = revenue_weights(history, predictions, calendar, prices, lookback=2)
    assert result.revenue_weight.eq(0).all()


def test_missing_positive_sales_price_and_incomplete_window_fail():
    history, predictions, calendar, prices = inputs()
    with pytest.raises(ValueError, match="missing price"):
        revenue_weights(history, predictions, calendar, prices[prices.item_id != "a"], lookback=2)
    with pytest.raises(ValueError, match="complete weight lookback"):
        revenue_weights(history.iloc[1:], predictions, calendar, prices, lookback=2)


@pytest.mark.parametrize("weights,scales,expected,coverage", [
    ([0.2, 0.8], [0.5, 2.0], 1.7, 1.0),
    ([0.2, 0.8], [0.5, np.nan], np.nan, 0.2),
    ([1.0, 0.0], [0.5, np.nan], 0.5, 1.0),
    ([0.0, 0.0], [0.5, 2.0], np.nan, 0.0),
])
def test_weighted_score_does_not_hide_undefined_weight_mass(weights, scales, expected, coverage):
    tables = {"metrics_by_series_fold": pd.DataFrame({"model": "x", "fold": 1, "id": ["a", "b"], "rmsse": scales}),
              "metrics_overall": pd.DataFrame({"model": ["x"]})}
    weight_frame = pd.DataFrame({"id": ["a", "b"], "fold": 1, "revenue_weight": weights})
    apply_revenue_score(tables, weight_frame)
    row = tables["metrics_overall"].iloc[0]
    if np.isnan(expected):
        assert pd.isna(row.revenue_weighted_rmsse)
    else:
        assert row.revenue_weighted_rmsse == pytest.approx(expected)
    assert row.minimum_valid_weight_coverage == pytest.approx(coverage)
