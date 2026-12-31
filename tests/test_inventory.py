import numpy as np
import pandas as pd
import pytest
from retail_planning.inventory import Scenario, simulate, safety_buffers
from retail_planning.uncertainty import rolling_intervals


def test_stock_flow_receipt_timing_and_no_negative_inventory():
    scenario = Scenario(lead_days=2, review_days=2, initial_cover_days=0)
    path, result = simulate([1]*6, [1]*6, 1, 10, scenario)
    assert path.loc[0, "ordered"] == 4
    assert path.loc[1, "received"] == 0
    assert path.loc[2, "received"] == 4
    assert result["lost_units"] == 2
    assert (path.ending_stock >= 0).all()
    assert result["initial_stock"] + path.received.sum() == pytest.approx(path.filled.sum() + result["ending_stock"])
    assert result["filled_units"] + result["lost_units"] == 6


def test_orders_cannot_use_current_or_future_demand():
    scenario = Scenario(lead_days=2, review_days=7, initial_cover_days=0)
    first, _ = simulate([1]*14, [2]*14, 1, 5, scenario)
    second, _ = simulate([100]*14, [2]*14, 1, 5, scenario)
    assert first.loc[0, "ordered"] == second.loc[0, "ordered"]
    assert first.loc[0, "ordered"] == 18


def test_holding_and_writeoff_are_not_full_unsold_purchase_loss():
    scenario = Scenario(initial_cover_days=2, margin=0.25, daily_holding_rate=0.01, terminal_writeoff=0.2)
    _, result = simulate([0, 0], [0, 0], 1, 10, scenario)
    assert result["holding_cost"] == pytest.approx(2 * 7.5 * .01 * 2)
    assert result["terminal_writeoff_cost"] == pytest.approx(2 * 7.5 * .2)
    assert result["simulated_loss"] == pytest.approx(3.3)
    assert np.isnan(result["fill_rate"])


def test_pipeline_orders_are_not_duplicated():
    scenario = Scenario(lead_days=3, review_days=1, initial_cover_days=0)
    path, _ = simulate([0]*10, [1]*10, 0, 5, scenario)
    assert path.ordered.iloc[0] == 4
    assert path.ordered.iloc[1] == 0
    assert path.ordered.iloc[2] == 0


def test_rolling_calibration_ignores_later_targets():
    dates = pd.date_range("2020-01-01", periods=100)
    history = pd.DataFrame({"id":"x", "date":dates,"units":2})
    forecasts = pd.DataFrame({"id":"x","model":"m","fold":[1,2,3],
        "origin":[dates[29],dates[49],dates[69]], "date":[dates[30],dates[50],dates[70]],
        "units":[3,4,5],"prediction":2})
    first, _ = rolling_intervals(forecasts, history, evaluation_folds=(2,3))
    forecasts.loc[forecasts.fold == 3,"units"] = 99999
    second, _ = rolling_intervals(forecasts, history, evaluation_folds=(2,3))
    np.testing.assert_array_equal(first.upper, second.upper)
    assert (first.calibration_end <= first.origin).all()
