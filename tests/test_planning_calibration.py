import numpy as np
import pandas as pd
from retail_planning.inventory import Scenario, safety_buffers, frozen_prices


def test_inventory_buffers_exclude_future_actuals_and_partial_windows():
    dates=pd.date_range("2020-01-01",periods=100)
    history=pd.DataFrame({"id":"a","date":dates,"units":1})
    forecasts=pd.concat([pd.DataFrame({"id":"a","fold":fold,"origin":dates[start-1],
        "date":dates[start:start+14],"units":2,"prediction":1}) for fold,start in [(1,30),(2,60)]],ignore_index=True)
    origin=dates[65]
    before=safety_buffers(forecasts,history,origin,Scenario(lead_days=2,review_days=3))
    forecasts.loc[forecasts.fold==2,"units"]=1_000_000
    assert before==safety_buffers(forecasts,history,origin,Scenario(lead_days=2,review_days=3))
    assert before


def test_frozen_prices_use_completed_weeks_and_visible_cold_start_fallback():
    dates=pd.date_range("2020-01-01",periods=14)
    calendar=pd.DataFrame({"date":dates,"wm_yr_wk":[1]*7+[2]*7})
    prices=pd.DataFrame({"store_id":"s","item_id":"i","wm_yr_wk":[1,2],"sell_price":[2,9999]})
    labels=pd.DataFrame({"id":["a","b"],"store_id":"s","item_id":["i","new"]})
    result=frozen_prices(calendar,prices,labels,dates[9])
    assert result.loc["a","sell_price"]==2
    assert result.loc["b","sell_price"]==2
    assert bool(result.loc["b","price_imputed"])
    assert not bool(result.loc["a","price_imputed"])
