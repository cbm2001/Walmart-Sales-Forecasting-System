"""Forecast-origin revenue weights; no within-horizon observations are used."""
from pathlib import Path
import numpy as np
import pandas as pd


def load_weight_prices(folder: Path, history: pd.DataFrame, predictions: pd.DataFrame,
                       lookback: int = 28) -> tuple[pd.DataFrame, pd.DataFrame]:
    calendar = pd.read_csv(folder / "calendar.csv", usecols=["date", "wm_yr_wk"])
    calendar["date"] = pd.to_datetime(calendar.date)
    if calendar.date.isna().any() or calendar.date.duplicated().any():
        raise ValueError("Price calendar dates must be non-null and unique")
    dates = set()
    for origin in predictions.origin.unique():
        dates.update(pd.date_range(pd.Timestamp(origin) - pd.Timedelta(days=lookback - 1), origin))
    calendar = calendar[calendar.date.isin(dates)]
    pairs = history[["store_id", "item_id"]].drop_duplicates()
    needed_weeks = set(calendar.wm_yr_wk)
    selected = []
    for chunk in pd.read_csv(folder / "sell_prices.csv", chunksize=200_000):
        chunk = chunk[chunk.wm_yr_wk.isin(needed_weeks)]
        selected.append(chunk.merge(pairs, on=["store_id", "item_id"], validate="many_to_one"))
    prices = pd.concat(selected, ignore_index=True)
    if prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).any():
        raise ValueError("Duplicate price keys in weight windows")
    if prices.sell_price.isna().any() or not np.isfinite(prices.sell_price).all() or (prices.sell_price <= 0).any():
        raise ValueError("Weight-window prices must be finite and positive")
    return calendar, prices


def revenue_weights(history: pd.DataFrame, predictions: pd.DataFrame,
                    calendar: pd.DataFrame, prices: pd.DataFrame,
                    lookback: int = 28) -> pd.DataFrame:
    if lookback < 1:
        raise ValueError("Weight lookback must be positive")
    output = []
    for fold, template in predictions.groupby("fold"):
        origins = template.origin.unique()
        if len(origins) != 1:
            raise ValueError("Each fold must have a single forecast origin")
        origin = pd.Timestamp(origins[0])
        start = origin - pd.Timedelta(days=lookback - 1)
        ids = template.id.unique()
        past = history[(history.date >= start) & (history.date <= origin) & history.id.isin(ids)].copy()
        if past.duplicated(["id", "date"]).any() or len(past) != len(ids) * lookback:
            raise ValueError("Each series must have a complete weight lookback window")
        past = past.merge(calendar[["date", "wm_yr_wk"]], on="date", how="left", validate="many_to_one")
        if past.wm_yr_wk.isna().any():
            raise ValueError("Weight-window dates missing from calendar")
        past = past.merge(prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]],
            on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one")
        if past.loc[past.units > 0, "sell_price"].isna().any():
            raise ValueError("Positive weight-window sales missing price")
        present_prices = past.sell_price.dropna().to_numpy(dtype=float)
        if not np.isfinite(present_prices).all() or (present_prices <= 0).any():
            raise ValueError("Historical selling prices must be finite and positive")
        # Missing prices on zero-sales days do not imply missing revenue.
        past["revenue"] = past.units * past.sell_price.fillna(0)
        weights = past.groupby("id").agg(recent_units=("units", "sum"), recent_revenue=("revenue", "sum")).reset_index()
        total = float(weights.recent_revenue.sum())
        weights["revenue_weight"] = weights.recent_revenue / total if total > 0 else 0.0
        weights["fold"] = fold
        weights["origin"] = origin
        weights["weight_window_start"] = start
        weights["weight_window_end"] = origin
        output.append(weights)
    return pd.concat(output, ignore_index=True)
