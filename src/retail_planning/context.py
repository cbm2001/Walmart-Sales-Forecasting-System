"""Known-calendar context and lagged prices, frozen at the forecast origin."""
import numpy as np
import pandas as pd


def load_context(folder, data):
    calendar = pd.read_csv(folder / "calendar.csv", parse_dates=["date"])
    pairs = data[["store_id", "item_id"]].drop_duplicates()
    prices = []
    for chunk in pd.read_csv(folder / "sell_prices.csv", chunksize=200_000):
        prices.append(chunk.merge(pairs, on=["store_id", "item_id"], validate="many_to_one"))
    return calendar, pd.concat(prices, ignore_index=True)


def origin_context(history, horizon, calendar, prices, events=False, price=False):
    origin = history.date.max()
    dates = pd.date_range(history.date.min(), origin + pd.Timedelta(days=horizon))
    labels = history[["id", "store_id", "item_id", "state_id"]].drop_duplicates("id")
    grid = labels.merge(pd.DataFrame({"date": dates}), how="cross")
    calendar_columns = ["date", "wm_yr_wk"]
    if events:
        calendar_columns += ["event_type_1", "event_type_2", "snap_CA", "snap_TX", "snap_WI"]
    grid = grid.merge(calendar[calendar_columns], on="date", how="left", validate="many_to_one")
    result = grid[["id", "date"]].copy()
    if events:
        types = grid[["event_type_1", "event_type_2"]].fillna("")
        for kind in ["Cultural", "National", "Religious", "Sporting"]:
            result[f"event_{kind.lower()}"] = types.eq(kind).any(axis=1).astype(float)
        result["snap"] = 0.0
        for state in ["CA", "TX", "WI"]:
            mask = grid.state_id == state
            result.loc[mask, "snap"] = grid.loc[mask, f"snap_{state}"].astype(float)
    if price:
        # Future price rows are excluded before joining, including any future week.
        past = grid[grid.date <= origin].merge(prices, on=["store_id", "item_id", "wm_yr_wk"],
                                              how="left", validate="many_to_one")
        past = past.sort_values(["id", "date"])
        past["known_price"] = past.groupby("id").sell_price.ffill()
        # Weekly prices are averages: use a value at least seven days old so
        # the referenced reporting week is complete before the target day.
        past["lagged_price"] = past.groupby("id").known_price.shift(7)
        joined = result[["id", "date"]].merge(past[["id", "date", "lagged_price"]], on=["id", "date"], how="left")
        final_prices = past[past.date <= origin - pd.Timedelta(days=7)].groupby("id").known_price.last()
        future = joined.date > origin
        joined.loc[future, "lagged_price"] = joined.loc[future, "id"].map(final_prices)
        result["price_missing"] = joined.lagged_price.isna().astype(float)
        result["last_known_price"] = joined.lagged_price.fillna(0).to_numpy()
    return result
