"""Fixed-origin multi-step baselines; held-out observations never feed predictions."""
import numpy as np
import pandas as pd

BASELINES = ("seasonal_naive", "weekday_mean", "mean_28", "zero", "croston_sba")


def croston_sba(values: np.ndarray, alpha: float = 0.1) -> float:
    """Smooth positive sale sizes and inter-arrival intervals, then apply SBA correction.

    Initialize at the first positive sale; its interval includes preceding zeros.
    Fixed alpha is specified before evaluation, not chosen on scored windows.
    """
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    positions = np.flatnonzero(values > 0)
    if not len(positions):
        return 0.0
    previous = int(positions[0])
    size, interval = float(values[previous]), float(previous + 1)
    for position in positions[1:]:
        size += alpha * (float(values[position]) - size)
        interval += alpha * (int(position) - previous - interval)
        previous = int(position)
    return (1 - alpha / 2) * size / interval


def forecast(history: pd.Series, horizon: int, model: str) -> np.ndarray:
    values = history.to_numpy(dtype=float)
    if horizon < 1 or len(values) < 28:
        raise ValueError("Need a positive horizon and at least 28 training days")
    if model == "seasonal_naive":
        return np.resize(values[-7:], horizon)
    if model == "weekday_mean":
        # Last four observations for each weekday, aligned to the first forecast day.
        return np.resize(values[-28:].reshape(4, 7).mean(axis=0), horizon)
    if model == "mean_28":
        return np.full(horizon, values[-28:].mean())
    if model == "zero":
        return np.zeros(horizon)
    if model == "croston_sba":
        return np.full(horizon, croston_sba(values))
    raise ValueError(f"Unknown model: {model}")


def backtest(data: pd.DataFrame, horizon: int = 28, folds: int = 3,
             fold_stride_days: int | None = None) -> pd.DataFrame:
    dates = np.sort(data.date.unique())
    stride = horizon if fold_stride_days is None else fold_stride_days
    if stride < horizon:
        raise ValueError("Fold stride must be at least the forecast horizon")
    if horizon < 1 or folds < 1 or len(dates) < horizon + stride * (folds - 1) + 28:
        raise ValueError("Need positive horizon/folds and 28 training days before the earliest fold")
    pieces = []
    for fold in range(folds):
        stop = len(dates) - stride * (folds - fold - 1)
        start = stop - horizon
        test_dates = dates[start:stop]
        for series_id, group in data.groupby("id", sort=False):
            group = group.sort_values("date")
            train = group.loc[group.date < test_dates[0], "units"]
            actual = group[group.date.isin(test_dates)]
            if len(actual) != horizon:
                raise ValueError(f"Incomplete evaluation window for {series_id}")
            for model in BASELINES:
                result = actual[["id", "store_id", "item_id", "date", "units"]].copy()
                result["prediction"] = forecast(train, horizon, model)
                result["model"] = model
                result["fold"] = fold + 1
                result["origin"] = pd.Timestamp(dates[start - 1])
                pieces.append(result)
    return pd.concat(pieces, ignore_index=True)


def metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    results = []
    for (model, fold), group in predictions.groupby(["model", "fold"]):
        absolute_error = (group.units - group.prediction).abs()
        denominator = group.units.sum()
        results.append({"model": model, "fold": int(fold), "mae_units": float(absolute_error.mean()),
                        "wape": float(absolute_error.sum() / denominator) if denominator else None})
    return pd.DataFrame(results)
