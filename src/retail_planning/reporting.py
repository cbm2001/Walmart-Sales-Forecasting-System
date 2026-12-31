"""Pooled and segmented development metrics, without touching the final holdout."""
import numpy as np
import pandas as pd


def summary(predictions: pd.DataFrame, groups: list[str], include_bias: bool = True) -> pd.DataFrame:
    frame = predictions.copy()
    frame["absolute_error"] = (frame.units - frame.prediction).abs()
    frame["squared_error"] = (frame.units - frame.prediction) ** 2
    result = frame.groupby(groups, dropna=False, observed=True).agg(
        observations=("units", "size"), actual_units=("units", "sum"),
        absolute_error=("absolute_error", "sum"), mae_units=("absolute_error", "mean"),
        predicted_units=("prediction", "sum"), mse_units=("squared_error", "mean")).reset_index()
    result["rmse_units"] = np.sqrt(result.mse_units)
    result["wape"] = result.absolute_error / result.actual_units.replace(0, np.nan)
    if include_bias:
        result["bias_fraction"] = (result.predicted_units - result.actual_units) / result.actual_units.replace(0, np.nan)
    return result


def segmented_metrics(predictions: pd.DataFrame, history: pd.DataFrame) -> dict[str, pd.DataFrame]:
    labels = history[["id", "dept_id", "cat_id", "state_id"]].drop_duplicates("id")
    enriched = predictions.merge(labels, on="id", validate="many_to_one")
    enriched["horizon_week"] = ((enriched.date - enriched.origin).dt.days - 1) // 7 + 1
    tables = {
        "metrics_overall": summary(enriched, ["model"]),
        "metrics_by_store": summary(enriched, ["model", "store_id"], include_bias=False),
        "metrics_by_department": summary(enriched, ["model", "dept_id"], include_bias=False),
        "metrics_by_horizon_week": summary(enriched, ["model", "horizon_week"], include_bias=False),
        "metrics_by_series": summary(enriched, ["model", "id"], include_bias=False),
    }
    scales = []
    histories = {series_id: group.sort_values("date") for series_id, group in history.groupby("id")}
    for (series_id, fold), group in enriched.groupby(["id", "fold"]):
        origin = group.origin.iloc[0]
        past = histories[series_id]
        units = past.loc[past.date <= origin, "units"].to_numpy(dtype=float)
        positive = np.flatnonzero(units > 0)
        active = units[positive[0]:] if len(positive) else np.array([])
        scale = np.square(np.diff(active)).mean() if len(active) > 1 else np.nan
        scales.append({"id": series_id, "fold": fold,
                       "training_scale": float(scale) if scale > 0 else np.nan})
    series_fold = summary(enriched, ["model", "id", "fold"], include_bias=False)
    series_fold = series_fold.merge(pd.DataFrame(scales), on=["id", "fold"], validate="many_to_one")
    series_fold["rmsse"] = np.sqrt(series_fold.mse_units / series_fold.training_scale)
    tables["metrics_by_series_fold"] = series_fold
    scaled = series_fold.groupby("model").agg(
        mean_rmsse=("rmsse", "mean"), valid_rmsse_series_folds=("rmsse", "count")).reset_index()
    tables["metrics_overall"] = tables["metrics_overall"].merge(scaled, on="model", validate="one_to_one")
    for name, keys, prefix in [
        ("metrics_weekly_totals", ["model", "id", "fold", "horizon_week"], "weekly"),
        ("metrics_horizon_totals", ["model", "id", "fold"], "horizon_total")]:
        totals = enriched.groupby(keys).agg(units=("units", "sum"), prediction=("prediction", "sum")).reset_index()
        table = summary(totals, ["model"], include_bias=False)
        tables[name] = table
        selected = table[["model", "mae_units", "rmse_units"]].rename(
            columns={"mae_units": f"{prefix}_mae_units", "rmse_units": f"{prefix}_rmse_units"})
        tables["metrics_overall"] = tables["metrics_overall"].merge(selected, on="model", validate="one_to_one")
    return tables


def apply_revenue_score(tables: dict[str, pd.DataFrame], weights: pd.DataFrame) -> None:
    """Add bottom-level revenue-weighted RMSSE; undefined weight mass is not discarded."""
    if weights.duplicated(["id", "fold"]).any() or weights.revenue_weight.isna().any() or (weights.revenue_weight < 0).any():
        raise ValueError("Weights must be unique, finite and nonnegative")
    if not np.isfinite(weights.revenue_weight).all():
        raise ValueError("Weights must be finite")
    sums = weights.groupby("fold").revenue_weight.sum()
    if not (np.isclose(sums, 1) | np.isclose(sums, 0)).all():
        raise ValueError("Weights must sum to one, or zero for a no-revenue window")
    scored = tables["metrics_by_series_fold"].merge(
        weights[["id", "fold", "revenue_weight"]], on=["id", "fold"], how="left", validate="many_to_one")
    if scored.revenue_weight.isna().any():
        raise ValueError("A scored series lacks a revenue weight")
    windows = []
    for (model, fold), group in scored.groupby(["model", "fold"]):
        valid = group.rmsse.notna() & np.isfinite(group.rmsse)
        coverage = float(group.loc[valid, "revenue_weight"].sum())
        score = float((group.loc[valid, "revenue_weight"] * group.loc[valid, "rmsse"]).sum()) if np.isclose(coverage, 1) else np.nan
        windows.append({"model": model, "fold": fold, "revenue_weighted_rmsse": score,
                        "valid_weight_coverage": coverage})
    by_window = pd.DataFrame(windows)
    aggregate = by_window.groupby("model").agg(
        revenue_weighted_rmsse=("revenue_weighted_rmsse", lambda scores: scores.mean() if scores.notna().all() else np.nan),
        revenue_scored_windows=("revenue_weighted_rmsse", "count"),
        minimum_valid_weight_coverage=("valid_weight_coverage", "min")).reset_index()
    tables["metrics_revenue_by_window"] = by_window
    tables["metrics_overall"] = tables["metrics_overall"].merge(aggregate, on="model", validate="one_to_one")
