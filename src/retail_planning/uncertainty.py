"""Historical scaled residual intervals, with calibration and scoring windows separated."""
import math
import numpy as np
import pandas as pd


def intervals(predictions, history, calibration_folds=(1, 2, 3), levels=(0.8, 0.95)):
    data = predictions.copy()
    data["week"] = ((data.date - data.origin).dt.days - 1) // 7 + 1
    scales = []
    for fold, group in data.groupby("fold"):
        origin = group.origin.iloc[0]
        recent = history[(history.date <= origin) & (history.date > origin - pd.Timedelta(days=28))]
        for series_id, mean in recent.groupby("id", observed=True).units.mean().items():
            scales.append({"fold": fold, "id": series_id, "interval_scale": max(float(mean), 1.0)})
    data = data.merge(pd.DataFrame(scales), on=["id", "fold"], validate="many_to_one")
    if "period_days" in data:
        data["interval_scale"] *= data.period_days
    calibration = data[data.fold.isin(calibration_folds)].copy()
    evaluation = data[~data.fold.isin(calibration_folds)].copy()
    if calibration.empty or evaluation.empty or calibration.date.max() > evaluation.origin.min():
        raise ValueError("Calibration must finish before every evaluation forecast origin")
    calibration["error"] = (calibration.units - calibration.prediction).abs() / calibration.interval_scale
    output = []
    for (model, week), group in calibration.groupby(["model", "week"], observed=True):
        target = evaluation[(evaluation.model == model) & (evaluation.week == week)]
        for level in levels:
            order = min(math.ceil((len(group) + 1) * level), len(group))
            radius = float(np.sort(group.error.to_numpy())[order - 1])
            result = target.copy()
            result["level"] = level
            result["lower"] = np.maximum(0, result.prediction - radius * result.interval_scale)
            result["upper"] = result.prediction + radius * result.interval_scale
            result["calibration_end"] = calibration.date.max()
            output.append(result)
    bounded = pd.concat(output, ignore_index=True)
    bounded["covered"] = (bounded.units >= bounded.lower) & (bounded.units <= bounded.upper)
    bounded["width"] = bounded.upper - bounded.lower
    bounded["interval_score"] = bounded.width + 2 / (1 - bounded.level) * (
        np.maximum(bounded.lower - bounded.units, 0) + np.maximum(bounded.units - bounded.upper, 0))
    scores = bounded.groupby(["model", "level"], observed=True).agg(coverage=("covered", "mean"),
        mean_width=("width", "mean"), mean_interval_score=("interval_score", "mean"), observations=("units", "size")).reset_index()
    return bounded, scores


def rolling_intervals(predictions, history, evaluation_folds=(4, 5, 6), levels=(0.8, 0.95)):
    """At each origin, calibrate using only forecast windows already completed."""
    frames = []
    for fold in evaluation_folds:
        subset = predictions[predictions.fold <= fold]
        prior = tuple(sorted(subset.loc[subset.fold < fold, "fold"].unique()))
        bounded, _ = intervals(subset, history, calibration_folds=prior, levels=levels)
        frames.append(bounded)
    bounded = pd.concat(frames, ignore_index=True)
    scores = bounded.groupby(["model", "level"], observed=True).agg(coverage=("covered", "mean"),
        mean_width=("width", "mean"), mean_interval_score=("interval_score", "mean"), observations=("units", "size")).reset_index()
    return bounded, scores
