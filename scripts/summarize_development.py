"""Prepare the expanded experiment for the application and a standalone results report."""
import json
from pathlib import Path
import pandas as pd
from retail_planning.backtest import metrics
from retail_planning.model_catalog import MODEL_GUIDE
from retail_planning.uncertainty import intervals
from retail_planning.documentation import update_section

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "artifacts/expanded"
    predictions = pd.read_csv(folder / "backtest.csv", parse_dates=["date", "origin"],
        dtype={c: "category" for c in ["id", "store_id", "item_id", "model"]})
    history = pd.read_csv(folder / "history.csv", parse_dates=["date"],
        dtype={c: "category" for c in ["id", "store_id", "item_id", "dept_id", "cat_id", "state_id"]})
    metadata = json.loads((folder / "metadata.json").read_text())
    guide = dict(MODEL_GUIDE)
    for name, label in [("boost_events", "Boosting + events"), ("boost_price", "Boosting + lagged prices"),
                         ("boost_events_price", "Boosting + events + lagged prices")]:
        guide[name] = {"label": label, "family": "Tree ensemble",
            "description": "Same boosting settings with the indicated external features. Price features are at least seven days old and frozen for future days; calendar/SNAP schedules are assumed known."}
    metadata.update(source="user_supplied_m5", scope="700-series stratified development sample; subset totals only",
        date_min=str(history.date.min().date()), date_max=str(history.date.max().date()),
        horizon=28, folds=6, holdout_days=28, fold_stride_days=56,
        models={name: guide[name] for name in predictions.model.unique()})
    bands, interval_scores = intervals(predictions, history)
    cutoff = pd.Timestamp(metadata["reserved_holdout_start"])
    assert predictions.date.max() < cutoff
    assert (predictions.date > predictions.origin).all()
    assert set(bands.fold.unique()) == {4, 5, 6}
    assert (bands.calibration_end <= bands.origin).all()
    assert (bands.lower >= 0).all() and (bands.upper >= bands.lower).all()
    bands.to_csv(folder / "intervals.csv", index=False)
    interval_scores.to_csv(folder / "interval_metrics.csv", index=False)
    aggregated_scores = []
    for period in ["weekly", "horizon_total"]:
        grouped = predictions.copy()
        grouped["block"] = ((grouped.date - grouped.origin).dt.days - 1) // 7 if period == "weekly" else 0
        totals = grouped.groupby(["model", "id", "fold", "origin", "block"], observed=True).agg(
            units=("units", "sum"), prediction=("prediction", "sum"), date=("date", "max"),
            period_days=("date", "size")).reset_index()
        total_bands, total_scores = intervals(totals, history)
        total_bands.to_csv(folder / f"intervals_{period}.csv", index=False)
        aggregated_scores.append(total_scores.assign(period=period))
    aggregate_scores = pd.concat(aggregated_scores, ignore_index=True)
    aggregate_scores.to_csv(folder / "interval_metrics_totals.csv", index=False)
    metrics(predictions).to_csv(folder / "metrics.csv", index=False)
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    scores = pd.read_csv(folder / "metrics_overall.csv").sort_values("revenue_weighted_rmsse")
    lines = ["# Expanded sample, feature ablation and uncertainty", "",
        "700 product/store series (10 per store/department), seed 42; six 28-day windows spaced 56 days apart. The final 28-day holdout remains excluded. Model settings and revenue-weighted evaluation policy are unchanged.", "",
        "## Point forecast comparison", "", "| Model | Revenue-weighted RMSSE | Overall Bias | Weekly total MAE |",
        "| --- | ---: | ---: | ---: |"]
    for row in scores.itertuples():
        lines.append(f"| {guide[row.model]['label']} | {row.revenue_weighted_rmsse:.4f} | {row.bias_fraction:+.2%} | {row.weekly_mae_units:.3f} |")
    indexed = scores.set_index("model")
    base_score = indexed.loc["poisson_boosting", "revenue_weighted_rmsse"]
    lines += ["", "The lowest primary score in this expanded sample is "
        f"**{guide[scores.iloc[0].model]['label']}**. This is a development ranking, not a deployment decision.", ""]
    for variant in ["boost_events", "boost_price", "boost_events_price"]:
        change = (base_score - indexed.loc[variant, "revenue_weighted_rmsse"]) / base_score
        lines.append(f"- {guide[variant]['label']}: {change:+.2%} relative primary-score improvement versus basic boosting (negative means worse).")
    lines += ["", "Small score differences do not establish significance. The simple 28-day average remains a useful comparison, especially for bias and aggregate-quantity errors."]
    lines += ["", "## Prediction interval evaluation", "",
        "Interval widths use only residuals from the first three windows (June-November 2015). Coverage and width below use only the later three windows (December 2015-April 2016). Residuals are scaled by pre-origin recent mean sales (floor 1 unit) and pooled by model and horizon week. Intervals are clipped below at zero. These are marginal empirical intervals; dependent time-series/product observations do not support a guaranteed coverage claim or simultaneous 28-day coverage.", "",
        "| Model | Target coverage | Observed coverage | Mean width (units) | Mean interval score |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for row in interval_scores.itertuples():
        lines.append(f"| {guide[row.model]['label']} | {row.level:.0%} | {row.coverage:.2%} | {row.mean_width:.3f} | {row.mean_interval_score:.3f} |")
    lines += ["", "## Intervals for planning totals", "",
        "Weekly and 28-day totals are calibrated directly from summed forecast errors in the earlier windows. Daily interval endpoints are not summed. Full machine-readable scores and bounds are exported for every model.", "",
        "| Model | Period | Target coverage | Observed coverage | Mean width (units) |", "| --- | --- | ---: | ---: | ---: |"]
    for row in aggregate_scores[aggregate_scores.model.isin(["ridge", "mean_28", "boost_events_price"])].itertuples():
        lines.append(f"| {guide[row.model]['label']} | {row.period} | {row.level:.0%} | {row.coverage:.2%} | {row.mean_width:.2f} |")
    lines += ["", "## Scope and assumptions", "",
        "- Events are known-in-advance event-type flags and state SNAP schedules, not causal promotion effects.",
        "- Weekly prices are averages, so price features lag the recorded price by at least seven days, referencing completed weeks. Future prices use the latest such reference available at the origin and remain frozen. No partial-current-week or future-week price average enters the features.",
        "- When there are more than 255 item levels, boosting uses 128 deterministic categorical item buckets. Collisions are possible. All boosting variants in this expanded comparison use the same encoding; earlier 210-series results are not a controlled encoding comparison.",
        "- Point metrics use all six development windows. Interval metrics are strictly later-window scores; they are not final-holdout results. The earlier windows should not be reused as independent interval validation.",
        "- Smaller point error does not establish more reliable intervals or higher profit. Revenue weights do not identify margins or inventory costs.",
        "- Interval width and interval score penalize uninformatively wide bounds; coverage alone is insufficient. Sparse products may have conservative coverage; aggregate results do not establish coverage for each product.", "",
        "Reproduce with `python scripts/run_development.py` and `python scripts/summarize_development.py`, with PYTHONPATH set to src. Machine-readable outputs are under artifacts/expanded."]
    update_section("expanded-development","\n".join(lines))
    print(scores[["model", "revenue_weighted_rmsse", "bias_fraction"]].to_string(index=False))
    print(interval_scores.to_string(index=False))


if __name__ == "__main__":
    main()
