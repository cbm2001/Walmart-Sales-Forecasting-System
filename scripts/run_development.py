"""Expanded-sample feature ablation and separated residual-interval evaluation."""
import json
import argparse
from pathlib import Path
import pandas as pd
from retail_planning.data import load_sales
from retail_planning.backtest import backtest
from retail_planning.learned import recursive_forecast
from retail_planning.context import load_context, origin_context
from retail_planning.reporting import segmented_metrics, apply_revenue_score
from retail_planning.weighting import load_weight_prices, revenue_weights
from retail_planning.uncertainty import intervals

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-prices", action="store_true", help="Recompute only price variants after a price-feature correction")
    args = parser.parse_args()
    raw = ROOT / "data/raw"
    destination = ROOT / "artifacts/expanded"
    data = load_sales(raw, sample_per_group=10, seed=42)
    cutoff = sorted(data.date.unique())[-28]
    data = data[data.date < cutoff].copy()
    calendar, prices = load_context(raw, data)
    existing = None
    if args.refresh_prices:
        existing = pd.read_csv(destination / "backtest.csv", parse_dates=["date", "origin"],
            dtype={c: "category" for c in ["id", "store_id", "item_id", "model"]})
        baseline = existing[existing.model == "seasonal_naive"]
    else:
        baseline = backtest(data, folds=6, fold_stride_days=56)
    templates = baseline[baseline.model == "seasonal_naive"]
    frames, metadata = [baseline], []
    variants = [("ridge", "ridge", False, False), ("poisson_boosting", "poisson_boosting", False, False),
                ("boost_events", "poisson_boosting", True, False),
                ("boost_price", "poisson_boosting", False, True),
                ("boost_events_price", "poisson_boosting", True, True)]
    if args.refresh_prices:
        frames = [existing[~existing.model.isin(["boost_price", "boost_events_price"])]]
        previous = json.loads((destination / "metadata.json").read_text())
        metadata = [m for m in previous["experiments"] if m["variant"] not in ["boost_price", "boost_events_price"]]
        variants = [v for v in variants if v[3]]
    for fold, template in templates.groupby("fold"):
        history = data[data.date <= template.origin.iloc[0]]
        for name, family, events, price in variants:
            print(f"Window {fold}: {name}", flush=True)
            external = origin_context(history, 28, calendar, prices, events, price) if events or price else None
            predicted, meta = recursive_forecast(history, model_name=family, external=external)
            meta.pop("coefficients", None)
            metadata.append(dict(meta, variant=name, fold=int(fold)))
            result = template.drop(columns="prediction").merge(predicted, on=["id", "date"], validate="one_to_one")
            result["model"] = name
            frames.append(result)
    predictions = pd.concat(frames, ignore_index=True)
    weight_calendar, weight_prices = load_weight_prices(raw, data, predictions)
    weights = revenue_weights(data, predictions, weight_calendar, weight_prices)
    tables = segmented_metrics(predictions, data)
    apply_revenue_score(tables, weights)
    bands, interval_scores = intervals(predictions, data)
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    predictions.to_csv(destination / "backtest.csv", index=False)
    bands.to_csv(destination / "intervals.csv", index=False)
    interval_scores.to_csv(destination / "interval_metrics.csv", index=False)
    weights.to_csv(destination / "revenue_weights.csv", index=False)
    data.to_csv(destination / "history.csv", index=False)
    info = {"series": int(data.id.nunique()), "seed": 42, "reserved_holdout_start": str(cutoff)[:10],
            "calibration_folds": [1, 2, 3], "interval_evaluation_folds": [4, 5, 6], "experiments": metadata,
            "interval_method": "Pooled scaled absolute residuals by model/horizon week; empirical coverage, no time-series exchangeability guarantee",
            "assumptions": "Calendar events/SNAP schedules known; prices lagged at least seven days to use completed weeks, future features frozen at origin. Item hashing for >255 product levels may collide."}
    (destination / "metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(tables["metrics_overall"].sort_values("revenue_weighted_rmsse").to_string(index=False), flush=True)
    print(interval_scores.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
