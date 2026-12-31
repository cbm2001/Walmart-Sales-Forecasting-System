import argparse
import json
import platform
import numpy as np
import sklearn
import pandas as pd
from pathlib import Path
from .data import load_sales, make_demo
from .backtest import backtest, metrics
from .reporting import segmented_metrics, apply_revenue_score
from .model_catalog import MODEL_GUIDE
from .weighting import load_weight_prices, revenue_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="Retail planning baseline pipeline")
    parser.add_argument("command", choices=["demo", "validate", "backtest", "audit"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/m5"))
    parser.add_argument("--limit", type=int, default=200, help="First N series; development subset, not a representative sample")
    parser.add_argument("--horizon", type=int, default=28)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--holdout-days", type=int, default=28, help="Reserve the latest days; never score these in development backtests")
    parser.add_argument("--sample-per-group", type=int, help="Sample N products per store/department instead of taking the first N series")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learned-model", action="store_true", help="Compare global Ridge and Poisson boosting models with the baselines")
    parser.add_argument("--train-days", type=int, default=365)
    parser.add_argument("--fold-stride-days", type=int, help="Spacing between forecast windows; defaults to the horizon")
    args = parser.parse_args()
    if args.command == "audit":
        from .audit import audit
        print(json.dumps(audit(args.data_dir, args.output_dir / "audit", args.holdout_days), indent=2))
        return
    if args.command == "demo":
        args.data_dir = Path("data/demo")
        args.output_dir = Path("artifacts/demo")
        make_demo(args.data_dir)
    data = load_sales(args.data_dir, args.limit, args.sample_per_group, args.seed)
    provenance = {"source": "synthetic_demo" if args.command == "demo" else "user_supplied_m5",
                  "series": int(data.id.nunique()), "rows": len(data),
                  "date_min": str(data.date.min().date()), "date_max": str(data.date.max().date()),
                  "scope": (f"Seeded sample: {args.sample_per_group} products per store/department; subset totals only"
                            if args.sample_per_group else "First N input series only; all reported totals refer to this subset"),
                  "sample_per_group": args.sample_per_group, "seed": args.seed,
                  "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
                  "horizon": args.horizon, "folds": args.folds, "holdout_days": args.holdout_days,
                  "fold_stride_days": args.fold_stride_days or args.horizon,
                  "evaluation_policy": "revenue_rmsse_v1", "weight_lookback_days": 28,
                  "weight_basis": "past 28-day units times historical selling price; revenue importance, not profit"}
    print(json.dumps(provenance, indent=2))
    if args.command == "validate":
        return
    dates = sorted(data.date.unique())
    if args.holdout_days < 1 or len(dates) <= args.holdout_days:
        raise ValueError("holdout-days must be positive and shorter than the history")
    holdout_start = dates[-args.holdout_days]
    development = data[data.date < holdout_start].copy()
    provenance["reserved_holdout_start"] = str(holdout_start)[:10]
    predictions = backtest(development, args.horizon, args.folds, args.fold_stride_days)
    if args.learned_model:
        from .learned import learned_backtest
        learned, experiment = learned_backtest(development, predictions, args.train_days)
        predictions = pd.concat([predictions, learned], ignore_index=True)
        provenance["learned_model_experiments"] = experiment
    calendar, prices = load_weight_prices(args.data_dir, development, predictions)
    weights = revenue_weights(development, predictions, calendar, prices)
    tables = segmented_metrics(predictions, development)
    apply_revenue_score(tables, weights)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coefficients = []
    for experiment in provenance.get("learned_model_experiments", []):
        for row in experiment.pop("coefficients", []):
            coefficients.append(dict(row, fold=experiment["fold"], origin=experiment["origin"]))
    if coefficients:
        pd.DataFrame(coefficients).to_csv(args.output_dir / "ridge_coefficients.csv", index=False)
    else:
        (args.output_dir / "ridge_coefficients.csv").unlink(missing_ok=True)
    provenance["models"] = {name: MODEL_GUIDE[name] for name in sorted(predictions.model.unique())}
    predictions.to_csv(args.output_dir / "backtest.csv", index=False)
    development.to_csv(args.output_dir / "history.csv", index=False)
    scores = metrics(predictions)
    scores.to_csv(args.output_dir / "metrics.csv", index=False)
    weights.to_csv(args.output_dir / "revenue_weights.csv", index=False)
    for name, table in tables.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    (args.output_dir / "metadata.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    columns = ["model", "revenue_weighted_rmsse", "bias_fraction", "wape", "weekly_mae_units", "horizon_total_mae_units"]
    print(tables["metrics_overall"][columns].sort_values("revenue_weighted_rmsse").to_string(index=False))
    print(f"Artifacts: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
