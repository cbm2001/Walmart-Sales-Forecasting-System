"""Sequential calibration comparison and explicit inventory scenarios, no final holdout."""
import json
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import pandas as pd
from retail_planning.uncertainty import intervals, rolling_intervals
from retail_planning.context import load_context
from retail_planning.inventory import Scenario, simulate, safety_buffers, frozen_prices
from retail_planning.documentation import update_section

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["mean_28", "ridge", "boost_events_price"]


def main():
    source, output = ROOT / "artifacts/expanded", ROOT / "artifacts/planning"
    output.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(source / "backtest.csv", parse_dates=["date","origin"],
        dtype={c:"category" for c in ["id","model","item_id","store_id"]})
    predictions = predictions[predictions.model.isin(MODELS)].copy()
    history = pd.read_csv(source / "history.csv",parse_dates=["date"],
        dtype={c:"category" for c in ["id","item_id","store_id","dept_id","cat_id","state_id"]})
    cutoff = pd.Timestamp(json.loads((source / "metadata.json").read_text())["reserved_holdout_start"])
    assert predictions.date.max() < cutoff and history.date.max() < cutoff
    calibration_tables = []
    for period in ["daily","weekly","horizon_total"]:
        frame = predictions.copy()
        if period != "daily":
            frame["block"] = ((frame.date-frame.origin).dt.days-1)//7 if period=="weekly" else 0
            frame = frame.groupby(["model","id","fold","origin","block"],observed=True).agg(
                units=("units","sum"),prediction=("prediction","sum"),date=("date","max"),period_days=("date","size")).reset_index()
        for method in ["fixed","rolling"]:
            print(f"Intervals: {period} / {method}",flush=True)
            bands, scores = intervals(frame,history) if method=="fixed" else rolling_intervals(frame,history)
            assert (bands.calibration_end <= bands.origin).all()
            scores["method"],scores["period"] = method,period
            calibration_tables.append(scores)
            if method=="rolling":
                bands.to_parquet(output/f"rolling_{period}.parquet",index=False)
    comparison = pd.concat(calibration_tables)
    comparison.to_csv(output/"calibration_comparison.csv",index=False)
    calendar,prices = load_context(ROOT/"data/raw",history)
    labels = history[["id","store_id","item_id"]].drop_duplicates("id")
    means,price_lookup = {},{}
    for fold, group in predictions.groupby("fold"):
        origin = group.origin.iloc[0]
        past = history[(history.date<=origin)&(history.date>origin-pd.Timedelta(days=28))]
        means.update({(sid,fold):float(value) for sid,value in past.groupby("id",observed=True).units.mean().items()})
        price_lookup[fold] = frozen_prices(calendar,prices,labels,origin)
    default = Scenario()
    scenarios = {"base":default,"low_margin":replace(default,margin=.15),"high_margin":replace(default,margin=.5),
        "long_lead":replace(default,lead_days=14),"high_holding":replace(default,daily_holding_rate=.002),
        "terminal_markdown":replace(default,terminal_writeoff=.25)}
    buffer_cache, rows = {},[]
    for name,scenario in scenarios.items():
        print(f"Inventory scenario: {name}",flush=True)
        for model in MODELS:
            model_frame = predictions[predictions.model==model]
            for fold,window in model_frame[model_frame.fold>=4].groupby("fold"):
                origin = window.origin.iloc[0]
                key = (model,int(fold),scenario.lead_days,scenario.review_days,scenario.service_quantile)
                if key not in buffer_cache:
                    buffer_cache[key] = safety_buffers(model_frame,history,origin,scenario,means)
                qs = buffer_cache[key]
                for sid,series in window.groupby("id",observed=True):
                    series = series.sort_values("date")
                    mean = means[(sid,fold)]
                    price = price_lookup[fold].loc[sid]
                    for buffered in [False,True]:
                        buffers = {day:q*max(mean,1)*min(scenario.lead_days+scenario.review_days,len(series)-day) for day,q in qs.items()} if buffered else None
                        _,result = simulate(series.units,series.prediction,mean,float(price.sell_price),scenario,buffers)
                        rows.append(dict(result,scenario=name,model=model,policy="buffered" if buffered else "mean",
                            id=sid,fold=int(fold),price_imputed=bool(price.price_imputed),selling_price=float(price.sell_price),recent_mean=mean))
    episodes = pd.DataFrame(rows)
    episodes.to_parquet(output/"inventory_episodes.parquet",index=False)
    buffer_rows=[]
    for (model,fold,lead,review,q),values in buffer_cache.items():
        buffer_rows.extend(dict(model=model,fold=fold,lead_days=lead,review_days=review,service_quantile=q,
                                review_day=day,scaled_buffer=value) for day,value in values.items())
    pd.DataFrame(buffer_rows).to_csv(output/"buffer_quantiles.csv",index=False)
    summary = episodes.groupby(["scenario","model","policy"]).agg(
        simulated_loss=("simulated_loss","sum"),simulated_contribution=("simulated_contribution","sum"),
        demand_units=("demand_units","sum"),filled_units=("filled_units","sum"),
        lost_margin=("lost_margin","sum"),holding_cost=("holding_cost","sum"),terminal_writeoff_cost=("terminal_writeoff_cost","sum"),
        mean_ending_stock=("mean_ending_stock","mean"),ending_stock=("ending_stock","sum"),
        inventory_cash_committed=("inventory_cash_committed","sum"),imputed_price_episodes=("price_imputed","sum")).reset_index()
    summary["fill_rate"] = summary.filled_units/summary.demand_units
    summary.to_csv(output/"inventory_summary.csv",index=False)
    manifest={"scenarios":{n:asdict(s) for n,s in scenarios.items()},"evaluation_folds":[4,5,6],
        "reserved_holdout_start":str(cutoff.date()),"price_basis":"last completed historical week; missing values use historical median and are flagged",
        "demand_basis":"Observed sales replayed as hypothetical demand; not unconstrained demand or actual lost sales",
        "episode_basis":"Independent 28-day episodes; equal starting stock, no initial pipeline, unlimited capital/capacity; no order cost or spoilage unless terminal markdown scenario",
        "forecast_basis":"All 28 daily predictions frozen at origin; weekly inventory reviews do not refit forecasts",
        "cost_basis":"Unit cost = frozen selling price * (1 - assumed margin). Unsold stock retained at cost except explicit terminal writeoff. Opportunity loss is lost margin, not full selling price."}
    (output/"metadata.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    lines=["# Calibration and inventory scenarios","","All results are development simulations. Final holdout stays excluded.","",
        "Rolling intervals incorporate only previously completed windows. Fixed intervals retain windows 1-3. Compare accuracy and width together; later-window coverage is not guaranteed.","",
        "## Base inventory scenario","","7-day lead time; 7-day review; initial stock = 7 days of pre-origin mean sales; 30% assumed margin; daily holding rate 0.05% of unit cost; no extra shortage penalty or terminal writeoff. Buffered policies use a one-sided 90th-percentile residual buffer estimated from earlier completed windows. This quantile is not a promised fill rate.","",
        "| Model | Policy | Simulated loss | Fill rate | Holding cost | Mean daily ending stock per episode |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary[summary.scenario=="base"].sort_values("simulated_loss").itertuples():
        lines.append(f"| {row.model} | {row.policy} | {row.simulated_loss:.2f} | {row.fill_rate:.2%} | {row.holding_cost:.2f} | {row.mean_ending_stock:.2f} |")
    lines += ["","## Ridge: calibration comparison","",
        "| Period | Method | Target | Observed coverage | Mean width | Interval score |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in comparison[comparison.model=="ridge"].itertuples():
        lines.append(f"| {row.period} | {row.method} | {row.level:.0%} | {row.coverage:.2%} | {row.mean_width:.3f} | {row.mean_interval_score:.3f} |")
    lines += ["","## Ridge: sensitivity to assumptions","",
        "| Scenario | Mean-only loss | Buffered loss | Mean-only fill rate | Buffered fill rate |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for scenario_name in scenarios:
        subset=summary[(summary.scenario==scenario_name)&(summary.model=="ridge")].set_index("policy")
        lines.append(f"| {scenario_name} | {subset.loc['mean','simulated_loss']:.2f} | {subset.loc['buffered','simulated_loss']:.2f} | {subset.loc['mean','fill_rate']:.2%} | {subset.loc['buffered','fill_rate']:.2%} |")
    lines += ["","Loss = unfilled-demand proxy * assumed unit margin + holding + any shortage penalty + any terminal writeoff. Contribution uses filled-unit margin minus those non-opportunity costs; lost margin is not deducted twice. Cash committed is reported separately from economic loss.","",
        "These totals sum independent product/window episodes, not a continuous store business or measured Walmart profit. Observed sales can hide historical stockouts. Margin, holding, lead-time, starting stock and markdown parameters are hypothetical. No model/policy is declared optimal from these scenarios.","",
        "Sensitivity outputs include low/high margins, longer lead times, higher holding rates and a terminal markdown. Machine-readable results, episode records and assumptions are under artifacts/planning. Reproduce with python scripts/run_planning.py with PYTHONPATH=src."]
    update_section("inventory-planning","\n".join(lines))
    print(summary[summary.scenario=="base"].to_string(index=False),flush=True)
    from summarize_planning import main as summarize
    summarize()


if __name__=="__main__":
    main()
