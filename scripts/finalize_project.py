"""Freeze the chosen recipe, evaluate once, then fit a separate historical serving model."""
import json
import hashlib
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from retail_planning.data import load_sales
from retail_planning.learned import recursive_forecast
from retail_planning.reporting import segmented_metrics,apply_revenue_score
from retail_planning.weighting import load_weight_prices,revenue_weights
from retail_planning.uncertainty import rolling_intervals
from retail_planning.serving import load_bundle,predict_bundle
from retail_planning.context import load_context
from retail_planning.inventory import Scenario,simulate,safety_buffers,frozen_prices
from retail_planning.documentation import update_section

ROOT=Path(__file__).resolve().parents[1]


def main():
    release=ROOT/"artifacts/release"
    release.mkdir(parents=True,exist_ok=True)
    protocol={"model":"ridge","alpha":1.0,"train_days":365,"sample_per_store_department":10,"seed":42,
        "horizon":28,"holdout_start":"2016-04-25","holdout_end":"2016-05-22",
        "primary_metric":"pre-origin 28-day revenue-weighted product/store RMSSE",
        "baseline":"mean_28","intervals":"scaled residuals, all previously completed development windows; levels 80%,95%",
        "inventory_policy":"Ridge plus prior-residual 90th-percentile buffer; mean-only controls",
        "inventory_assumptions":Scenario().__dict__,"retuning_after_holdout":False,
        "learned_code_sha256":hashlib.sha256((ROOT/"src/retail_planning/learned.py").read_bytes()).hexdigest()}
    lock=release/"protocol.json"
    if lock.exists():
        saved=json.loads(lock.read_text())
        if saved["recipe"]!=protocol:
            raise RuntimeError("Frozen recipe differs; do not retune after holdout access")
    else:
        with lock.open("x",encoding="utf-8") as handle:
            json.dump({"frozen_utc":datetime.now(timezone.utc).isoformat(),"recipe":protocol},handle,indent=2)
    completed=release/"metrics_overall.csv"
    if completed.exists():
        print("Final scores already exist; skipping holdout evaluation.",flush=True)
    else:
        print("Recipe frozen. Fitting before the holdout boundary.",flush=True)
        data=load_sales(ROOT/"data/raw",sample_per_group=10,seed=42)
        origin=pd.Timestamp("2016-04-24")
        history=data[data.date<=origin].copy()
        ridge,fit_info=recursive_forecast(history,model_name="ridge",bundle_path=release/"evaluation_model.joblib")
        reloaded=predict_bundle(load_bundle(release/"evaluation_model.joblib"))
        pd.testing.assert_frame_equal(ridge,reloaded)
        frames=[ridge.assign(model="ridge")]
        dates=pd.date_range(origin+pd.Timedelta(days=1),periods=28)
        recent=history[history.date>origin-pd.Timedelta(days=28)].groupby("id").units.mean()
        baseline=pd.DataFrame({"id":recent.index,"prediction":recent.values}).merge(pd.DataFrame({"date":dates}),how="cross")
        frames.append(baseline.assign(model="mean_28"))
        predictions=pd.concat(frames,ignore_index=True)
        predictions["origin"],predictions["fold"]=origin,7
        labels=history[["id","store_id","item_id"]].drop_duplicates("id")
        predictions=predictions.merge(labels,on="id",validate="many_to_one")
        # Forecasts and weights are fixed before holdout outcome columns are joined.
        cal,prices=load_weight_prices(ROOT/"data/raw",history,predictions)
        weights=revenue_weights(history,predictions,cal,prices)
        predictions=predictions.merge(data[data.date>origin][["id","date","units"]],on=["id","date"],validate="many_to_one")
        if predictions.units.isna().any() or predictions.date.max()!=pd.Timestamp(protocol["holdout_end"]):
            raise ValueError("Unexpected holdout coverage")
        tables=segmented_metrics(predictions,history)
        apply_revenue_score(tables,weights)
        development=pd.read_csv(ROOT/"artifacts/expanded/backtest.csv",parse_dates=["date","origin"],
            dtype={c:"category" for c in ["id","model","item_id","store_id"]})
        development=development[development.model.isin(["ridge","mean_28"])]
        combined=pd.concat([development,predictions],ignore_index=True)
        bands,interval_scores=rolling_intervals(combined,history,evaluation_folds=(7,))
        bands.to_parquet(release/"holdout_intervals.parquet",index=False)
        interval_scores.to_csv(release/"interval_metrics.csv",index=False)
        calendar,price_history=load_context(ROOT/"data/raw",history)
        references=frozen_prices(calendar,price_history,labels,origin)
        scenario=Scenario()
        inventory=[]
        for model in ["ridge","mean_28"]:
            q=safety_buffers(development[development.model==model],history,origin,scenario)
            for sid,group in predictions[predictions.model==model].groupby("id"):
                group=group.sort_values("date")
                mean=float(recent.loc[sid])
                extra={day:value*max(mean,1)*min(14,28-day) for day,value in q.items()}
                for policy,buffer in [("mean",None),("buffered",extra)]:
                    _,result=simulate(group.units,group.prediction,mean,float(references.loc[sid,"sell_price"]),scenario,buffer)
                    inventory.append(dict(result,model=model,policy=policy,id=sid))
        episodes=pd.DataFrame(inventory)
        summary=episodes.groupby(["model","policy"]).agg(simulated_loss=("simulated_loss","sum"),
            filled_units=("filled_units","sum"),demand_units=("demand_units","sum"),
            mean_ending_stock=("mean_ending_stock","mean"),holding_cost=("holding_cost","sum")).reset_index()
        summary["fill_rate"]=summary.filled_units/summary.demand_units
        summary.to_csv(release/"inventory_summary.csv",index=False)
        predictions.to_parquet(release/"holdout_predictions.parquet",index=False)
        weights.to_csv(release/"revenue_weights.csv",index=False)
        # Write the completion marker only after all frozen-method outputs succeeded.
        tables["metrics_overall"].to_csv(completed,index=False)
        fit_info.pop("coefficients",None)
        (release/"evaluation_metadata.json").write_text(json.dumps({"fit":fit_info,"evaluated_utc":datetime.now(timezone.utc).isoformat(),
            "scope":"700-series development-selected sample; one 28-day holdout; not full M5 benchmark",
            "protocol_sha256":hashlib.sha256(lock.read_bytes()).hexdigest()},indent=2),encoding="utf-8")
    if not (release/"forecast_model.joblib").exists():
        print("Final evaluation complete. Refitting a separate serving model on all observed data.",flush=True)
        data=load_sales(ROOT/"data/raw",sample_per_group=10,seed=42)
        future,_=recursive_forecast(data,model_name="ridge",bundle_path=release/"forecast_model.joblib")
        future.to_parquet(release/"future_forecasts.parquet",index=False)
    scores=pd.read_csv(completed)
    interval_scores=pd.read_csv(release/"interval_metrics.csv")
    inventory=pd.read_csv(release/"inventory_summary.csv")
    lines=["## Frozen approach and final holdout","",
        "Frozen before final scoring: Ridge with alpha=1, 365 training days, sample seed 42 and 10 products per store/department (700 series). The 28-day average is the fixed baseline. Primary metric, pre-origin revenue weights, rolling residual intervals and default hypothetical inventory assumptions are unchanged. No retuning is performed after observing these scores.","",
        "Held out: 25 April-22 May 2016. Forecasts were generated from history ending 24 April, and weights fixed before outcome columns were joined. The saved pre-holdout evaluation model reproduces its forecasts after reload.","",
        "| Model | Revenue-weighted RMSSE | Overall Bias | Daily WAPE (secondary) |","| --- | ---: | ---: | ---: |"]
    for row in scores.itertuples():
        lines.append(f"| {row.model} | {row.revenue_weighted_rmsse:.4f} | {row.bias_fraction:+.2%} | {row.wape:.2%} |")
    lines += ["","| Model | Target daily interval coverage | Observed coverage | Mean width |","| --- | ---: | ---: | ---: |"]
    for row in interval_scores.itertuples():
        lines.append(f"| {row.model} | {row.level:.0%} | {row.coverage:.2%} | {row.mean_width:.3f} |")
    lines += ["","| Model | Inventory policy | Simulated loss | Fill rate | Mean daily ending stock |","| --- | --- | ---: | ---: | ---: |"]
    for row in inventory.itertuples():
        lines.append(f"| {row.model} | {row.policy} | {row.simulated_loss:.2f} | {row.fill_rate:.2%} | {row.mean_ending_stock:.2f} |")
    lines += ["","The final result is one temporal holdout on a selected 700-series sample; it does not establish population-wide significance or actual profit improvements. Inventory outcomes use the same explicitly hypothetical base scenario as development. Underperformance must be reported, not used to switch the frozen model or tune the holdout away.","",
        "After scoring, a distinct serving model is refitted through 22 May 2016 and forecasts 23 May-19 June 2016. Those are historical as-of forecasts with no future labels in the supplied sales file, not live 2026 Walmart predictions. The evaluation artifact is preserved separately. Only load locally generated trusted joblib bundles.","",
        "Release outputs are under artifacts/release: frozen protocol, final scores, predictions, interval and inventory metrics, separate evaluation/serving models, and future forecasts. Re-running the finalizer reuses completed scores rather than evaluating the holdout again."]
    update_section("final-evaluation","\n".join(lines))
    print(scores.to_string(index=False),flush=True)
    print(interval_scores.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
