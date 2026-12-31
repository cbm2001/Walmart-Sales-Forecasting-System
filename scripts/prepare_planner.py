"""Build compact, employee-facing views from already evaluated model artifacts."""
import json
import math
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from retail_planning.documentation import update_section
from retail_planning.planner import label_catalog
from retail_planning.data import sales_file

ROOT=Path(__file__).resolve().parents[1]


def export_demo():
    """Export display-only data; never refit models or rescore the holdout."""
    source=ROOT/"artifacts/planner"
    destination=ROOT/"data/planner"
    columns={
        "catalog.parquet":["id","item_id","store_id","dept_id","cat_id","state_id","display_name"],
        "history.parquet":["id","date","units"],
        "forecast.parquet":["id","date","prediction"],
    }
    frames={name:pd.read_parquet(source/name,columns=fields) for name,fields in columns.items()}
    catalog=frames["catalog.parquet"]
    history=frames["history.parquet"]
    forecast=frames["forecast.parquet"]
    metadata=json.loads((source/"metadata.json").read_text(encoding="utf-8"))
    if catalog.id.duplicated().any() or catalog.duplicated(["store_id","cat_id","display_name"]).any():
        raise ValueError("Demo catalog must have unique series and display labels")
    for frame,value in [(history,"units"),(forecast,"prediction")]:
        if set(frame.id)!=set(catalog.id) or frame.duplicated(["id","date"]).any():
            raise ValueError("Demo series must have complete, unique date rows")
        if not np.isfinite(frame[value]).all() or (frame[value]<0).any():
            raise ValueError("Demo units must be finite and nonnegative")
    if history.date.max()!=pd.Timestamp(metadata["as_of"]) or forecast.date.min()<=history.date.max():
        raise ValueError("Demo history and forecast dates must be separate")
    if not history.groupby("id",observed=True).size().eq(56).all() or not forecast.groupby("id",observed=True).size().eq(28).all():
        raise ValueError("Demo needs 56 history days and 28 forecast days per series")
    buffers=pd.read_csv(source/"buffers.csv")[["lead_days","review_days","scaled_buffer"]]
    metadata.update({
        "scope":"Selected items, not complete category inventory",
        "source_name":"Walmart M5 Forecasting - Accuracy (University of Nicosia / Kaggle)",
        "source_url":"https://www.kaggle.com/competitions/m5-forecasting-accuracy/data",
        "source_rules_url":"https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules",
        "purpose":"Independent academic and portfolio demonstration; no Walmart affiliation",
        "bundle_contents":"56 observed days and 28 saved forecast days for 700 sampled series; shared planning buffers",
        "category_display_names":{"FOODS":"Food","HOUSEHOLD":"Household","HOBBIES":"Leisure"},
    })
    destination.mkdir(parents=True,exist_ok=True)
    for name,frame in frames.items():
        frame.to_parquet(destination/name,index=False)
    buffers.to_csv(destination/"buffers.csv",index=False)
    (destination/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"Exported {len(catalog)} series to {destination}; no model or raw input files included.")


def main():
    output=ROOT/"artifacts/planner"
    output.mkdir(parents=True,exist_ok=True)
    history=pd.read_csv(ROOT/"artifacts/expanded/history.csv",parse_dates=["date"],
        dtype={c:"category" for c in ["id","item_id","store_id","dept_id","cat_id","state_id"]})
    catalog=history[["id","item_id","store_id","dept_id","cat_id","state_id"]].drop_duplicates("id")
    universe=pd.read_csv(sales_file(ROOT/"data/raw"),usecols=["cat_id","item_id"]).drop_duplicates()
    catalog=label_catalog(catalog,universe)
    holdout=pd.read_parquet(ROOT/"artifacts/release/holdout_predictions.parquet")
    holdout=holdout[holdout.model=="ridge"]
    actual=holdout[["id","date","units"]].merge(catalog,on="id",validate="many_to_one")
    history=pd.concat([history,actual],ignore_index=True)
    future=pd.read_parquet(ROOT/"artifacts/release/future_forecasts.parquet")
    as_of=history.date.max()
    assert future.date.min()>as_of
    development=pd.read_csv(ROOT/"artifacts/expanded/backtest.csv",parse_dates=["date","origin"],
        usecols=["id","model","fold","origin","date","units","prediction"],dtype={"id":"category","model":"category"})
    development=development[development.model=="ridge"]
    residuals=pd.concat([development,holdout[development.columns]],ignore_index=True)
    scales=[]
    for fold,group in residuals.groupby("fold"):
        origin=group.origin.iloc[0]
        assert group.date.max()<=as_of
        past=history[(history.date<=origin)&(history.date>origin-pd.Timedelta(days=28))]
        means=past.groupby("id",observed=True).units.mean().clip(lower=1).rename("scale").reset_index()
        means["fold"]=fold
        scales.append(means)
    residuals["day"]=(residuals.date-residuals.origin).dt.days
    scale_frame=pd.concat(scales,ignore_index=True)
    buffers=[]
    for lead in range(1,22):
        period=lead+7
        totals=residuals[residuals.day<=period].groupby(["id","fold"],observed=True).agg(
            actual=("units","sum"),predicted=("prediction","sum")).reset_index().merge(scale_frame,on=["id","fold"],validate="one_to_one")
        errors=((totals.actual-totals.predicted)/(totals.scale*period)).sort_values().to_numpy()
        rank=min(math.ceil((len(errors)+1)*.9),len(errors))
        buffers.append({"lead_days":lead,"review_days":7,"scaled_buffer":max(0,float(errors[rank-1]))})
    catalog.to_parquet(output/"catalog.parquet",index=False)
    history[history.date>as_of-pd.Timedelta(days=56)].to_parquet(output/"history.parquet",index=False)
    future.to_parquet(output/"forecast.parquet",index=False)
    pd.DataFrame(buffers).to_csv(output/"buffers.csv",index=False)
    metadata={"as_of":str(as_of.date()),"forecast_start":str(future.date.min().date()),"forecast_end":str(future.date.max().date()),
        "series":len(catalog),"scope":"Selected items, not complete category inventory",
        "labels":"Unique neutral aliases from the complete original item catalog; original subgroup and item codes retained",
        "buffer_basis":"Prior completed forecast errors through the serving date; not used to re-evaluate or tune the frozen holdout",
        "stock_basis":"On-hand and incoming stock must be entered by the user; no actual Walmart inventory is available"}
    (output/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    update_section("employee-planner","""## Department planning interface

The main app is organized around one store, one category and one selected item. Categories are Food, Household and Leisure; anonymous numbered subgroups are combined and kept out of the main selector. The default view shows expected unit sales and items whose expected next-week sales exceed last week's observed sales. A rising-sales flag is not a stockout alert.

The item view shows recent sales, upcoming estimates and a draft stock plan. On-hand stock starts blank and must be entered. Incoming units are also entered manually and should arrive by the next delivery. The top-up calculation covers delivery time plus a seven-day review period; pending units are subtracted to avoid double-ordering. Extra cover is optional, estimated from earlier forecast errors, and may increase leftover stock. It is not an economically optimized recommendation or a promised service level.

Actual names are absent from M5. Neutral item aliases are assigned using the complete original product catalog and remain consistent across stores and samples. Distinct products sharing a trailing item number receive distinct aliases. Original item, series and anonymous subgroup codes are available in details/exports. No product types such as dairy or frozen food are inferred. This is a historical May-June 2016 demonstration using selected items, not a live Walmart system. No orders are placed. Research comparisons and technical methodology are kept in this README rather than on the employee's main screen.

Run python scripts/prepare_planner.py with PYTHONPATH=src after finalization to regenerate compact Parquet views. Only the interface adapter changed; frozen models, final evaluation and scenario evidence are preserved.
""")
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-demo-only",action="store_true",help="Export existing planner views to data/planner without retraining")
    args=parser.parse_args()
    if args.export_demo_only:
        export_demo()
    else:
        main()
