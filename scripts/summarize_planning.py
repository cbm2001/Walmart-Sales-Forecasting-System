"""Regenerate the planning report from saved scenarios; no model or policy refitting."""
import json
from pathlib import Path
import pandas as pd
from retail_planning.documentation import update_section

ROOT=Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/"artifacts/planning"
    metadata=json.loads((folder/"metadata.json").read_text())
    summary=pd.read_csv(folder/"inventory_summary.csv")
    comparison=pd.read_csv(folder/"calibration_comparison.csv")
    lines=["# Calibration and inventory scenarios","",
        "Development experiment only. The final holdout is not scored. All costs and inventory conditions are hypothetical.","",
        "## Base assumptions","",json.dumps(metadata["scenarios"]["base"],indent=2),"",
        "Receipts occur at the start of each day, followed by any scheduled review/order, then demand and holding cost. Orders arrive after the stated lead time. Inventory position includes pending receipts. Stock and pipelines reset for each independent 28-day episode; all methods start with the same historical-average cover. Orders that would arrive outside the episode are not placed.","",
        "A forecast-only policy orders up to the forecast sum over lead time plus review period. A buffered policy adds a one-sided 90th-percentile positive forecast-error buffer from previously completed windows. The 90% setting is not a guaranteed service or fill rate. Forecasts remain frozen at the episode origin; only stock state changes during reviews.","",
        "## Base scenario results","",
        "| Model | Policy | Simulated loss | Fill rate | Holding cost | Mean daily ending stock per episode |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary[summary.scenario=="base"].sort_values("simulated_loss").itertuples():
        lines.append(f"| {row.model} | {row.policy} | {row.simulated_loss:.2f} | {row.fill_rate:.2%} | {row.holding_cost:.2f} | {row.mean_ending_stock:.2f} |")
    lines += ["","## Ridge: calibration comparison","",
        "Fixed calibration uses windows 1-3 for all later windows. Sequential calibration adds only windows already completed before each new forecast. Both are scored on windows 4-6, so coverage and interval-width differences are comparable. No calibration factor is tuned on future outcomes.","",
        "| Period | Method | Target | Coverage | Mean width | Interval score |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in comparison[comparison.model=="ridge"].itertuples():
        lines.append(f"| {row.period} | {row.method} | {row.level:.0%} | {row.coverage:.2%} | {row.mean_width:.3f} | {row.mean_interval_score:.3f} |")
    lines += ["","## Ridge: sensitivity to assumptions","",
        "| Scenario | Forecast-only loss | Buffered loss | Forecast-only fill rate | Buffered fill rate |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for scenario in metadata["scenarios"]:
        subset=summary[(summary.scenario==scenario)&(summary.model=="ridge")].set_index("policy")
        lines.append(f"| {scenario} | {subset.loc['mean','simulated_loss']:.2f} | {subset.loc['buffered','simulated_loss']:.2f} | {subset.loc['mean','fill_rate']:.2%} | {subset.loc['buffered','fill_rate']:.2%} |")
    lines += ["","## Interpretation and limits","",
        "- Loss is unfilled observed-sales proxy times assumed unit margin, plus holding costs, any extra shortage penalty and any terminal writeoff. Lost margin is an opportunity-cost proxy, not lost sales measured in the source dataset.",
        "- Contribution uses filled-unit margin minus holding, penalties and writeoffs; opportunity loss is not deducted twice. Cash committed to inventory is a separate metric, not an additional full writeoff of unsold goods.",
        "- Higher fill rate can require more stock and capital. The lowest cost depends on the assumed margin, holding rate and terminal inventory treatment. No policy is declared optimal for Walmart.",
        "- Initial inventory is seven days of recent mean sales by default, with no initial pipeline. The longer-lead scenario retains this starting state, so early shortages may be unavoidable under every policy. Results do not describe steady-state inventory operations.",
        "- Observed sales may be censored by historical stockouts. They are replayed as hypothetical demand; true unconstrained demand, margins, procurement costs and service constraints are unavailable.",
        "- Selling-price references use completed pre-origin reporting weeks. Cold-start missing prices use a flagged historical median assumption. Imputation counts are exported in inventory_summary.csv.",
        "- Independent episode totals are not a continuous business P&L. No order fees, capital/capacity limits, perishability or supplier uncertainty are modeled, except the explicit terminal-writeoff scenario.",
        "- Interval coverage is empirical and pooled across products. Better overall coverage does not guarantee per-product coverage; inspect width and interval score as well.","",
        "## Reproduction and interactive use","",
        "With PYTHONPATH=src, run python scripts/run_planning.py and python scripts/summarize_planning.py. Saved outputs are under artifacts/planning. The app's expanded dataset shows preset cohort comparisons; select Ridge, the 28-day average or boosting with events/prices in windows 4-6 for a product replay. Margin, holding cost, initial cover and terminal write-down controls change only the selected-product replay, not the preset cohort table.","",
        "Scenario definitions:","","```json",json.dumps(metadata["scenarios"],indent=2),"```",""]
    update_section("inventory-planning","\n".join(lines))
    print(summary[summary.scenario=="base"].to_string(index=False))
    print(comparison[(comparison.model=="ridge")&(comparison.level==.8)].to_string(index=False))


if __name__=="__main__":
    main()
