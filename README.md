# Retail Planning Workbench

A data science portfolio application that forecasts Walmart M5 unit sales, evaluates uncertainty, and compares inventory policies under explicit economic assumptions.

This README is the single project document: setup, methodology, all measured results, assumptions, limitations and remaining work. Code, tests and machine-readable artifacts stay in their appropriate folders.

## Current status

- Full raw-data audit: 30,490 product/store series and 6,841,121 weekly price records.
- Development: seven initial methods; later 700-series feature ablation with event and completed-week price features.
- Evaluation: revenue-weighted RMSSE, overall Bias, planning-total errors and empirical interval coverage.
- Inventory prototype: periodic review, lead times, stock accounting, prior-error buffers and six cost scenarios.
- Frozen final evaluation: 25 April-22 May 2016. Ridge's primary score is 0.8375 versus 0.8413 for the average baseline; this is a small sample-specific improvement, not evidence of broad superiority.
- Separate saved serving model: refitted through 22 May 2016, forecasting 23 May-19 June 2016.
- Employee-facing department planner, local JSON forecast API, tests, pinned direct dependencies and CI configuration are included. The main app uses one store, category and item selection; research metrics remain in this README.
- Source code is published at [cbm2001/walmart-planning](https://github.com/cbm2001/walmart-planning). A compact display-data bundle is included for deployment; a live URL will be added after hosting is verified.

These are historical as-of forecasts, not live 2026 Walmart predictions. M5 observed sales do not reveal unconstrained demand, actual inventory, procurement costs or profit margins.

## Setup

Use Python 3.12. In a clean virtual environment, run:

```powershell
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pytest -q
python -m streamlit run app.py
```

On Anaconda, activate the desired environment or use Anaconda Prompt first so python resolves to the correct interpreter. Without installing this package, set PYTHONPATH to the project's src directory:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m streamlit run app.py
```

The app opens **Department desk**: choose a store and category, review the item sales outlook, then enter stock counts for a draft plan. Item labels are readable but anonymized. There is no live inventory feed; stock counts start blank. Model comparisons, metrics and scenario research are documented below instead of appearing in the employee's main workflow.

After the model finalizer, run `python scripts/prepare_planner.py` to build the compact views needed by the new interface. A fresh clone runs with the compact `data/planner` bundle. Full model reproduction still requires the original data. Locally prepared `artifacts/planner` views take precedence when present. The interface uses a green, ink and cream palette configured in `.streamlit/config.toml`. If an already-running browser session keeps the OS dark theme, choose Light in the app's appearance settings or restart the app to load its project theme.

If launch fails with a PermissionError mentioning the inherited SSLKEYLOGFILE/aswMonFltProxy device, clear that terminal's inherited debug-log destination with Remove-Item Env:SSLKEYLOGFILE -ErrorAction SilentlyContinue, then retry. Certificate verification remains enabled. The redesigned app was inspected in a live localhost browser and its stock-plan behavior checked. Page copy is limited to labels, dates, stock-plan arithmetic and brief data context; detailed methodology stays here. Earlier notes about an unverified loopback connection describe the previous environment checks.

## Data and reproduction

Download [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) through your own Kaggle account and review its access terms. Extract calendar.csv, sell_prices.csv and sales_train_evaluation.csv into data/raw. A validation sales file is also supported for development, but the frozen finalizer requires the evaluation file's full date range.

Raw competition inputs, fitted model bundles, experiment artifacts and secrets are ignored by Git. The only committed M5 display data is the compact sample described below. The separate synthetic fixture is explicitly labeled and is not Walmart evidence.

```powershell
python -m retail_planning demo
python -m retail_planning audit
python -m retail_planning backtest --sample-per-group 3 --learned-model --folds 6 --fold-stride-days 56 --seed 42
python -m retail_planning backtest --sample-per-group 3 --learned-model --folds 6 --fold-stride-days 56 --seed 43 --output-dir artifacts/m5_seed43
python scripts/run_development.py
python scripts/summarize_development.py
python scripts/run_planning.py
python scripts/summarize_planning.py
python scripts/finalize_project.py
python scripts/prepare_planner.py
```

The finalizer writes a frozen protocol before scoring and reuses completed holdout scores on subsequent calls. The evaluation model and the later all-observed-data serving model are separate. Never retune on the final scores. Report sections are refreshed in this README; the scripts do not create standalone Markdown reports.

## Public demo data and deployment

**Source:** [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data), hosted by the University of Nicosia on Kaggle, using anonymized historical Walmart sales. This independent project is for academic study and portfolio demonstration; it is not affiliated with or endorsed by Walmart. Source data remains subject to the [competition terms](https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules).

The committed `data/planner` bundle contains 700 sampled product/store series: 56 days of observed sales through 22 May 2016, 28 days of saved Ridge forecasts for 23 May–19 June 2016, item identifiers and neutral display aliases, and shared stock-planning buffers derived from prior forecast errors. It contains no complete raw dataset, fitted model, credential, or actual inventory record. Forecast values are model outputs, not observed future sales. Leisure is the display name for the original HOBBIES category.

The public interface reads these saved forecasts; it does not train a model or call the JSON API on each interaction. Entered stock counts are used only for the session's draft calculation and CSV export. The M5 experiments and reported evaluation results use real observations, not the synthetic development fixture.

To refresh the display bundle from existing local planner artifacts without retraining or rescoring:

```powershell
$env:PYTHONPATH = "$PWD\src"
python scripts/prepare_planner.py --export-demo-only
```

For Streamlit Community Cloud, select repository `cbm2001/walmart-planning`, branch `main`, entrypoint `app.py`, and Python `3.12` in Advanced settings. No Kaggle credential, model download, or app secret is required. Verify category switching, stock entry and CSV downloads after deployment. The local API is a separate optional component.

## Saved-model JSON API

```powershell
python -m retail_planning.api --model artifacts/release/forecast_model.joblib --port 8502
```

Local endpoints:

| Route | Response |
| --- | --- |
| GET /health | Model status, historical as-of date and scope |
| GET /series | Supported product/store identifiers |
| GET /forecast?series_id=ID&horizon=28 | 1-28 days of saved-model point forecasts |
| Invalid series/horizon | Clear 404/400 JSON response |

Only known series are supported. Unknown product histories, arbitrary future start dates and prediction intervals are not served by this initial API. The model is loaded once and predictions are computed without retraining. The standard-library HTTP adapter binds to localhost and is a development adapter, not an internet production server. Public hosting needs a production serving layer.

Only load this project's locally generated trusted joblib models. Joblib deserialization can execute code; the loader also checks format and scikit-learn version compatibility. Pin the supplied environment or retrain locally instead of bypassing a version mismatch.

## Project layout and verification

| Location | Purpose |
| --- | --- |
| app.py | Employee sales outlook and draft stock planner |
| src/retail_planning | Ingestion, modeling, scoring, calibration, simulation and serving |
| scripts | Reproducible experiments, finalization and README updates |
| tests | Synthetic data tests; no private dataset needed |
| requirements.txt / pyproject.toml | Tested dependency versions and package installation |
| .github/workflows/tests.yml | Python 3.12 unit-test workflow, not yet executed on GitHub |
| data/raw | Local competition inputs, excluded from Git |
| artifacts/release | Frozen protocol, final scores and separate fitted models |
| artifacts/expanded / artifacts/planning | Development predictions and conditional scenario evidence |

The local tests cover temporal leakage, completed-week prices, scaled errors, revenue weights, interval calibration boundaries, stock conservation, receipt timing, pending orders, cost accounting, saved-model reproduction and API request validation. Browser interaction checks are performed separately using Streamlit AppTest. CI configuration is prepared, but no remote run is claimed.

## Remaining work

The GitHub repository is published. Deploy the prepared app, verify its public workflow, and add the live URL and screenshots to the final portfolio README. The local API is intentionally a prototype. Further extensions include broader/full-data scaling, better conditional interval calibration, supplier/capacity constraints and genuine business cost inputs. They are not silently assumed complete.

The Uber project remains queued after the Walmart portfolio release.

## Detailed evidence and historical notes

The sections below preserve previous analyses in one place. Earlier development statements that the holdout was still reserved describe the state at that time; the frozen final evaluation above supersedes them. Historical commands or old report filenames are provenance, not additional files to create.


<!-- section:final-evaluation -->
## Frozen approach and final holdout

Frozen before final scoring: Ridge with alpha=1, 365 training days, sample seed 42 and 10 products per store/department (700 series). The 28-day average is the fixed baseline. Primary metric, pre-origin revenue weights, rolling residual intervals and default hypothetical inventory assumptions are unchanged. No retuning is performed after observing these scores.

Held out: 25 April-22 May 2016. Forecasts were generated from history ending 24 April, and weights fixed before outcome columns were joined. The saved pre-holdout evaluation model reproduces its forecasts after reload.

| Model | Revenue-weighted RMSSE | Overall Bias | Daily WAPE (secondary) |
| --- | ---: | ---: | ---: |
| mean_28 | 0.8413 | -5.87% | 82.05% |
| ridge | 0.8375 | -2.13% | 82.43% |

| Model | Target daily interval coverage | Observed coverage | Mean width |
| --- | ---: | ---: | ---: |
| mean_28 | 80% | 79.57% | 2.452 |
| mean_28 | 95% | 94.05% | 3.641 |
| ridge | 80% | 78.42% | 2.359 |
| ridge | 95% | 94.37% | 3.698 |

| Model | Inventory policy | Simulated loss | Fill rate | Mean daily ending stock |
| --- | --- | ---: | ---: | ---: |
| mean_28 | buffered | 2356.67 | 88.86% | 10.86 |
| mean_28 | mean | 4583.54 | 78.55% | 5.27 |
| ridge | buffered | 2253.12 | 89.65% | 10.58 |
| ridge | mean | 4161.22 | 80.66% | 5.66 |

The final result is one temporal holdout on a selected 700-series sample; it does not establish population-wide significance or actual profit improvements. Inventory outcomes use the same explicitly hypothetical base scenario as development. Underperformance must be reported, not used to switch the frozen model or tune the holdout away.

After scoring, a distinct serving model is refitted through 22 May 2016 and forecasts 23 May-19 June 2016. Those are historical as-of forecasts with no future labels in the supplied sales file, not live 2026 Walmart predictions. The evaluation artifact is preserved separately. Only load locally generated trusted joblib bundles.

Release outputs are under artifacts/release: frozen protocol, final scores, predictions, interval and inventory metrics, separate evaluation/serving models, and future forecasts. Re-running the finalizer reuses completed scores rather than evaluating the holdout again.
<!-- end:final-evaluation -->

<!-- section:evaluation-policy -->
# Evaluation policy: revenue_rmsse_v1

This policy is fixed before inspecting the revenue-weighted rankings. Models and hyperparameters stay unchanged for the next comparison. The goal is to forecast expected unit sales while giving greater importance to product/store series that recently generated more sales revenue.

## Primary forecast score

For each origin, use the latest 28 observed days, including that origin:

`recent_revenue_i = sum(actual_daily_units_i * that_day's_weekly_selling_price_i)`

`weight_i = recent_revenue_i / sum(recent_revenue across evaluated series)`

`revenue_weighted_rmsse = sum(weight_i * RMSSE_i)`

Weights are fixed before the forecast window. Forecasts, future sales, future prices and the final holdout never determine weights. The RMSSE scale uses each series' pre-origin history after its first positive sale. A zero-revenue series has zero weight but remains in unweighted diagnostics. If a positive-weight series has an undefined RMSSE scale, the primary score is undefined; do not silently redistribute its weight. Show valid weight coverage.

This is a bottom-level product/store score normalized over the evaluated sample. It is not full M5 hierarchical WRMSSE. Selling price times units measures revenue importance, not profit margin or inventory carrying cost.

## Overall bias

Display **Bias (%)** as `100 * sum(predicted_units - actual_units) / sum(actual_units)` over all scored product/days for a model. Positive means overprediction; negative means underprediction. Do not split the headline bias by product or department. Opposite errors may cancel, so bias must accompany an error-magnitude measure.

## Supporting metrics

- MAE in units and WAPE are secondary descriptions, not the selection objective.
- Mean unweighted RMSSE retains visibility of low/zero-revenue products.
- Weekly and complete-horizon total MAE/RMSE score sums of forecasts against sums of actuals, not sums of daily errors.
- Equal weighting of complete forecast windows when averaging the primary score; show per-window results and sample sensitivity.
- Quantile loss and interval coverage/width will be added when uncertainty models exist.

## Validation design

Keep the original 210-series, seed-42, three-window comparison as a historical snapshot. Broaden the next development comparison to six non-overlapping 28-day windows spaced 56 days apart, ending before the reserved holdout. Repeat on another 210-series sample with seed 43; report overlap and do not treat repeated products as independent evidence. Do not tune model settings on these scores during this comparison.

The reserved 25 April-22 May 2016 block stays unscored. Additional development windows expand seasonal coverage but do not establish population-wide performance or statistical significance.

## Business outcomes

Later compare inventory policies using explicit purchase-cost, margin, lead-time, holding-cost, shortage-cost and salvage assumptions. Underprediction is not automatically a lost sale; overprediction is not automatically an inventory write-off. Ordering policy, current stock, replenishment timing and shelf life mediate those outcomes. Existing M5 files do not identify actual margins, costs, stockouts or unconstrained demand. Report simulated losses under stated scenarios rather than observed profit improvements.
<!-- end:evaluation-policy -->

<!-- section:expanded-development -->
# Expanded sample, feature ablation and uncertainty

700 product/store series (10 per store/department), seed 42; six 28-day windows spaced 56 days apart. The final 28-day holdout remains excluded. Model settings and revenue-weighted evaluation policy are unchanged.

## Point forecast comparison

| Model | Revenue-weighted RMSSE | Overall Bias | Weekly total MAE |
| --- | ---: | ---: | ---: |
| Ridge regression | 0.8308 | +5.27% | 3.328 |
| Boosting + lagged prices | 0.8341 | +6.06% | 3.365 |
| Boosting + events + lagged prices | 0.8343 | +6.08% | 3.361 |
| Boosting + events | 0.8344 | +5.56% | 3.357 |
| Poisson gradient boosting | 0.8366 | +5.95% | 3.370 |
| 28-day average | 0.8408 | +0.41% | 3.209 |
| Croston SBA (intermittent sales) | 0.8477 | +1.84% | 3.551 |
| Four-week weekday average | 0.9045 | +0.41% | 3.209 |
| Repeat last week | 1.1140 | +1.55% | 3.766 |
| Always zero (diagnostic) | 1.2209 | -100.00% | 7.294 |

The lowest primary score in this expanded sample is **Ridge regression**. This is a development ranking, not a deployment decision.

- Boosting + events: +0.26% relative primary-score improvement versus basic boosting (negative means worse).
- Boosting + lagged prices: +0.30% relative primary-score improvement versus basic boosting (negative means worse).
- Boosting + events + lagged prices: +0.28% relative primary-score improvement versus basic boosting (negative means worse).

Small score differences do not establish significance. The simple 28-day average remains a useful comparison, especially for bias and aggregate-quantity errors.

## Prediction interval evaluation

Interval widths use only residuals from the first three windows (June-November 2015). Coverage and width below use only the later three windows (December 2015-April 2016). Residuals are scaled by pre-origin recent mean sales (floor 1 unit) and pooled by model and horizon week. Intervals are clipped below at zero. These are marginal empirical intervals; dependent time-series/product observations do not support a guaranteed coverage claim or simultaneous 28-day coverage.

| Model | Target coverage | Observed coverage | Mean width (units) | Mean interval score |
| --- | ---: | ---: | ---: | ---: |
| Croston SBA (intermittent sales) | 80% | 78.92% | 2.260 | 4.373 |
| Croston SBA (intermittent sales) | 95% | 94.49% | 3.629 | 7.121 |
| 28-day average | 80% | 77.72% | 2.230 | 4.170 |
| 28-day average | 95% | 94.26% | 3.421 | 6.790 |
| Repeat last week | 80% | 81.93% | 2.216 | 5.644 |
| Repeat last week | 95% | 94.37% | 4.208 | 8.461 |
| Four-week weekday average | 80% | 82.31% | 2.354 | 4.427 |
| Four-week weekday average | 95% | 94.41% | 3.763 | 6.830 |
| Always zero (diagnostic) | 80% | 83.30% | 1.506 | 5.090 |
| Always zero (diagnostic) | 95% | 94.55% | 3.203 | 7.544 |
| Ridge regression | 80% | 78.53% | 2.234 | 4.243 |
| Ridge regression | 95% | 94.32% | 3.502 | 6.636 |
| Boosting + events | 80% | 78.12% | 2.113 | 4.239 |
| Boosting + events | 95% | 94.13% | 3.478 | 6.642 |
| Poisson gradient boosting | 80% | 78.26% | 2.115 | 4.266 |
| Poisson gradient boosting | 95% | 94.10% | 3.480 | 6.685 |
| Boosting + events + lagged prices | 80% | 78.12% | 2.118 | 4.264 |
| Boosting + events + lagged prices | 95% | 94.18% | 3.489 | 6.648 |
| Boosting + lagged prices | 80% | 78.35% | 2.119 | 4.263 |
| Boosting + lagged prices | 95% | 94.10% | 3.483 | 6.652 |

## Intervals for planning totals

Weekly and 28-day totals are calibrated directly from summed forecast errors in the earlier windows. Daily interval endpoints are not summed. Full machine-readable scores and bounds are exported for every model.

| Model | Period | Target coverage | Observed coverage | Mean width (units) |
| --- | --- | ---: | ---: | ---: |
| 28-day average | weekly | 80% | 77.52% | 8.06 |
| 28-day average | weekly | 95% | 93.70% | 14.98 |
| Ridge regression | weekly | 80% | 78.27% | 8.79 |
| Ridge regression | weekly | 95% | 94.10% | 15.58 |
| Boosting + events + lagged prices | weekly | 80% | 77.58% | 8.39 |
| Boosting + events + lagged prices | weekly | 95% | 93.45% | 14.94 |
| 28-day average | horizon_total | 80% | 77.48% | 22.31 |
| 28-day average | horizon_total | 95% | 93.33% | 42.57 |
| Ridge regression | horizon_total | 80% | 76.95% | 24.20 |
| Ridge regression | horizon_total | 95% | 94.71% | 47.40 |
| Boosting + events + lagged prices | horizon_total | 80% | 77.62% | 24.09 |
| Boosting + events + lagged prices | horizon_total | 95% | 93.95% | 45.36 |

## Scope and assumptions

- Events are known-in-advance event-type flags and state SNAP schedules, not causal promotion effects.
- Weekly prices are averages, so price features lag the recorded price by at least seven days, referencing completed weeks. Future prices use the latest such reference available at the origin and remain frozen. No partial-current-week or future-week price average enters the features.
- When there are more than 255 item levels, boosting uses 128 deterministic categorical item buckets. Collisions are possible. All boosting variants in this expanded comparison use the same encoding; earlier 210-series results are not a controlled encoding comparison.
- Point metrics use all six development windows. Interval metrics are strictly later-window scores; they are not final-holdout results. The earlier windows should not be reused as independent interval validation.
- Smaller point error does not establish more reliable intervals or higher profit. Revenue weights do not identify margins or inventory costs.
- Interval width and interval score penalize uninformatively wide bounds; coverage alone is insufficient. Sparse products may have conservative coverage; aggregate results do not establish coverage for each product.

Reproduce with `python scripts/run_development.py` and `python scripts/summarize_development.py`, with PYTHONPATH set to src. Machine-readable outputs are under artifacts/expanded.
<!-- end:expanded-development -->

<!-- section:inventory-planning -->
# Calibration and inventory scenarios

Development experiment only. The final holdout is not scored. All costs and inventory conditions are hypothetical.

## Base assumptions

{
  "lead_days": 7,
  "review_days": 7,
  "initial_cover_days": 7,
  "margin": 0.3,
  "daily_holding_rate": 0.0005,
  "shortage_penalty": 0.0,
  "terminal_writeoff": 0.0,
  "service_quantile": 0.9
}

Receipts occur at the start of each day, followed by any scheduled review/order, then demand and holding cost. Orders arrive after the stated lead time. Inventory position includes pending receipts. Stock and pipelines reset for each independent 28-day episode; all methods start with the same historical-average cover. Orders that would arrive outside the episode are not placed.

A forecast-only policy orders up to the forecast sum over lead time plus review period. A buffered policy adds a one-sided 90th-percentile positive forecast-error buffer from previously completed windows. The 90% setting is not a guaranteed service or fill rate. Forecasts remain frozen at the episode origin; only stock state changes during reviews.

## Base scenario results

| Model | Policy | Simulated loss | Fill rate | Holding cost | Mean daily ending stock per episode |
| --- | --- | ---: | ---: | ---: | ---: |
| ridge | buffered | 6164.76 | 90.75% | 740.55 | 10.25 |
| boost_events_price | buffered | 6175.38 | 90.71% | 751.45 | 10.49 |
| mean_28 | buffered | 6222.23 | 90.58% | 741.00 | 10.35 |
| ridge | mean | 11330.82 | 81.90% | 382.05 | 5.64 |
| boost_events_price | mean | 11462.76 | 81.93% | 384.58 | 5.74 |
| mean_28 | mean | 12802.62 | 80.00% | 331.91 | 5.06 |

## Ridge: calibration comparison

Fixed calibration uses windows 1-3 for all later windows. Sequential calibration adds only windows already completed before each new forecast. Both are scored on windows 4-6, so coverage and interval-width differences are comparable. No calibration factor is tuned on future outcomes.

| Period | Method | Target | Coverage | Mean width | Interval score |
| --- | --- | ---: | ---: | ---: | ---: |
| daily | fixed | 80% | 78.53% | 2.234 | 4.243 |
| daily | fixed | 95% | 94.32% | 3.502 | 6.636 |
| daily | rolling | 80% | 78.91% | 2.250 | 4.233 |
| daily | rolling | 95% | 94.45% | 3.531 | 6.604 |
| weekly | fixed | 80% | 78.27% | 8.795 | 16.827 |
| weekly | fixed | 95% | 94.10% | 15.584 | 25.918 |
| weekly | rolling | 80% | 78.94% | 8.943 | 16.784 |
| weekly | rolling | 95% | 94.32% | 15.746 | 25.833 |
| horizon_total | fixed | 80% | 76.95% | 24.202 | 50.119 |
| horizon_total | fixed | 95% | 94.71% | 47.400 | 80.887 |
| horizon_total | rolling | 80% | 77.71% | 24.765 | 49.955 |
| horizon_total | rolling | 95% | 94.76% | 47.467 | 80.873 |

## Ridge: sensitivity to assumptions

| Scenario | Forecast-only loss | Buffered loss | Forecast-only fill rate | Buffered fill rate |
| --- | ---: | ---: | ---: | ---: |
| base | 11330.82 | 6164.76 | 81.90% | 90.75% |
| low_margin | 5938.30 | 3611.34 | 81.90% | 90.75% |
| high_margin | 18520.83 | 9569.32 | 81.90% | 90.75% |
| long_lead | 18540.75 | 17410.23 | 70.21% | 72.51% |
| high_holding | 12476.98 | 8386.40 | 81.90% | 90.75% |
| terminal_markdown | 16480.61 | 18476.23 | 81.90% | 90.75% |

## Interpretation and limits

- Loss is unfilled observed-sales proxy times assumed unit margin, plus holding costs, any extra shortage penalty and any terminal writeoff. Lost margin is an opportunity-cost proxy, not lost sales measured in the source dataset.
- Contribution uses filled-unit margin minus holding, penalties and writeoffs; opportunity loss is not deducted twice. Cash committed to inventory is a separate metric, not an additional full writeoff of unsold goods.
- Higher fill rate can require more stock and capital. The lowest cost depends on the assumed margin, holding rate and terminal inventory treatment. No policy is declared optimal for Walmart.
- Initial inventory is seven days of recent mean sales by default, with no initial pipeline. The longer-lead scenario retains this starting state, so early shortages may be unavoidable under every policy. Results do not describe steady-state inventory operations.
- Observed sales may be censored by historical stockouts. They are replayed as hypothetical demand; true unconstrained demand, margins, procurement costs and service constraints are unavailable.
- Selling-price references use completed pre-origin reporting weeks. Cold-start missing prices use a flagged historical median assumption. Imputation counts are exported in inventory_summary.csv.
- Independent episode totals are not a continuous business P&L. No order fees, capital/capacity limits, perishability or supplier uncertainty are modeled, except the explicit terminal-writeoff scenario.
- Interval coverage is empirical and pooled across products. Better overall coverage does not guarantee per-product coverage; inspect width and interval score as well.

## Reproduction and interactive use

With PYTHONPATH=src, run python scripts/run_planning.py and python scripts/summarize_planning.py. Saved outputs are under artifacts/planning. The app's expanded dataset shows preset cohort comparisons; select Ridge, the 28-day average or boosting with events/prices in windows 4-6 for a product replay. Margin, holding cost, initial cover and terminal write-down controls change only the selected-product replay, not the preset cohort table.

Scenario definitions:

```json
{
  "base": {
    "lead_days": 7,
    "review_days": 7,
    "initial_cover_days": 7,
    "margin": 0.3,
    "daily_holding_rate": 0.0005,
    "shortage_penalty": 0.0,
    "terminal_writeoff": 0.0,
    "service_quantile": 0.9
  },
  "low_margin": {
    "lead_days": 7,
    "review_days": 7,
    "initial_cover_days": 7,
    "margin": 0.15,
    "daily_holding_rate": 0.0005,
    "shortage_penalty": 0.0,
    "terminal_writeoff": 0.0,
    "service_quantile": 0.9
  },
  "high_margin": {
    "lead_days": 7,
    "review_days": 7,
    "initial_cover_days": 7,
    "margin": 0.5,
    "daily_holding_rate": 0.0005,
    "shortage_penalty": 0.0,
    "terminal_writeoff": 0.0,
    "service_quantile": 0.9
  },
  "long_lead": {
    "lead_days": 14,
    "review_days": 7,
    "initial_cover_days": 7,
    "margin": 0.3,
    "daily_holding_rate": 0.0005,
    "shortage_penalty": 0.0,
    "terminal_writeoff": 0.0,
    "service_quantile": 0.9
  },
  "high_holding": {
    "lead_days": 7,
    "review_days": 7,
    "initial_cover_days": 7,
    "margin": 0.3,
    "daily_holding_rate": 0.002,
    "shortage_penalty": 0.0,
    "terminal_writeoff": 0.0,
    "service_quantile": 0.9
  },
  "terminal_markdown": {
    "lead_days": 7,
    "review_days": 7,
    "initial_cover_days": 7,
    "margin": 0.3,
    "daily_holding_rate": 0.0005,
    "shortage_penalty": 0.0,
    "terminal_writeoff": 0.25,
    "service_quantile": 0.9
  }
}
```
<!-- end:inventory-planning -->

<!-- section:revenue-evaluation -->
# Revenue-weighted development results

Policy: `revenue_rmsse_v1`, specified in EVALUATION_POLICY.md before inspecting weighted rankings. Models and hyperparameters are unchanged. This is a sample-level product/store comparison, not full hierarchical M5 WRMSSE or measured profit improvement.

## What is measured

Each product/store weight is its share of evaluated-sample revenue over the 28 days before the forecast: daily units sold multiplied by the applicable historical weekly selling price. Weights are recalculated using only pre-origin information and shared by every model. Primary scores average six forecast-window weighted RMSSE values equally.

Bias (%) is the overall predicted-minus-actual unit total divided by actual units. Positive means overprediction and negative means underprediction. Bias is not split by product/department, and opposite errors can cancel. Weekly and horizon total MAE compare summed quantities, not daily errors.

## Sample seed 42

210 product/store series; 6 windows of 28 days, spaced 56 days apart. Price/volume weights use 28 prior days. No final-holdout values are scored.

| Model | Revenue-weighted RMSSE | Bias | Weekly total MAE (units) | Horizon total MAE (units) | Daily WAPE (secondary) |
| --- | --- | --- | --- | --- | --- |
| Ridge regression | 0.8241 | 5.10% | 3.284 | 9.345 | 87.06% |
| Poisson gradient boosting | 0.8295 | 9.00% | 3.267 | 9.259 | 87.89% |
| 28-day average | 0.8336 | 2.43% | 3.176 | 8.944 | 85.56% |
| Croston SBA (intermittent sales) | 0.8434 | 2.79% | 3.463 | 9.880 | 89.22% |
| Four-week weekday average | 0.9006 | 2.43% | 3.176 | 8.944 | 89.10% |
| Repeat last week | 1.1103 | 4.34% | 3.714 | 12.147 | 101.56% |
| Always zero (diagnostic) | 1.1922 | -100.00% | 7.152 | 28.609 | 100.00% |

Minimum valid RMSSE weight coverage across model/windows: 100.00%. Zero-revenue series/window weights: 122. Largest individual series weight in any window: 8.79%.

| Window | Forecast origin | Evaluation start | Evaluation end |
| --- | --- | --- | --- |
| 1 | 2015-06-21 | 2015-06-22 | 2015-07-19 |
| 2 | 2015-08-16 | 2015-08-17 | 2015-09-13 |
| 3 | 2015-10-11 | 2015-10-12 | 2015-11-08 |
| 4 | 2015-12-06 | 2015-12-07 | 2016-01-03 |
| 5 | 2016-01-31 | 2016-02-01 | 2016-02-28 |
| 6 | 2016-03-27 | 2016-03-28 | 2016-04-24 |

## Sample seed 43

210 product/store series; 6 windows of 28 days, spaced 56 days apart. Price/volume weights use 28 prior days. No final-holdout values are scored.

| Model | Revenue-weighted RMSSE | Bias | Weekly total MAE (units) | Horizon total MAE (units) | Daily WAPE (secondary) |
| --- | --- | --- | --- | --- | --- |
| Poisson gradient boosting | 0.8130 | 3.31% | 3.448 | 9.821 | 79.59% |
| 28-day average | 0.8261 | -3.38% | 3.395 | 9.976 | 78.59% |
| Ridge regression | 0.8263 | 5.76% | 3.640 | 10.640 | 82.03% |
| Croston SBA (intermittent sales) | 0.8306 | -0.39% | 3.669 | 10.970 | 82.21% |
| Four-week weekday average | 0.8812 | -3.38% | 3.395 | 9.976 | 81.74% |
| Repeat last week | 1.1092 | -0.62% | 3.954 | 13.200 | 94.60% |
| Always zero (diagnostic) | 1.2830 | -100.00% | 8.093 | 32.371 | 100.00% |

Minimum valid RMSSE weight coverage across model/windows: 100.00%. Zero-revenue series/window weights: 123. Largest individual series weight in any window: 9.85%.

| Window | Forecast origin | Evaluation start | Evaluation end |
| --- | --- | --- | --- |
| 1 | 2015-06-21 | 2015-06-22 | 2015-07-19 |
| 2 | 2015-08-16 | 2015-08-17 | 2015-09-13 |
| 3 | 2015-10-11 | 2015-10-12 | 2015-11-08 |
| 4 | 2015-12-06 | 2015-12-07 | 2016-01-03 |
| 5 | 2016-01-31 | 2016-02-01 | 2016-02-28 |
| 6 | 2016-03-27 | 2016-03-28 | 2016-04-24 |

## Sample sensitivity and limits

The samples contain 418 distinct product/store series in total, with 2 shared series. The samples are sensitivity checks, not independent replicates or a representative population-wide benchmark.

Lowest weighted score in seed 42: **Ridge regression**. Lowest weighted score in seed 43: **Poisson gradient boosting**. Ranking agreement or disagreement across two small samples does not establish statistical significance or a production winner.

Revenue importance captures both volume and selling price. It does not reveal purchase costs, margins, holding costs, spoilage, lost sales, stockouts or unconstrained demand. Both positive and negative forecast errors affect RMSSE, but a symmetric error score does not quantify asymmetric inventory costs. Inventory policy simulations require explicit cost and replenishment assumptions.

The final 25 April-22 May 2016 holdout remains unscored. Model tuning was not performed on these weighted scores. Broader full-data coverage, uncertainty evaluation and inventory simulation remain later steps.

## Reproduction

From the project directory, with PYTHONPATH pointing to src:

```powershell
python -m retail_planning backtest --sample-per-group 3 --learned-model --folds 6 --fold-stride-days 56 --seed 42
python -m retail_planning backtest --sample-per-group 3 --learned-model --folds 6 --fold-stride-days 56 --seed 43 --output-dir artifacts/m5_seed43
python scripts/summarize_evaluation.py
```

Run metadata records package versions, model settings, seeds and timing. Each output directory contains revenue_weights.csv (including historical window bounds), metrics_revenue_by_window.csv, metrics_overall.csv, weekly/horizon metrics, forecasts, development history and Ridge coefficients. Existing data-audit hashes identify the raw inputs.
<!-- end:revenue-evaluation -->

<!-- section:initial-results -->
# Initial real-data results

Snapshot: 29 December 2026. Development experiment, not a final benchmark.

## Data integrity

The full audit passed on `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv`:

- 30,490 product/store series, 3,049 products, 10 stores, 7 departments, 3 categories and 3 states.
- 1,941 observed sales days; 59,181,090 product/store/day observations.
- 6,841,121 weekly price records; no duplicate price keys or invalid unit sales detected.
- Every positive development-period sale has a weekly price record.
- Development history: 29 January 2011 through 24 April 2016.
- Reserved final holdout: 25 April through 22 May 2016. Integrity checked, but no summary of holdout sales or forecast scoring performed.
- 68.20% of development observations are zero; 59.62% after excluding days before each series' first observed positive sale. First observed sale is only a proxy for product availability. Zero sales do not identify stockouts or zero demand.

The machine-readable audit and source-file SHA-256 hashes are in `artifacts/m5/audit/audit.json`. Raw data stays outside version control.

## Experiment design

Three products sampled per store/department using seed 42: 210 series across all 70 groups. This sample is small and is not weighted to reproduce the full dataset's sales distribution.

| Forecast origin | Scored development window |
| --- | --- |
| 31 January 2016 | 1-28 February 2016 |
| 28 February 2016 | 29 February-27 March 2016 |
| 27 March 2016 | 28 March-24 April 2016 |

All methods forecast a complete 28-day window at once. Seasonal naive repeats the last observed week. Weekday mean uses four recent observations per weekday. Poisson boosting is trained globally on the sampled series' last 365 days at each origin. It uses static product/store categories, calendar features, lags, and trailing statistics. Future sales lags are filled by predictions, never by held-out observations. Prices, named events, and actual future sales are excluded from model features.

## Pooled results across development windows

| Model | MAE (units per product/day) | WAPE |
| --- | ---: | ---: |
| Poisson boosting | 0.9195 | 88.26% |
| Four-week weekday mean | 0.9427 | 90.48% |
| Seasonal naive | 1.0678 | 102.49% |

WAPE is total absolute error divided by total observed units. It can exceed 100%; it is not a percentage of incorrect predictions. Each model is evaluated on 17,640 product/day observations. Official M5 hierarchical WRMSSE is not computed in this release.

The learned model reduces pooled absolute error by about 2.5% versus the stronger weekday-mean baseline and 13.9% versus seasonal naive. This is a preliminary improvement, with substantial remaining error and no uncertainty estimate for the improvement.

## Error analysis and limitations

- Boosting loses to weekday mean in the first development fold (87.97% versus 87.51% WAPE), then improves in the next two.
- Boosting loses to weekday mean in both hobbies departments. The pooled improvement is not universal.
- Pooled predicted volume is 5.67% above actual volume for boosting, compared with 3.10% below for weekday mean. Lower absolute error does not imply better total-volume calibration.
- Product/day sales are sparse; aggregated weekly horizons and appropriate intermittent-sales baselines deserve examination.
- Sample size and three consecutive windows limit generalization. Broader sample/season testing and scale-aware metrics are required before portfolio headline claims.
- The current model supports at most 255 levels per categorical feature; broader sampling requires changing product encoding or model family.
- The final holdout remains reserved. Forecast intervals, replenishment simulation, and deployment are not complete.

## Reproduction

From the project directory in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:LOKY_MAX_CPU_COUNT = '4'
python -m retail_planning audit
python -m retail_planning backtest --sample-per-group 3 --learned-model
python -m pytest -q
python -m streamlit run app.py
```

Metrics, predictions, historical data excluding the reserved holdout, and model training metadata are generated in `artifacts/m5/`. Per-store, department, product, and horizon-week CSVs make the error analysis reproducible.
<!-- end:initial-results -->

<!-- section:model-comparison -->
# Seven-method development comparison

Snapshot: 29 December 2026. This extends the initial three-method experiment on the same 210 product/store series, seed 42, three 28-day development windows, and unchanged reserved holdout. No model is evaluated on the final 25 April-22 May 2016 block.

## What each method does

| Method | Plain-language explanation | Type |
| --- | --- | --- |
| Always zero | Predict zero every day; diagnostic only | Simple rule |
| 28-day average | Repeat the average of the latest 28 observed days | Simple rule |
| Seasonal naive | Repeat the latest seven-day pattern | Simple rule |
| Four-week weekday average | Average the latest four observations of each weekday | Simple rule |
| Croston SBA | Smooth positive sale sizes and gaps separately, then divide size by gap with a bias correction | Intermittent-sales statistical baseline |
| Ridge | Learn a regularized linear combination of sales-history and calendar features | Linear regression |
| Poisson boosting | Combine small decision trees with a count-compatible loss | Tree ensemble |

Croston SBA uses fixed alpha 0.1, with correction factor 0.95. Its first interval includes zeros preceding the first observed sale. It processes available pre-origin history and does not model weekdays or react to trailing zeros without a new positive sale. Reference: https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#crostonsba

Both learned models use the same underlying features, 365-day training windows, active-row filtering and recursive 28-day forecast strategy. Ridge one-hot encodes identifiers, weekday and month; standardizes numeric features using training data only; uses alpha 1.0 and clips negative predicted sales to zero. Boosting uses native categorical identifiers as before. These are different representations of the same available information. No prices or named events are included. Hyperparameters were fixed before this comparison; no scored-window tuning was performed.

## Pooled results

| Method | MAE (units) | WAPE | Mean RMSSE | Total volume bias |
| --- | ---: | ---: | ---: | ---: |
| **28-day average** | **0.9043** | **86.80%** | 0.7579 | -3.10% |
| Poisson boosting | 0.9195 | 88.26% | **0.7520** | +5.67% |
| Ridge regression | 0.9207 | 88.37% | 0.7727 | +1.48% |
| Croston SBA | 0.9209 | 88.39% | 0.7638 | -5.06% |
| Four-week weekday average | 0.9427 | 90.48% | 0.8196 | -3.10% |
| Always zero (diagnostic) | 1.0418 | 100.00% | 0.9068 | -100.00% |
| Seasonal naive | 1.0678 | 102.49% | 0.9964 | -4.47% |

Each model has 17,640 product/day predictions. WAPE is pooled absolute error divided by pooled actual units; it is not a percentage of wrong predictions. Mean RMSSE is the unweighted average across 630 product/window pairs. Each scale is the mean squared first difference of pre-origin sales, starting at the first positive observation. All 630 scales are valid here; the pipeline excludes and counts undefined scales rather than inserting arbitrary denominators. This is not official hierarchical M5 WRMSSE.

The 28-day average improves WAPE by 1.46 percentage points (about 1.65% relative absolute-error reduction) over boosting, and by 3.68 points (about 4.07% relative) over weekday averaging. Boosting's mean RMSSE is about 0.8% lower than the 28-day average. No uncertainty estimate for these improvements is established.

## Performance varies by period

| Model | 1-28 February WAPE | 29 February-27 March WAPE | 28 March-24 April WAPE |
| --- | ---: | ---: | ---: |
| 28-day average | **85.07%** | 90.08% | 85.18% |
| Croston SBA | 90.51% | **87.68%** | 86.96% |
| Ridge | 91.95% | 90.70% | **82.36%** |
| Poisson boosting | 87.97% | 91.12% | 85.62% |

No model wins all three windows. Preserve multiple candidates for further development testing.

## Interpretation

- Simpler methods are competitive: the 28-day average wins pooled WAPE, and Ridge is close to boosting.
- Weekday averaging and the 28-day average predict identical total volume over a 28-day horizon, but distribute it differently across days. Their WAPE difference suggests the estimated weekday pattern is adding noise on this sample; it does not establish that weekday patterns are generally unhelpful.
- Boosting has the best mean RMSSE, while the average has the best pooled RMSE and WAPE. The product-weighting and loss choice affect rankings.
- Ridge has the smallest absolute aggregate volume bias among the non-diagnostic methods, but its daily predictions are not uniformly best. Negative predictions were clipped in 55, 130 and 587 product/day forecasts across the three folds; this is part of its evaluated behavior.
- Every nonzero model has WAPE above 100% in both hobbies departments. The zero diagnostic therefore wins that absolute-error metric in those segments. This is a reason to examine sparse-sales behavior, scale-adjusted errors and inventory outcomes, not to recommend stocking nothing.
- A 210-series sample and three consecutive development windows do not establish which model generalizes best across the full dataset or other seasons. Current results do not justify deploying one model globally.

## Artifacts and reproduction

Run the README backtest command with `--sample-per-group 3 --learned-model`. It regenerates:

- `artifacts/m5/metrics_overall.csv`: pooled metrics, bias and mean RMSSE.
- `artifacts/m5/metrics.csv`: model/fold MAE and WAPE.
- `artifacts/m5/metrics_by_series_fold.csv`: training-only scales and RMSSE.
- Store, department, series and horizon-week CSVs.
- `artifacts/m5/ridge_coefficients.csv`: per-fold coefficients for inspection. Numeric coefficients are per training standard deviation; category coefficients use one-hot indicators. They are associations inside a correlated model, not causal effects.
- `artifacts/m5/metadata.json`: sampling, model descriptions, runtime versions, training settings and timing.

The app displays plain-language model names, method explanations, both WAPE and mean RMSSE, and Ridge coefficients for the selected fold. Final holdout scoring, uncertainty calibration and inventory simulation remain future milestones.
<!-- end:model-comparison -->

<!-- section:project-plan -->
# Portfolio project plan

Primary audience: data scientist / applied ML hiring teams. Build Walmart first and Uber second. Favor defensible experiments, error analysis, and a usable demo over infrastructure for its own sake.

## Work split

| Owner | Work | When |
| --- | --- | --- |
| Cheryl | Sign in to Kaggle, review/accept access terms, download and extract the three named M5 CSVs into data/raw | Completed |
| Cheryl | Confirm target roles and preferences for the business story | Data scientist / applied ML confirmed |
| Assistant | Data audit, SQL/analysis, features, baselines, learned models, uncertainty, evaluation, app, tests, documentation | Throughout |
| Cheryl | Review short explanations of key modeling choices and inspect the finished demo | At milestone reviews; no report-writing assignment |
| Cheryl | Provide GitHub account/repository destination when ready to publish | After local results and README are reviewable |
| Cheryl | Sign in to a hosting provider if a public deployment is wanted | At deployment; no paid service needed to begin |
| Assistant | Draft case study, resume bullets, architecture explanation, and interview questions using measured results | After evaluation |

Never send passwords, API tokens, or paid subscriptions to get started. Uber's official TLC downloads need no Kaggle account.

## Research and delivery gates

1. **Data and baselines (completed):** all 30,490 series audited, weekly price integrity and positive-sales price coverage checked, final 28 days reserved, seeded 210-series development sample covers every store/department group.
2. **Model experiment (started):** fixed `revenue_rmsse_v1` policy: primary product/store RMSSE weighted by pre-origin 28-day revenue; overall Bias (%) only; weekly/horizon totals and WAPE as supporting metrics. Seven unchanged methods are tested across six non-overlapping seasonal windows and two seeded samples. See the revenue-weighted results report for current outcomes rather than ranking by WAPE. Next: expand model encoding/full-data coverage, inspect sparse segments, and test feature ablations. No hyperparameter tuning on the new weighted scores.
3. **Uncertainty (started):** daily, weekly-total and 28-day-total scaled-residual intervals calibrated separately on development windows 1-3 and evaluated on 4-6, with coverage, width and interval score. The 700-series controlled feature experiment tests known events/SNAP schedules and prices from completed weeks (at least seven days old). See EXPANDED_DEVELOPMENT.md for measured outcomes. Next: inspect interval efficiency across sales-frequency groups; consider quantile models and separate calibration if current bounds are too wide or miss coverage. Daily bounds are not summed to produce aggregate bounds.
4. **Decision experiment (prototype completed):** forecast-only and prior-error-buffered periodic-review policies compared for three model candidates over three later development windows. Six explicit margin/lead-time/holding/write-down scenarios, stock-flow tests and interactive product controls are implemented. Sequential interval calibration is compared against the fixed baseline. See INVENTORY_SCENARIOS.md. Observed sales are hypothetical demand proxies; results are conditional simulations, not measured Walmart savings. No production-optimal policy is claimed.
5. **Product release:** historical playback, planner priorities, forecast inspection, inventory scenarios, API, data/model version metadata, automated checks, reproducible setup, short demo recording and case study. Serve precomputed samples for the public demo if full-data hosting is too expensive.

Release evidence: dated dataset manifest; validation report; experiment table against baselines; error analysis; untouched holdout report; simulator assumptions and sensitivity; one-command reproduction; application demo.

## Uber project queued

Proposed product: NYC ride cost and departure-time explorer, using official TLC High Volume FHV records with Uber identifier HV0003. Start with a bounded period and selected columns. Define base fare separately from fees. Use origin/destination zones and request-time information; completed trip miles/duration are excluded from pre-trip prediction features. Evaluate future periods and sparse routes, geographic errors, and interval reliability. Historical estimates are not live Uber quotes; completed rides do not reveal unmet demand or driver supply.

Official source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
<!-- end:project-plan -->

<!-- section:historical-setup -->
## Previous setup and milestone notes (historical)

# Retail Planning Workbench

A data science / applied ML portfolio project using Walmart M5 unit sales to investigate: **How can uncertainty-aware forecasts improve replenishment decisions under explicit inventory assumptions?**

Status: expanded 700-series feature experiments and interval evaluation are documented in `reports/EXPANDED_DEVELOPMENT.md`. The earlier two-sample revenue-weighted comparison is in `reports/REVENUE_WEIGHTED_RESULTS.md`, and the fixed policy is in `reports/EVALUATION_POLICY.md`. Earlier reports preserve historical snapshots. Synthetic fixtures remain a development aid. No final holdout, savings, or production-readiness claims yet.

## Quick start (PowerShell)

Run from this project directory. Your detected interpreter is `C:\Users\chery\anaconda3\python.exe`; the Windows `python` shortcut currently does not work.

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m retail_planning demo
python -m streamlit run app.py
```

Open the local URL Streamlit prints. When real M5 artifacts exist, the app opens on them; otherwise it opens the explicitly labeled synthetic demo.

On this machine, a local server launch encountered an inherited `SSLKEYLOGFILE` destination pointing at an inaccessible `aswMonFltProxy` device. If you encounter that specific `PermissionError`, run `Remove-Item Env:SSLKEYLOGFILE -ErrorAction SilentlyContinue` in the launch terminal, then retry. This clears that terminal's inherited TLS debug-log destination; certificate verification remains enabled. Automated app-render/interaction checks pass; a live loopback server could not be verified from the agent session.

For another computer, use Python 3.11+, create a virtual environment, and install `pip install -e ".[dev]"`. The detected Anaconda environment already has the dependencies needed for this milestone; no base-environment changes are required.

## Get the real data

1. Sign in at https://www.kaggle.com/competitions/m5-forecasting-accuracy/data and complete any required access/terms steps yourself.
2. Download and extract `calendar.csv`, `sell_prices.csv`, and `sales_train_evaluation.csv` into `data/raw/`. If only `sales_train_validation.csv` is available, the loader supports it instead. When both sales files exist, evaluation takes precedence.
3. Keep the original files unchanged. Do not publish raw competition data or account credentials. Downloading through the website requires no API token.
4. Run:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m retail_planning validate
python -m retail_planning audit
python -m retail_planning backtest --sample-per-group 3 --learned-model --folds 6 --fold-stride-days 56 --seed 42
python -m retail_planning backtest --sample-per-group 3 --learned-model --folds 6 --fold-stride-days 56 --seed 43 --output-dir artifacts/m5_seed43
python scripts/summarize_evaluation.py
python -m streamlit run app.py
```

The **M5 development subset** uses three randomly sampled products per store/department (seed 42), covering all 70 store/department groups with 210 series. This is a development sample, not a full-data benchmark or a population-weighted estimate. `--limit 200` remains available for a first-rows engineering check; do not use that biased subset for portfolio claims. The full audit checks `sell_prices.csv`, but the learned models deliberately exclude prices and event features pending availability assumptions and ablations. `--learned-model` runs both Ridge and Poisson boosting alongside the five rule/statistical baselines.

## Implemented

- Bounded wide-to-long M5 ingestion; finite nonnegative integer sales, identifiers, date continuity, and calendar joins validated.
- Seasonal naive, four-week weekday mean, 28-day average, always-zero diagnostic, and Croston SBA intermittent-sales baselines.
- Ridge regression: one-hot categories, training-only numeric standardization, fixed alpha 1.0, negative forecasts clipped to zero, with per-fold coefficients exported for inspection.
- Global histogram gradient boosting with Poisson loss; trailing sales features, static categories, and calendar features. Fixed-origin recursive predictions use their own predictions for future lags.
- Full-file sales/calendar/price audit, file hashes, and observed positive-sales price coverage checks.
- Reproducible stratified sampling across stores and departments.
- Configurable non-overlapping fixed-origin windows, including six 28-day windows spaced 56 days apart and a second seed for sample sensitivity. No within-window actuals enter predictions.
- MAE and WAPE per model/fold, with undefined WAPE for zero-total-sales windows.
- Primary revenue-weighted product/store RMSSE with weights from each origin's preceding 28-day revenue. Undefined positive-weight scales invalidate a window score instead of silently redistributing their weights. Weight coverage is reported.
- Overall Bias (%) with no segmented bias reporting. Positive is overprediction and negative is underprediction. Weekly and complete-horizon total MAE/RMSE measure planning quantities.
- Supporting daily MAE/WAPE/RMSE, unweighted mean series/fold RMSSE, and magnitude-error breakdowns by store, department, product and horizon week.
- Historical viewer with model, store, series, fold selection and forecast export.
- Synthetic demo generation and regression checks for leakage, time alignment, and invalid input.

## Evaluation contract

This milestone's windows are development backtests, not a final held-out benchmark. The CLI reserves the final 28 days automatically and excludes them from exported history, backtests, and the viewer. Use earlier rolling folds for model selection. Recompute features, scaling, weights, and uncertainty calibration using only information available at each origin. Forecast 28 days at once; future prices require an explicit availability assumption. Keep final holdout results separate from development results.

Primary score: revenue-weighted RMSSE at product/store level, normalized within the evaluated sample for each window, then averaged equally over windows. WAPE is secondary. Neither this sample score nor unweighted mean RMSSE is official hierarchical M5 WRMSSE. Revenue is observed units times selling price, not profit. Overall Bias (%) can cancel opposite errors and therefore accompanies the magnitude-error score. Summed subset forecasts must never be labeled whole-store forecasts. See the fixed evaluation policy for exact definitions and future inventory-cost assumptions.

## Next milestones

### Inventory planning and sequential calibration

```powershell
$env:PYTHONPATH = "$PWD\src"
python scripts/run_planning.py
python scripts/summarize_planning.py
```

The simulator reviews stock every seven days, accounts for pending receipts and lead times, and compares forecast-only replenishment against a prior-error safety buffer. It replays observed sales as hypothetical demand across independent 28-day episodes. Six named scenarios vary margin, lead time, holding cost and terminal stock write-down. See `reports/INVENTORY_SCENARIOS.md`; scenario definitions and records are in `artifacts/planning`.

The expanded app shows cohort results and a selected-product replay for Ridge, the 28-day average and boosting with events/prices in windows 4-6. Controls change assumed margin, holding rate, starting cover and terminal write-down for the selected replay. Cohort tables retain their named-preset settings. Prices use completed historical weeks, with any cold-start fallback flagged. Unsold goods remain assets except explicit write-downs; inventory cash committed is separate from the opportunity/holding-loss measure.

Sequential interval calibration adds only forecast windows completed before each new origin and is compared with fixed calibration. It may improve empirical coverage while increasing width; it is not a per-product guarantee.

### Expanded features and prediction intervals

```powershell
$env:PYTHONPATH = "$PWD\src"
python scripts/run_development.py
python scripts/summarize_development.py
```

This evaluates 700 product/store series across the same six windows. The controlled boosting variants add event-type/SNAP flags, lagged price, or both. Since prices are weekly averages, price features are at least seven days old, using completed reporting weeks. Future feature prices stay frozen at that historical reference. Boosting hashes item identifiers into 128 categorical buckets when the vocabulary exceeds its 255-category limit; all expanded boosting variants share this encoding.

Residual intervals use windows 1-3 for calibration and windows 4-6 for empirical evaluation. Daily, weekly-total and 28-day-total ranges are calibrated separately; daily endpoints are not summed. The app's **Expanded sample and feature experiments** dataset includes interval plots and coverage/width/interval-score tables and becomes the default when available. See `reports/EXPANDED_DEVELOPMENT.md` for outcomes and assumptions. These intervals do not claim guaranteed per-product or joint-path coverage. Outputs are in `artifacts/expanded`; raw data and the final holdout remain unchanged.

See `PROJECT_PLAN.md` for owners and delivery gates. Future forecast serving, final frozen-method holdout evaluation and public deployment remain pending. Initial intervals use historical residual calibration; more efficient quantile-based intervals and calibration checks by sales frequency remain potential improvements. Both learned models fit on the same last 365 days before each origin, with feature lags computed from earlier history and identical training-row filtering. The final holdout stays reserved until a complete approach is frozen.

## Checks

```powershell
python -m pytest -q
```

Data source: M5 Forecasting - Accuracy, Kaggle / University of Nicosia; sales supplied by Walmart. See the competition's current rules for permitted use. This is an independent educational project, not affiliated with Walmart.
<!-- end:historical-setup -->


<!-- section:employee-planner -->
## Employee planning interface

The main screen uses Store, Category and Item to review. Category choices are Food, Household and Leisure (the display name for the original M5 HOBBIES category). Anonymous numbered subgroups are combined within each category and kept only in details, exports and backend analysis. Food views contain 30 sampled items per store; Household and Leisure contain 20 each.

Items have neutral display aliases such as Food item 001. Aliases are generated from the complete original product catalog, not the visible store or sample, so the same product retains its label across stores and samples. Distinct products with identical trailing item numbers in different anonymous subgroups get distinct aliases. They are identifiers, not invented names or inferred types such as dairy or frozen food. Original item, subgroup and series codes remain in exports/details.

The item view shows recent sales, upcoming estimates and a draft stock plan. On-hand stock starts blank. Incoming units are entered manually and should arrive by the next delivery. The plan covers delivery time plus a seven-day review period, subtracts pending units and optionally adds extra cover based on earlier forecast errors. This is not an economically optimized recommendation or a promised service level, and it places no order.

The cream-and-green interface keeps research tables and model terminology out of the employee workflow. All methodology, evaluation and limitations remain in this README. The data is a historical May-June 2016 demonstration with selected items, not a live inventory feed.

Run python scripts/prepare_planner.py with PYTHONPATH=src after finalization to regenerate compact Parquet views. Models and frozen evaluation results are unchanged.
<!-- end:employee-planner -->
