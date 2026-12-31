"""Plain-language model descriptions shared with exported application metadata."""
MODEL_GUIDE = {
    "zero": {"label": "Always zero (diagnostic)", "family": "Diagnostic rule",
             "description": "Predict no sales every day. Checks how much a daily error metric rewards zeros; not an inventory recommendation."},
    "mean_28": {"label": "28-day average", "family": "Simple rule",
                "description": "Average the last 28 observed days and use that same number for every future day."},
    "seasonal_naive": {"label": "Repeat last week", "family": "Simple rule",
                       "description": "Repeat the latest observed seven-day sales pattern throughout the forecast window."},
    "weekday_mean": {"label": "Four-week weekday average", "family": "Simple rule",
                     "description": "Average the last four Mondays for future Mondays, and do the same for each weekday."},
    "croston_sba": {"label": "Croston SBA (intermittent sales)", "family": "Statistical baseline",
                    "description": "Smooth positive sale sizes and gaps between sales separately; divide size by gap and apply a bias correction. Fixed smoothing factor 0.1; no weekday effects."},
    "ridge": {"label": "Ridge regression", "family": "Linear regression",
              "description": "Learn a regularized weighted sum of sales-history and calendar features. Categories are one-hot encoded; numeric features standardized using training data only. Negative predictions are clipped to zero."},
    "poisson_boosting": {"label": "Poisson gradient boosting", "family": "Tree ensemble",
                         "description": "Combine small decision trees using an objective suited to nonnegative sales counts. Forecasts use predicted sales for future lagged inputs."},
}
