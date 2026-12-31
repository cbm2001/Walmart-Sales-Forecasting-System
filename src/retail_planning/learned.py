"""Global learned regressors with recursive, fixed-origin forecasts."""
import time
import zlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

STATIC = ["store_id", "dept_id", "cat_id", "state_id", "item_id"]
FEATURE_NAMES = STATIC + ["weekday", "month", "day_of_month", "year_sin", "year_cos",
    "lag_1", "lag_7", "lag_14", "lag_28", "mean_7", "mean_28", "std_28",
    "zero_fraction_28", "weekday_mean_4"]


def calendar_features(dates: pd.DatetimeIndex) -> np.ndarray:
    weekday = dates.dayofweek.to_numpy()
    dayofyear = dates.dayofyear.to_numpy()
    return np.column_stack([weekday, dates.month, dates.day,
                            np.sin(2 * np.pi * dayofyear / 365.25),
                            np.cos(2 * np.pi * dayofyear / 365.25)])


def features(values: np.ndarray, day: int, static: np.ndarray, calendar: np.ndarray) -> np.ndarray:
    recent = values[:, day - 28:day]
    return np.column_stack([static, np.tile(calendar[day], (len(values), 1)),
                            values[:, day - 1], values[:, day - 7],
                            values[:, day - 14], values[:, day - 28],
                            recent[:, -7:].mean(axis=1), recent.mean(axis=1),
                            recent.std(axis=1), (recent == 0).mean(axis=1),
                            values[:, [day - 7, day - 14, day - 21, day - 28]].mean(axis=1)])


def recursive_forecast(history: pd.DataFrame, horizon: int = 28, train_days: int = 365,
                       max_iter: int = 100, model_name: str = "poisson_boosting",
                       ridge_alpha: float = 1.0, external: pd.DataFrame | None = None,
                       bundle_path=None) -> tuple[pd.DataFrame, dict]:
    """Only historical observations enter fit; all later lags come from predictions."""
    if horizon < 1 or train_days < 1:
        raise ValueError("horizon and train_days must be positive")
    started = time.perf_counter()
    wide = history.pivot(index="id", columns="date", values="units").sort_index(axis=1)
    if wide.isna().any().any() or len(wide.columns) < 29:
        raise ValueError("Need complete daily histories with at least 29 days")
    dates = pd.DatetimeIndex(wide.columns)
    if not dates.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("History must have contiguous daily dates")
    identifiers = history.drop_duplicates("id").set_index("id").loc[wide.index]
    static_columns = []
    category_levels = {}
    hashed_item = False
    for column in STATIC:
        codes, levels = pd.factorize(identifiers[column], sort=True)
        if model_name == "poisson_boosting" and len(levels) > 255:
            if column != "item_id":
                raise ValueError(f"Too many categories for {column}")
            codes = identifiers[column].map(lambda item: zlib.crc32(str(item).encode()) % 128).to_numpy()
            hashed_item = True
        static_columns.append(codes)
        category_levels[column] = list(levels)
    static = np.column_stack(static_columns)
    all_dates = pd.date_range(dates[0], periods=len(dates) + horizon)
    calendar = calendar_features(all_dates)
    feature_names = list(FEATURE_NAMES)
    extras = None
    if external is not None:
        extra_columns = [c for c in external if c not in ["id", "date"]]
        feature_names += extra_columns
        aligned = pd.MultiIndex.from_product([wide.index, all_dates], names=["id", "date"])
        extra_frame = external.set_index(["id", "date"]).reindex(aligned)[extra_columns]
        if extra_frame.isna().any().any() or not np.isfinite(extra_frame.to_numpy()).all():
            raise ValueError("External features must cover each series/date with finite values")
        extras = extra_frame.to_numpy().reshape(len(wide), len(all_dates), len(extra_columns))
    def design(day):
        base = features(values, day, static, calendar)
        return np.column_stack([base, extras[:, day, :]]) if extras is not None else base
    values = np.full((len(wide), len(all_dates)), np.nan)
    values[:, :len(dates)] = wide.to_numpy(dtype=float)
    start = max(28, len(dates) - train_days)
    x_train = np.vstack([design(day) for day in range(start, len(dates))])
    y_train = values[:, start:len(dates)].T.ravel()
    # Do not let pre-launch zero padding dominate the fitted model.
    active = np.maximum.accumulate(values[:, :len(dates)] > 0, axis=1)
    keep = active[:, start:len(dates)].T.ravel()
    if not keep.any() or y_train[keep].sum() <= 0:
        raise ValueError("No positive active training sales")
    if model_name == "poisson_boosting":
        model = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.08, max_iter=max_iter,
            max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0,
            categorical_features=list(range(len(STATIC))), early_stopping=False, random_state=42)
    elif model_name == "ridge":
        # Identifiers and weekdays/months are categories, not ordered measurements.
        categorical = list(range(len(STATIC) + 2))
        numerical = list(range(len(STATIC) + 2, len(feature_names)))
        preprocessing = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", StandardScaler(), numerical)], sparse_threshold=1.0)
        model = Pipeline([("preprocess", preprocessing),
                          ("regression", Ridge(alpha=ridge_alpha, solver="lsqr", tol=1e-7, max_iter=3000))])
    else:
        raise ValueError(f"Unknown learned model: {model_name}")
    negative_count = 0
    with threadpool_limits(limits=4):
        model.fit(x_train[keep], y_train[keep])
        if bundle_path is not None:
            if external is not None or model_name != "ridge":
                raise ValueError("Saved serving bundles currently support plain Ridge only")
            import joblib
            import sklearn
            from pathlib import Path
            Path(bundle_path).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"format_version":1,"model":model,"static":static,"tail":wide.to_numpy(dtype=float)[:,-28:],
                "ids":list(wide.index),"origin":str(dates[-1].date()),"features":feature_names,
                "sklearn_version":sklearn.__version__,"model_name":model_name},bundle_path)
        for day in range(len(dates), len(all_dates)):
            raw = model.predict(design(day))
            negative_count += int((raw < 0).sum())
            values[:, day] = np.maximum(raw, 0)
    forecasts = pd.DataFrame(values[:, len(dates):], index=wide.index, columns=all_dates[len(dates):])
    predictions = forecasts.rename_axis(index="id", columns="date").stack().rename("prediction").reset_index()
    metadata = {"training_rows": int(keep.sum()), "training_days": len(dates) - start,
                "seconds": round(time.perf_counter() - started, 3),
                "model": model_name, "features": feature_names, "item_hash_buckets": 128 if hashed_item else None,
                "price_features": "last_known_price" in feature_names,
                "event_features": any(name.startswith("event_") for name in feature_names),
                "negative_forecasts_clipped": negative_count,
                "prediction_strategy": "recursive; no observed within-horizon sales"}
    if model_name == "poisson_boosting":
        metadata["iterations"] = max_iter
    else:
        metadata["ridge_alpha"] = ridge_alpha
        metadata["ridge_intercept"] = float(model.named_steps["regression"].intercept_)
        metadata["numeric_coefficient_scale"] = "per training standard deviation; categories are one-hot"
        names = model.named_steps["preprocess"].get_feature_names_out(feature_names)
        coefficients = []
        for name, coefficient in zip(names, model.named_steps["regression"].coef_):
            label = str(name)
            for column, levels in category_levels.items():
                prefix = f"categories__{column}_"
                if label.startswith(prefix):
                    label = f"{column}={levels[int(float(label[len(prefix):]))]}"
                    break
            coefficients.append({"feature": label, "coefficient": float(coefficient)})
        metadata["coefficients"] = coefficients
    return predictions, metadata


def learned_backtest(development: pd.DataFrame, baseline_predictions: pd.DataFrame,
                     train_days: int = 365,
                     models: tuple[str, ...] = ("poisson_boosting", "ridge")) -> tuple[pd.DataFrame, list[dict]]:
    results, timings = [], []
    templates = baseline_predictions[baseline_predictions.model == "seasonal_naive"]
    for fold, template in templates.groupby("fold"):
        origin = template.origin.iloc[0]
        horizon = template.date.nunique()
        historical = development[development.date <= origin]
        for model_name in models:
            forecast, metadata = recursive_forecast(historical, horizon, train_days, model_name=model_name)
            result = template.drop(columns="prediction").merge(forecast, on=["id", "date"], validate="one_to_one")
            if len(result) != len(template):
                raise ValueError("Learned model did not return every required forecast")
            result["model"] = model_name
            results.append(result)
            timings.append(dict(metadata, fold=int(fold), origin=str(origin.date())))
    return pd.concat(results, ignore_index=True), timings
