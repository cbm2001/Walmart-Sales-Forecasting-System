"""Full-file integrity audit; sales summaries exclude the reserved final holdout."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import KEYS, sales_file


def audit(folder: Path, output: Path, holdout_days: int = 28) -> dict:
    sales_path = sales_file(folder)
    calendar = pd.read_csv(folder / "calendar.csv")
    required = {"d", "date", "wm_yr_wk", "wday", "month", "year"}
    if not required.issubset(calendar.columns):
        raise ValueError(f"Calendar missing columns: {sorted(required - set(calendar.columns))}")
    calendar["date"] = pd.to_datetime(calendar.date, errors="raise")
    if calendar[list(required)].isna().any().any() or calendar.d.duplicated().any() or calendar.date.duplicated().any():
        raise ValueError("Calendar has missing keys or duplicated days/dates")
    calendar = calendar.sort_values("date")
    if not calendar.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Calendar is not daily/contiguous")
    headers = pd.read_csv(sales_path, nrows=0).columns
    days = sorted([c for c in headers if c.startswith("d_") and c[2:].isdigit()], key=lambda c: int(c[2:]))
    if not set(KEYS).issubset(headers) or len(days) <= holdout_days or holdout_days < 1:
        raise ValueError("Invalid sales schema or holdout length")
    mapping = calendar.set_index("d").reindex(days)
    if mapping.date.isna().any() or not mapping.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Sales days do not map to a contiguous calendar")
    development_days = days[:-holdout_days]
    summaries, identifiers = [], []
    for chunk in pd.read_csv(sales_path, chunksize=500):
        if chunk[KEYS].isna().any().any():
            raise ValueError("Missing sales identifiers")
        values = chunk[days].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValueError("Invalid unit sales")
        dev = values[:, :len(development_days)]
        active = np.maximum.accumulate(dev > 0, axis=1)
        summary = chunk[KEYS].copy()
        summary["development_units"] = dev.sum(axis=1).astype("int64")
        summary["zero_days"] = (dev == 0).sum(axis=1)
        summary["active_days"] = active.sum(axis=1)
        summary["active_zero_days"] = (active & (dev == 0)).sum(axis=1)
        summaries.append(summary)
        identifiers.append(chunk[KEYS])
    series = pd.concat(summaries, ignore_index=True)
    ids = pd.concat(identifiers, ignore_index=True)
    if ids.id.duplicated().any() or ids.duplicated(["store_id", "item_id"]).any():
        raise ValueError("Duplicate series or store/item pairs")
    known_pairs = set(zip(ids.store_id, ids.item_id))
    pair_codes = {pair: i for i, pair in enumerate(sorted(known_pairs))}
    weeks = sorted(calendar.wm_yr_wk.unique())
    week_codes = {week: i for i, week in enumerate(weeks)}
    price_rows = 0
    encoded_keys = []
    for prices in pd.read_csv(folder / "sell_prices.csv", chunksize=200_000):
        columns = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
        if not set(columns).issubset(prices.columns) or prices[columns].isna().any().any():
            raise ValueError("Prices missing required fields")
        values = prices.sell_price.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Prices must be finite and positive")
        pairs = list(zip(prices.store_id, prices.item_id))
        if any(p not in pair_codes for p in pairs) or not prices.wm_yr_wk.isin(weeks).all():
            raise ValueError("Prices reference unknown product/store or calendar week")
        encoded_keys.append(np.array([pair_codes[p] for p in pairs], dtype=np.int64) * len(weeks)
                            + prices.wm_yr_wk.map(week_codes).to_numpy(dtype=np.int64))
        price_rows += len(prices)
    encoded = np.concatenate(encoded_keys)
    if len(np.unique(encoded)) != price_rows:
        raise ValueError("Duplicate store/item/week price keys")
    # Validate that each observed positive development sale has a matching weekly price.
    coverage_failures = 0
    dev_weeks = mapping.wm_yr_wk.iloc[:-holdout_days].map(week_codes).to_numpy(dtype=np.int64)
    price_present = np.zeros(len(pair_codes) * len(weeks), dtype=bool)
    price_present[encoded] = True
    for chunk in pd.read_csv(sales_path, chunksize=500):
        dev = chunk[development_days].to_numpy(dtype=float)
        pair = np.array([pair_codes[p] for p in zip(chunk.store_id, chunk.item_id)], dtype=np.int64)
        needed = (pair[:, None] * len(weeks) + dev_weeks[None, :])[dev > 0]
        coverage_failures += int((~price_present[needed]).sum())
    if coverage_failures:
        raise ValueError(f"{coverage_failures} positive development sales lack weekly prices")
    files = []
    for path in [sales_path, folder / "calendar.csv", folder / "sell_prices.csv"]:
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        files.append({"name": path.name, "bytes": path.stat().st_size, "sha256": digest})
    result = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "sales_file": sales_path.name, "series": len(series), "items": int(ids.item_id.nunique()),
              "stores": int(ids.store_id.nunique()), "departments": int(ids.dept_id.nunique()),
              "categories": int(ids.cat_id.nunique()), "states": int(ids.state_id.nunique()),
              "observed_days": len(days), "sales_observations": len(series) * len(days),
              "development_days": len(development_days), "development_start": str(mapping.date.iloc[0].date()),
              "development_end": str(mapping.date.iloc[-holdout_days - 1].date()),
              "holdout_start": str(mapping.date.iloc[-holdout_days].date()), "holdout_days": holdout_days,
              "development_zero_fraction": float(series.zero_days.sum() / (len(series) * len(development_days))),
              "active_development_zero_fraction": float(series.active_zero_days.sum() / series.active_days.sum()),
              "all_zero_development_series": int((series.development_units == 0).sum()),
              "price_rows": price_rows, "positive_development_sales_missing_price": coverage_failures,
              "integrity": "passed", "files": files,
              "notes": ["Holdout sales values checked for integrity only, not summarized or scored.",
                        "Zeros before first observed sale excluded from active-zero fraction; first sale is only a proxy for availability.",
                        "Missing prices on zero-sales days are not assumed errors."]}
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    series.to_csv(output / "development_series_summary.csv", index=False)
    return result
