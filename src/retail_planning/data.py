"""Read a bounded M5 subset without melting the entire competition dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def sales_file(folder: Path) -> Path:
    candidates = [folder / f"sales_train_{suffix}.csv" for suffix in ["evaluation", "validation"]]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"Place sales_train_evaluation.csv or sales_train_validation.csv in {folder}")
    return path


def load_sales(folder: Path, limit: int = 200, sample_per_group: int | None = None,
               seed: int = 42) -> pd.DataFrame:
    if limit < 1:
        raise ValueError("limit must be positive")
    sales_path = sales_file(folder)
    if sample_per_group is None:
        wide = pd.read_csv(sales_path, nrows=limit)
    else:
        if sample_per_group < 1:
            raise ValueError("sample-per-group must be positive")
        identifiers = pd.read_csv(sales_path, usecols=KEYS)
        selected = identifiers.groupby(["store_id", "dept_id"], group_keys=False).sample(
            n=sample_per_group, random_state=seed).index
        # CSV row 0 is the header; skip all unselected data rows before parsing.
        keep = set(selected + 1)
        wide = pd.read_csv(sales_path, skiprows=lambda row: row != 0 and row not in keep)
    missing = set(KEYS) - set(wide.columns)
    if missing:
        raise ValueError(f"Sales file missing columns: {sorted(missing)}")
    if wide.empty or wide[KEYS].isna().any().any() or wide.id.duplicated().any():
        raise ValueError("Sales must contain non-null, unique series and non-null identifiers")
    days = sorted([c for c in wide if c.startswith("d_") and c[2:].isdigit()], key=lambda c: int(c[2:]))
    if not days:
        raise ValueError("No d_1, d_2, ... sales columns found")
    values = wide[days].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Unit sales must be finite nonnegative integers")
    calendar = pd.read_csv(folder / "calendar.csv", usecols=["d", "date"])
    if calendar.d.isna().any() or calendar.d.duplicated().any():
        raise ValueError("Calendar day keys must be non-null and unique")
    calendar["date"] = pd.to_datetime(calendar.date, errors="raise")
    if calendar.date.isna().any() or calendar.date.duplicated().any():
        raise ValueError("Calendar dates must be non-null and unique")
    long = wide.melt(id_vars=KEYS, value_vars=days, var_name="d", value_name="units")
    long = long.merge(calendar, on="d", how="left", validate="many_to_one")
    if long.date.isna().any():
        raise ValueError("Sales day missing from calendar")
    dates = long.date.drop_duplicates().sort_values()
    if not dates.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Sales calendar must be daily and contiguous")
    long["units"] = pd.to_numeric(long.units)
    return long.sort_values(["id", "date"]).reset_index(drop=True)


def make_demo(folder: Path) -> None:
    """Synthetic fixtures only; never represent these as Walmart observations."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=196)
    day_keys = [f"d_{i + 1}" for i in range(len(dates))]
    calendar = pd.DataFrame({"d": day_keys, "date": dates, "wm_yr_wk": 1000 + np.arange(len(dates)) // 7})
    calendar.to_csv(folder / "calendar.csv", index=False)
    rows = []
    for i in range(12):
        store = f"DEMO_STORE_{i // 4 + 1}"
        item = f"DEMO_ITEM_{i % 4 + 1}"
        seasonal = np.where(dates.dayofweek >= 5, 1.5, 1.0)
        units = rng.poisson((i % 4 + 1) * 3 * seasonal)
        rows.append(dict(zip(KEYS, [f"{item}_{store}", item, "DEMO_DEPT", "DEMO_CATEGORY", store, "DEMO_STATE"])) | dict(zip(day_keys, units)))
    pd.DataFrame(rows).to_csv(folder / "sales_train_validation.csv", index=False)
    identifiers = pd.DataFrame(rows)[["store_id", "item_id"]]
    prices = identifiers.merge(calendar[["wm_yr_wk"]].drop_duplicates(), how="cross")
    prices["sell_price"] = prices.item_id.str.extract(r"(\d+)$")[0].astype(float) + 1
    prices.to_csv(folder / "sell_prices.csv", index=False)
