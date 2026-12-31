import pandas as pd
import pytest
from retail_planning.data import make_demo
from retail_planning.audit import audit


def fixture_files(folder):
    make_demo(folder)
    calendar = pd.read_csv(folder / "calendar.csv", parse_dates=["date"])
    calendar["wm_yr_wk"] = 100 + calendar.index // 7
    calendar["wday"] = calendar.date.dt.dayofweek + 1
    calendar["month"] = calendar.date.dt.month
    calendar["year"] = calendar.date.dt.year
    calendar.to_csv(folder / "calendar.csv", index=False)
    identifiers = pd.read_csv(folder / "sales_train_validation.csv", usecols=["store_id", "item_id"])
    prices = identifiers.merge(calendar[["wm_yr_wk"]].drop_duplicates(), how="cross")
    prices["sell_price"] = 1.25
    prices.to_csv(folder / "sell_prices.csv", index=False)


def test_full_audit_and_price_coverage(tmp_path):
    fixture_files(tmp_path)
    report = audit(tmp_path, tmp_path / "audit")
    assert report["integrity"] == "passed"
    assert report["series"] == 12
    assert report["development_days"] == 168
    assert report["positive_development_sales_missing_price"] == 0
    prices = pd.read_csv(tmp_path / "sell_prices.csv")
    prices = prices[prices.wm_yr_wk != 100]
    prices.to_csv(tmp_path / "sell_prices.csv", index=False)
    with pytest.raises(ValueError, match="lack weekly prices"):
        audit(tmp_path, tmp_path / "invalid")


def test_audit_rejects_duplicate_weekly_prices(tmp_path):
    fixture_files(tmp_path)
    prices = pd.read_csv(tmp_path / "sell_prices.csv")
    pd.concat([prices, prices.iloc[[0]]]).to_csv(tmp_path / "sell_prices.csv", index=False)
    with pytest.raises(ValueError, match="Duplicate store/item/week"):
        audit(tmp_path, tmp_path / "invalid")
