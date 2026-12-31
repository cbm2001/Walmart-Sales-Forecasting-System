"""Periodic-review stock simulation under explicit, hypothetical cost assumptions."""
from dataclasses import dataclass, asdict
import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scenario:
    lead_days: int = 7
    review_days: int = 7
    initial_cover_days: int = 7
    margin: float = 0.30
    daily_holding_rate: float = 0.0005
    shortage_penalty: float = 0.0
    terminal_writeoff: float = 0.0
    service_quantile: float = 0.90

    def validate(self):
        if self.lead_days < 1 or self.review_days < 1 or self.initial_cover_days < 0:
            raise ValueError("Lead/review must be positive and initial coverage nonnegative")
        if not 0 <= self.margin < 1 or not 0 <= self.terminal_writeoff <= 1:
            raise ValueError("Invalid margin or terminal writeoff")
        if self.daily_holding_rate < 0 or self.shortage_penalty < 0 or not 0 < self.service_quantile < 1:
            raise ValueError("Invalid cost or service quantile")


def simulate(demand, forecast, recent_mean, selling_price, scenario=Scenario(), buffers=None):
    """Receipts, review/order, demand, then holding cost each day. No demand enters orders."""
    scenario.validate()
    demand, forecast = np.asarray(demand, dtype=float), np.asarray(forecast, dtype=float)
    if demand.shape != forecast.shape or demand.ndim != 1 or not len(demand):
        raise ValueError("Demand and forecast must be equally sized one-dimensional arrays")
    if not np.isfinite(demand).all() or not np.isfinite(forecast).all() or (demand < 0).any() or (forecast < 0).any():
        raise ValueError("Demand and forecasts must be finite and nonnegative")
    if not np.isfinite([recent_mean, selling_price]).all() or recent_mean < 0 or selling_price <= 0:
        raise ValueError("Invalid historical mean or selling price")
    on_hand = float(math.ceil(recent_mean * scenario.initial_cover_days))
    initial = on_hand
    unit_cost = selling_price * (1 - scenario.margin)
    arrivals = np.zeros(len(demand))
    rows = []
    for day in range(len(demand)):
        receipt = arrivals[day]
        on_hand += receipt
        order = 0
        arrival_day = day + scenario.lead_days
        if day % scenario.review_days == 0 and arrival_day < len(demand):
            end = min(day + scenario.lead_days + scenario.review_days, len(demand))
            extra = 0.0 if buffers is None else float(buffers.get(day, 0))
            if not np.isfinite(extra) or extra < 0:
                raise ValueError("Safety buffers must be finite and nonnegative")
            target = math.ceil(forecast[day:end].sum() + extra)
            position = on_hand + arrivals[day + 1:].sum()
            order = max(0, math.ceil(target - position))
            arrivals[arrival_day] += order
        available = on_hand
        filled = min(on_hand, demand[day])
        lost = demand[day] - filled
        on_hand -= filled
        holding = on_hand * unit_cost * scenario.daily_holding_rate
        rows.append({"day": day, "demand": demand[day], "forecast": forecast[day], "received": receipt,
            "ordered": order, "available": available, "filled": filled, "lost_units": lost,
            "ending_stock": on_hand, "holding_cost": holding})
    path = pd.DataFrame(rows)
    lost_margin = path.lost_units.sum() * selling_price * scenario.margin
    penalty = path.lost_units.sum() * scenario.shortage_penalty
    writeoff = on_hand * unit_cost * scenario.terminal_writeoff
    holding = path.holding_cost.sum()
    result = {"demand_units": float(demand.sum()), "filled_units": float(path.filled.sum()),
        "lost_units": float(path.lost_units.sum()), "fill_rate": float(path.filled.sum() / demand.sum()) if demand.sum() else np.nan,
        "initial_stock": initial, "ending_stock": on_hand, "mean_ending_stock": float(path.ending_stock.mean()),
        "ordered_units": float(path.ordered.sum()), "holding_cost": float(holding),
        "lost_margin": float(lost_margin), "shortage_penalty_cost": float(penalty), "terminal_writeoff_cost": float(writeoff),
        "simulated_loss": float(lost_margin + holding + penalty + writeoff),
        "simulated_contribution": float(path.filled.sum() * selling_price * scenario.margin - holding - penalty - writeoff),
        "inventory_cash_committed": float((initial + path.ordered.sum()) * unit_cost)}
    return path, result


def safety_buffers(prior_forecasts, history, origin, scenario, means=None):
    """One-sided positive residual quantiles for each review's protection-period total."""
    scenario.validate()
    ends = prior_forecasts.groupby(["id", "fold"], observed=True).date.max().reset_index()
    prior = prior_forecasts.merge(ends.loc[ends.date <= origin, ["id", "fold"]], on=["id", "fold"], validate="many_to_one")
    if means is None:
        means = {}
        for fold, group in prior.groupby("fold"):
            previous_origin = group.origin.iloc[0]
            past = history[(history.date <= previous_origin) & (history.date > previous_origin - pd.Timedelta(days=28))]
            means.update({(sid, fold): float(value) for sid, value in past.groupby("id", observed=True).units.mean().items()})
    scores = {}
    for (sid, fold), group in prior.groupby(["id", "fold"], observed=True):
        group = group.sort_values("date")
        previous_origin = group.origin.iloc[0]
        if group.date.max() > origin:
            raise ValueError("Incomplete calibration forecast window")
        scale = max(means[(sid, fold)], 1.0)
        for day in range(0, len(group), scenario.review_days):
            if day + scenario.lead_days >= len(group):
                continue
            block = group.iloc[day:min(day + scenario.lead_days + scenario.review_days, len(group))]
            residual = float((block.units - block.prediction).sum()) / (scale * len(block))
            scores.setdefault(day, []).append(residual)
    result = {}
    for day, values in scores.items():
        rank = min(math.ceil((len(values) + 1) * scenario.service_quantile), len(values))
        result[day] = max(0.0, float(np.sort(values)[rank - 1]))
    return result


def frozen_prices(calendar, prices, labels, origin):
    """Price from last completed reporting week; no evaluation-period prices."""
    ends = calendar.groupby("wm_yr_wk").date.max().rename("week_end").reset_index()
    eligible = prices.merge(ends[ends.week_end <= origin], on="wm_yr_wk", validate="many_to_one")
    latest = eligible.sort_values("week_end").drop_duplicates(["store_id", "item_id"], keep="last")
    result = labels.merge(latest[["store_id", "item_id", "sell_price"]], on=["store_id", "item_id"], how="left", validate="many_to_one")
    # Cold-start products may not yet have a recorded price. Use a visible assumption.
    fallback = float(latest.sell_price.median()) if len(latest) else 1.0
    result["price_imputed"] = result.sell_price.isna()
    result["sell_price"] = result.sell_price.fillna(fallback)
    return result.set_index("id")
