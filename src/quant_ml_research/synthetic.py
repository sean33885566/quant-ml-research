"""Synthetic point-in-time panel used by the public demo and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_panel(
    start: str = "2017-01-31",
    periods: int = 72,
    stocks: int = 80,
    horizon_months: int = 2,
    seed: int = 7,
) -> pd.DataFrame:
    if not isinstance(horizon_months, int) or isinstance(horizon_months, bool) or horizon_months < 1:
        raise ValueError("horizon_months must be a positive integer")
    if periods <= horizon_months + 12:
        raise ValueError("periods must leave enough history and mature labels")
    if stocks < 10:
        raise ValueError("stocks must be at least 10")

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=periods, freq="ME")
    stock_ids = np.array([f"S{i:04d}" for i in range(stocks)])
    latent_quality = rng.normal(0.0, 1.0, stocks)
    log_caps = rng.normal(10.5, 1.0, stocks)

    monthly_returns = np.empty((periods, stocks), dtype=float)
    feature_momentum = np.empty_like(monthly_returns)
    feature_quality = np.empty_like(monthly_returns)

    previous_return = np.zeros(stocks, dtype=float)
    for i in range(periods):
        market = rng.normal(0.006, 0.045)
        idiosyncratic = rng.normal(0.0, 0.075, stocks)
        monthly_returns[i] = market + 0.012 * latent_quality + 0.08 * previous_return + idiosyncratic
        feature_momentum[i] = previous_return + rng.normal(0.0, 0.025, stocks)
        feature_quality[i] = latent_quality + rng.normal(0.0, 0.20, stocks)
        previous_return = monthly_returns[i]

    rows: list[dict[str, object]] = []
    for i, signal_date in enumerate(dates):
        label_end = dates[i + horizon_months] if i + horizon_months < periods else pd.NaT
        if pd.isna(label_end):
            future_return = np.full(stocks, np.nan)
        else:
            path = 1.0 + monthly_returns[i + 1 : i + horizon_months + 1]
            future_return = np.prod(path, axis=0) - 1.0

        cap_noise = rng.normal(0.0, 0.08, stocks)
        market_cap = np.exp(log_caps + cap_noise)
        adv20 = market_cap * rng.uniform(0.003, 0.015, stocks)
        for j, stock_id in enumerate(stock_ids):
            rows.append(
                {
                    "signal_date": signal_date,
                    "stock_id": stock_id,
                    "feature_available_at": signal_date,
                    "label_end_date": label_end,
                    "feature_momentum": feature_momentum[i, j],
                    "feature_quality": feature_quality[i, j],
                    "market_cap": market_cap[j],
                    "adv20": adv20[j],
                    "future_return": future_return[j],
                }
            )

    panel = pd.DataFrame(rows)
    return panel.sort_values(["signal_date", "stock_id"], kind="stable").reset_index(drop=True)

