from __future__ import annotations

import numpy as np
import pandas as pd

from quant_ml_research.portfolio import construct_cap_tilt, legal_friction_cost


def test_cap_tilt_is_long_only_fully_invested_and_bounded() -> None:
    frame = pd.DataFrame(
        {
            "stock_id": [f"S{i:02d}" for i in range(20)],
            "score": np.linspace(-2.0, 2.0, 20),
            "market_cap": np.linspace(100.0, 300.0, 20),
        }
    )
    result = construct_cap_tilt(frame, active_gross=0.10, max_weight=0.12)
    assert np.isclose(result["target_weight"].sum(), 1.0)
    assert (result["target_weight"] >= 0.0).all()
    assert result["target_weight"].max() <= 0.12 + 1e-12


def test_legal_friction_charges_buys_and_sells_separately() -> None:
    previous = np.array([0.60, 0.40])
    target = np.array([0.50, 0.50])
    cost = legal_friction_cost(
        previous,
        target,
        commission_rate=0.001,
        commission_discount=1.0,
        sell_tax_rate=0.003,
    )
    expected = 0.10 * 0.001 + 0.10 * (0.001 + 0.003)
    assert np.isclose(cost, expected)


def test_no_trade_has_zero_cost() -> None:
    weights = np.array([0.2, 0.3, 0.5])
    assert legal_friction_cost(weights, weights) == 0.0

