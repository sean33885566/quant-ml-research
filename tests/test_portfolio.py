from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_ml_research.demo import rebalance_cost, run_demo
from quant_ml_research.model import fit_ridge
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


def test_weight_cap_holds_when_it_binds() -> None:
    frame = pd.DataFrame(
        {
            "stock_id": list("ABCDEFGHI"),
            "score": np.arange(9.0, 0.0, -1.0),
            "market_cap": [1000.0, 500.0, 250.0, 125.0, 60.0, 30.0, 15.0, 8.0, 4.0],
        }
    )
    weights = construct_cap_tilt(frame, active_gross=0.10, max_weight=0.12)["target_weight"]
    assert np.isclose(weights.sum(), 1.0)
    assert weights.max() <= 0.12 + 1e-9


def test_higher_score_gets_more_active_weight() -> None:
    frame = pd.DataFrame(
        {"stock_id": list("ABCDEFGHIJ"), "score": np.arange(10.0), "market_cap": np.ones(10)}
    )
    active = construct_cap_tilt(frame, active_gross=0.10, max_weight=0.20)["active_weight"]
    assert active.abs().sum() == pytest.approx(0.10)
    assert active.is_monotonic_increasing
    assert active.iloc[0] < 0.0 < active.iloc[-1]


def test_sell_tax_applies_only_to_sales() -> None:
    cost = legal_friction_cost(
        np.array([0.0, 0.5]), np.array([0.3, 0.4]), commission_rate=0.001, commission_discount=1.0, sell_tax_rate=0.003
    )
    assert np.isclose(cost, 0.3 * 0.001 + 0.1 * (0.001 + 0.003))


def test_ridge_keeps_the_sign_of_the_relation() -> None:
    x = np.linspace(-1.0, 1.0, 30).reshape(-1, 1)
    predicted = fit_ridge(x, 2.0 * x[:, 0]).predict(np.array([[-0.5], [0.5]]))
    assert predicted[0] < 0.0 < predicted[1]


def test_capping_a_second_name_preserves_the_first_cap() -> None:
    frame = pd.DataFrame({"stock_id": list("ABC"), "score": 1.0, "market_cap": [90, 9, 1]})
    weights = construct_cap_tilt(frame, active_gross=0, max_weight=0.4)
    np.testing.assert_allclose(weights.target_weight, [0.4, 0.4, 0.2], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="infeasible"):
        construct_cap_tilt(frame, max_weight=0.33)


def test_no_active_tilt_with_tied_scores_and_nonbinding_cap() -> None:
    frame = pd.DataFrame({"stock_id": list("ABC"), "score": 2.0, "market_cap": [1, 3, 6]})
    weights = construct_cap_tilt(frame, max_weight=0.7)
    np.testing.assert_allclose(weights.target_weight, [0.1, 0.3, 0.6], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="one row per stock"):
        construct_cap_tilt(frame.assign(stock_id="A"), max_weight=0.7)


def test_rebalance_includes_sales_of_assets_that_leave_the_universe() -> None:
    fee = 0.001425 * 0.3
    assert rebalance_cost({}, {}) == 0.0
    assert rebalance_cost({}, {"A": 1}) == pytest.approx(fee)
    assert rebalance_cost({"A": 1}, {}) == pytest.approx(fee + 0.003)
    before = {"A": 0.4, "B": 0.6}
    after = {"C": 0.4, "B": 0.6}
    assert rebalance_cost(before, after) == pytest.approx(0.4 * (2 * fee + 0.003))
    assert rebalance_cost(before, {"B": 0.6, "A": 0.4}) == 0


@pytest.mark.parametrize("column", ["score", "market_cap"])
def test_rejects_non_numeric_inputs_and_blank_identifiers(column) -> None:
    frame = pd.DataFrame({"stock_id": list("ABC"), "score": [1, 2, 3], "market_cap": [1, 1, 2]})
    for dtype in ("string", "bool", "complex128"):
        with pytest.raises(ValueError, match="numeric"):
            construct_cap_tilt(frame.astype({column: dtype}), max_weight=0.6)
    with pytest.raises(ValueError, match="identifier"):
        construct_cap_tilt(frame.assign(stock_id=[" ", "B", "C"]), max_weight=0.6)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -0.1])
def test_invalid_cost_inputs_do_not_silently_propagate(invalid) -> None:
    with pytest.raises(ValueError):
        legal_friction_cost(np.zeros(1), np.array([invalid]))
    with pytest.raises(ValueError):
        legal_friction_cost(np.zeros(1), np.ones(1), sell_tax_rate=invalid)


def test_tilt_scales_all_active_weights_when_a_small_name_hits_zero() -> None:
    frame = pd.DataFrame({"stock_id": list("ABC"), "score": [1, 2, 3], "market_cap": [1, 49, 50]})
    result = construct_cap_tilt(frame, active_gross=0.2, max_weight=1.0)
    # A 10% underweight is infeasible on a 1% benchmark name. Keep the middle name unchanged.
    np.testing.assert_allclose(result.target_weight, [0.0, 0.49, 0.51], atol=1e-12)


def test_demo_charges_turnover_from_previous_targets(tmp_path) -> None:
    summary = run_demo(tmp_path)
    predictions = pd.read_csv(tmp_path / "synthetic_predictions.csv")
    weights = predictions.pivot(index="signal_date", columns="stock_id", values="target_weight")
    assert len(weights) > 1 and not weights.isna().any().any()
    trades = weights - weights.shift(1, fill_value=0.0)
    fees = trades.abs().sum(axis=1) * 0.001425 * 0.3
    tax = -trades.clip(upper=0).sum(axis=1) * 0.003
    assert summary["mean_rebalance_friction_fraction"] == pytest.approx((fees + tax).mean())
