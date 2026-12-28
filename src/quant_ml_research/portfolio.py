"""Benchmark-relative long-only construction and explicit legal friction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _cap_and_normalize(weights: np.ndarray, max_weight: float) -> np.ndarray:
    """Cap overweight names once, then allocate residual mass among free names."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or not weights.size or not np.isfinite(weights).all():
        raise ValueError("expected a finite, non-empty vector")
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be in (0, 1]")
    if max_weight * len(weights) < 1.0 - 1e-12:
        raise ValueError("max_weight is infeasible for the asset count")
    w = np.maximum(weights, 0.0)
    if w.sum() <= 0:
        w = np.ones_like(w)
    w /= w.sum()
    capped = np.zeros(len(w), dtype=bool)
    for _ in range(len(w)):
        over = ~capped & (w > max_weight)
        if not over.any():
            break
        capped |= over
        w[capped] = max_weight
        free = ~capped
        if not free.any():
            break
        base = w[free]
        if base.sum() == 0:
            base.fill(1.0)
        remaining = max(0.0, 1.0 - max_weight * capped.sum())
        w[free] = remaining * (base / base.sum())
    if (not np.isfinite(w).all() or w.min() < 0 or
            w.max() > max_weight + 1e-12 or abs(w.sum() - 1.0) > 1e-12):
        raise ValueError("failed to project weights")
    return w


def construct_cap_tilt(
    frame: pd.DataFrame,
    score_col: str = "score",
    cap_col: str = "market_cap",
    active_gross: float = 0.10,
    max_weight: float = 0.12,
) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("frame is empty")
    if not frame.columns.is_unique or frame.stock_id.isna().any() or not frame.stock_id.is_unique:
        raise ValueError("expected unique columns and one row per stock")
    if any(isinstance(k, str) and not k.strip() for k in frame.stock_id):
        raise ValueError("empty stock identifier")
    if any(frame[key].dtype.kind not in "iuf" for key in (score_col, cap_col)):
        raise ValueError("score and market cap must be numeric")
    if not np.isfinite(active_gross) or active_gross < 0:
        raise ValueError("active_gross must be finite and non-negative")
    score = frame[score_col].to_numpy(dtype=float)
    cap = frame[cap_col].to_numpy(dtype=float)
    if not np.isfinite(score).all() or not np.isfinite(cap).all() or (cap <= 0).any():
        raise ValueError("score and market cap must be finite; cap must be positive")

    total = cap.sum()
    if not np.isfinite(total):
        raise ValueError("invalid aggregate market cap")
    benchmark = cap / total
    # Center average ranks exactly. Equal scores must not cause an active bet.
    ranks = pd.Series(score).rank(method="average").to_numpy()
    ranks = ranks - ranks.mean()
    scale = np.abs(ranks).sum()
    active = np.zeros_like(ranks) if scale == 0 else float(active_gross) * ranks / scale
    negative = active < 0
    if negative.any():
        shrink = np.min(benchmark[negative] / -active[negative])
        active *= min(1.0, float(shrink))
    target = _cap_and_normalize(benchmark + active, max_weight=max_weight)

    result = frame[["stock_id"]].copy()
    result["benchmark_weight"] = benchmark
    result["target_weight"] = target
    result["active_weight"] = target - benchmark
    return result


def legal_friction_cost(
    previous_weight: np.ndarray,
    target_weight: np.ndarray,
    commission_rate: float = 0.001425,
    commission_discount: float = 0.3,
    sell_tax_rate: float = 0.003,
) -> float:
    previous = np.asarray(previous_weight, dtype=float)
    target = np.asarray(target_weight, dtype=float)
    if previous.shape != target.shape:
        raise ValueError("weight arrays must have the same shape")
    if previous.ndim != 1 or not previous.size:
        raise ValueError("expected non-empty weight vectors")
    rates = np.asarray([commission_rate, commission_discount, sell_tax_rate], dtype=float)
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (previous, target, rates)):
        raise ValueError("weights and rates must be finite and non-negative")
    delta = target - previous
    buy = np.maximum(delta, 0.0).sum()
    sell = np.maximum(-delta, 0.0).sum()
    fee = float(commission_rate) * float(commission_discount)
    return float(buy * fee + sell * (fee + float(sell_tax_rate)))

