"""Benchmark-relative long-only construction and explicit legal friction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _cap_and_normalize(weights: np.ndarray, max_weight: float) -> np.ndarray:
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be in (0, 1]")
    if max_weight * len(weights) < 1.0 - 1e-12:
        raise ValueError("max_weight is infeasible for the asset count")
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    if w.sum() <= 0:
        w = np.ones_like(w)
    w /= w.sum()
    for _ in range(len(w) + 2):
        over = w > max_weight + 1e-14
        if not over.any():
            break
        w[over] = max_weight
        under = ~over
        remaining = 1.0 - w[over].sum()
        if remaining < -1e-12 or not under.any():
            raise ValueError("failed to project weights")
        base = w[under]
        if base.sum() <= 0:
            base = np.ones_like(base)
        w[under] = remaining * base / base.sum()
    w /= w.sum()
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
    score = frame[score_col].to_numpy(dtype=float)
    cap = frame[cap_col].to_numpy(dtype=float)
    if not np.isfinite(score).all() or not np.isfinite(cap).all() or (cap <= 0).any():
        raise ValueError("score and market cap must be finite; cap must be positive")

    benchmark = cap / cap.sum()
    ranks = pd.Series(score).rank(method="average", pct=True).to_numpy() - 0.5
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
    delta = target - previous
    buy = np.maximum(delta, 0.0).sum()
    sell = np.maximum(-delta, 0.0).sum()
    fee = float(commission_rate) * float(commission_discount)
    return float(buy * fee + sell * (fee + float(sell_tax_rate)))

