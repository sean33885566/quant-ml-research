"""A small synthetic walk-forward example. No market or trading inputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quant_ml_research.synthetic import make_synthetic_panel
from quant_ml_research.validation import assert_information_set, build_walk_forward_folds, require_times

FEATURES = ["feature_quality", "feature_momentum"]


def finite(data: pd.DataFrame | pd.Series) -> bool:
    """Reject text (lexical ranking), booleans, complex values and missing data."""
    types = [data.dtype] if isinstance(data, pd.Series) else list(data.dtypes)
    if any(dtype.kind not in "iuf" for dtype in types):
        return False
    return bool(np.isfinite(data.to_numpy(dtype=float, na_value=np.nan)).all())


def predict(panel: pd.DataFrame, decision: pd.Timestamp) -> pd.DataFrame:
    """Generate one month of scores using only previously matured observations."""
    require_times(panel, ("signal_date", "feature_available_at", "label_end_date"), decision)
    from lightgbm import LGBMRegressor

    if panel.signal_date.isna().any():
        raise ValueError("missing timestamp")
    rows = panel.loc[panel.signal_date <= decision].reset_index(drop=True)
    if rows.empty or rows.signal_date.max() != decision:
        raise ValueError("no snapshot at the requested date")
    # The fold builder checks missing, blank and duplicate IDs on the visible rows.
    if "stock_id" not in rows:
        raise ValueError("missing stock_id column")
    if rows.feature_available_at.isna().any() or not (rows.feature_available_at <= rows.signal_date).all():
        raise ValueError("late or missing feature timestamp")
    if (rows.label_end_date <= rows.signal_date).any():
        raise ValueError("label ends before its forecast horizon")
    folds = build_walk_forward_folds(rows, min_train_dates=12, max_train_dates=18)
    if not folds or folds[-1].predict_date != decision:
        raise ValueError("insufficient mature history")
    fold = folds[-1]
    train = rows.loc[list(fold.train_index)]
    now = rows.loc[list(fold.predict_index)]
    assert_information_set(train, decision)
    if not finite(train[FEATURES + ["future_return"]]):
        raise ValueError("incomplete training data")
    if not finite(now[FEATURES + ["market_cap"]]) or (now.market_cap <= 0).any():
        raise ValueError("invalid snapshot")
    model = LGBMRegressor(n_estimators=12, num_leaves=7, min_child_samples=8,
                          n_jobs=1, random_state=7, deterministic=True,
                          force_col_wise=True, verbosity=-1)
    model.fit(train[FEATURES], train.future_return)
    scores = now[["stock_id", "signal_date", "market_cap"]].copy()
    scores["score"] = model.predict(now[FEATURES])
    return scores.set_index("stock_id").sort_index()


def check(scores: pd.DataFrame, expected: pd.Timestamp) -> None:
    require_times(scores, ("signal_date",), expected)
    if not scores.columns.is_unique or len(scores) < 10:
        raise ValueError("incomplete or duplicate cross-section")
    stock_index(scores)
    if scores.signal_date.isna().any() or not scores.signal_date.eq(expected).all():
        raise ValueError("stale scores")
    if not finite(scores[["score", "market_cap"]]) or (scores.market_cap <= 0).any():
        raise ValueError("invalid observation")
    if np.ptp(scores.score.to_numpy(dtype=float)) <= 1e-12:
        raise ValueError("collapsed scores")


def stock_index(frame: pd.DataFrame) -> pd.Index:
    """Use an explicit asset key, never a generated row number."""
    if not frame.columns.is_unique or isinstance(frame.index, pd.MultiIndex):
        raise ValueError("ambiguous stock identity")
    if "stock_id" not in frame and frame.index.name != "stock_id":
        raise ValueError("expected a stock_id column or named index")
    ids = frame.index
    if "stock_id" in frame:
        ids = pd.Index(frame["stock_id"])
        if frame.index.name == "stock_id" and not frame.index.equals(ids):
            raise ValueError("conflicting stock identities")
    if not ids.is_unique or ids.hasnans or any(isinstance(i, str) and not i.strip() for i in ids):
        raise ValueError("missing or duplicate stock identity")
    return ids


def align(scores, observations):
    left, right = stock_index(scores), stock_index(observations)
    if len(right) != len(left):
        raise ValueError("different stock universe")
    order = right.get_indexer(left)
    if (order < 0).any():
        raise ValueError("different stock universe")
    return observations.iloc[order].set_axis(scores.index)


def interim(scores, marks, *, decision, as_of):
    """After the next close, decompose a top-decile spread by log size."""
    check(scores, decision)
    require_times(marks, ("observed_at",), decision, as_of)
    marks = align(scores, marks)
    if marks.observed_at.isna().any() or not (decision < as_of and marks.observed_at.eq(as_of).all()):
        raise ValueError("stale, missing or future close")
    if not finite(marks.daily_return):
        raise ValueError("invalid mark")
    y = marks.daily_return.to_numpy(dtype=float)
    x = np.log(scores.market_cap.to_numpy(dtype=float))
    if np.ptp(x) < 1e-12:
        raise ValueError("invalid mark or constant style exposure")
    design = np.column_stack([np.ones(len(x)), x])
    fitted = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    # Split boundary ties equally to avoid depending on input order.
    n = max(1, len(scores) // 10)
    cutoff = scores.score.nlargest(n).min()
    top = (scores.score > cutoff).to_numpy(dtype=float)
    tie = (scores.score == cutoff).to_numpy(dtype=float)
    weights = (top + tie * ((n - top.sum()) / tie.sum())) / n - 1 / len(x)
    return dict(spread=float(weights @ y), size=float(weights @ fitted),
                residual=float(weights @ (y - fitted)))


def matured_rankic(scores, labels, *, decision, as_of):
    """Release the full cohort together, strictly after its outcome date."""
    check(scores, decision)
    require_times(labels, ("signal_date", "label_end_date"), decision, as_of)
    labels = align(scores, labels)
    if labels.signal_date.isna().any() or not labels.signal_date.eq(decision).all() or as_of < decision:
        raise ValueError("wrong forecast cohort or evaluation date")
    end = labels.label_end_date
    if (end <= decision).any():
        raise ValueError("invalid horizon")
    if end.isna().any() or (end >= as_of).any():
        return None
    y = labels.future_return
    if not finite(y) or y.nunique() < 2:
        raise ValueError("invalid mature labels")
    result = float(scores.score.rank(method="average").corr(y.rank(method="average")))
    if not np.isfinite(result):
        raise ValueError("undefined rank correlation")
    return result


def demo():
    panel = make_synthetic_panel(periods=24, stocks=40, seed=19)
    dates = sorted(panel.signal_date.unique())
    for date in dates[-6:-3]:
        decision = pd.Timestamp(date)
        scored = predict(panel, decision)
        check(scored, decision)
        labels = panel.loc[panel.signal_date.eq(decision)].set_index("stock_id")
        next_close = decision + pd.Timedelta(days=1)
        # Artificial next-day snapshot generated independently of future labels.
        mark = pd.DataFrame({"observed_at": next_close,
                             "daily_return": np.random.default_rng(decision.month).normal(
                                 0, .01, len(scored))}, index=scored.index)
        pending = matured_rankic(scored, labels, decision=decision, as_of=next_close)
        end = labels.label_end_date.max()
        mature = matured_rankic(scored, labels, decision=decision, as_of=end + pd.Timedelta(days=1))
        parts = interim(scored, mark, decision=decision, as_of=next_close)
        print(json.dumps(dict(synthetic=True, decision=str(decision.date()), assets=len(scored),
                              distinct_scores=int(scored.score.nunique()), rankic_next_close=pending,
                              rankic_after_maturity=mature, attribution=parts), allow_nan=False))


if __name__ == "__main__":
    demo()
