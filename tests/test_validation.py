from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_ml_research.synthetic import make_synthetic_panel
from quant_ml_research.validation import (
    assert_information_set,
    build_walk_forward_folds,
    fit_train_only_standardizer,
)


def test_every_training_label_is_mature_before_prediction() -> None:
    panel = make_synthetic_panel(periods=48, stocks=20)
    folds = build_walk_forward_folds(panel, min_train_dates=12, max_train_dates=24)
    assert folds
    for fold in folds:
        train = panel.loc[list(fold.train_index)]
        assert (train["label_end_date"] < fold.predict_date).all()
        assert (train["signal_date"] < fold.predict_date).all()


def test_future_feature_availability_fails_closed() -> None:
    panel = make_synthetic_panel(periods=40, stocks=20)
    row = panel.index[0]
    panel.loc[row, "feature_available_at"] = panel.loc[row, "signal_date"] + pd.Timedelta(days=1)
    predict_date = panel["signal_date"].drop_duplicates().iloc[-1]
    with pytest.raises(AssertionError, match="feature was not available"):
        assert_information_set(panel.loc[[row]], predict_date)


def test_standardizer_uses_train_values_only() -> None:
    train = np.array([[1.0, 10.0], [3.0, 14.0]])
    fitted = fit_train_only_standardizer(train)
    extreme_test = np.array([[1_000_000.0, -1_000_000.0]])
    _ = fitted.transform(extreme_test)
    np.testing.assert_allclose(fitted.mean, np.array([2.0, 12.0]))


def test_mutating_future_rows_does_not_change_first_fold_training_set() -> None:
    panel = make_synthetic_panel(periods=48, stocks=20)
    first = build_walk_forward_folds(panel, min_train_dates=12, max_train_dates=24)[0]
    original = panel.loc[list(first.train_index), "feature_quality"].copy()
    mutated = panel.copy()
    mutated.loc[mutated["signal_date"] >= first.predict_date, "feature_quality"] = 1e9
    replay = build_walk_forward_folds(mutated, min_train_dates=12, max_train_dates=24)[0]
    pd.testing.assert_series_equal(
        original.reset_index(drop=True),
        mutated.loc[list(replay.train_index), "feature_quality"].reset_index(drop=True),
    )

