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


def test_fractional_index_cannot_redirect_training_to_a_later_date() -> None:
    t = pd.date_range("2021-01-01", periods=3, freq="MS")
    panel = pd.DataFrame(
        {"signal_date": t, "feature_available_at": t, "label_end_date": t + pd.Timedelta(days=7)},
        index=[1.5, 2.0, 1.0],
    )
    with pytest.raises(ValueError, match="integer row indices"):
        build_walk_forward_folds(panel, min_train_dates=1)
    panel.index = [9, 7, 5]
    first = build_walk_forward_folds(panel, min_train_dates=1)[0]
    assert first.train_index == (9,) and first.predict_index == (7,)
    assert panel.loc[list(first.train_index), "label_end_date"].lt(first.predict_date).all()


@pytest.mark.parametrize("days", [-1, 0])
def test_reversed_or_empty_horizon_rejected_even_in_warmup(days) -> None:
    panel = make_synthetic_panel(periods=24, stocks=10)
    panel.loc[0, "label_end_date"] = panel.loc[0, "signal_date"] + pd.Timedelta(days=days)
    with pytest.raises(ValueError, match="positive"):
        build_walk_forward_folds(panel, min_train_dates=3)
    with pytest.raises(AssertionError, match="positive"):
        assert_information_set(panel.iloc[:1], panel.signal_date.max())
    with pytest.raises(ValueError, match="positive"):
        make_synthetic_panel(horizon_months=days)


def test_unavailable_training_features_cannot_silently_change_coverage() -> None:
    panel = make_synthetic_panel(periods=24, stocks=10)
    for bad in (pd.NaT, panel.loc[0, "signal_date"] + pd.Timedelta(days=1)):
        panel.loc[0, "feature_available_at"] = bad
        with pytest.raises(ValueError, match="training or prediction features"):
            build_walk_forward_folds(panel, min_train_dates=3)


def test_direct_training_check_rejects_lexical_dates_and_nulls() -> None:
    raw = pd.DataFrame({"signal_date": ["2024-02-01T09:30:00+08:00"],
                        "feature_available_at": ["2024-02-01T09:00:00+08:00"],
                        "label_end_date": ["2024-02-29T10:00:00Z"]})
    early = "2024-02-29T16:00:00+08:00"
    typed = raw.apply(pd.to_datetime)
    late = pd.Timestamp("2024-02-29T11:00:00Z")
    assert_information_set(typed, late)
    with pytest.raises(AssertionError, match="not mature"):
        assert_information_set(typed, pd.Timestamp(early))
    for panel, at in [(raw, early), (raw, late), (typed, early), (typed, pd.NaT),
                      (typed, late.tz_localize(None)),
                      (typed.assign(feature_available_at=typed.feature_available_at.mask([True])), late)]:
        with pytest.raises(ValueError):
            assert_information_set(panel, at)


def test_duplicate_asset_in_training_is_not_a_second_observation() -> None:
    panel = make_synthetic_panel(periods=24, stocks=10)
    dup = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="stock identity"):
        build_walk_forward_folds(dup, min_train_dates=3)


def test_stock_keys_are_nonblank_without_coercing_leading_zeros() -> None:
    panel = make_synthetic_panel(periods=24, stocks=10)
    panel["stock_id"] = panel["stock_id"].replace({"S0000": "0050", "S0001": "50"})
    assert build_walk_forward_folds(panel, min_train_dates=3)
    for bad in ("", "  ", "\t", "\u3000", None):
        changed = panel.copy()
        changed.loc[0, "stock_id"] = bad
        with pytest.raises(ValueError, match="stock identity"):
            build_walk_forward_folds(changed, min_train_dates=3)


def test_training_window_retains_only_latest_mature_dates() -> None:
    panel = make_synthetic_panel(periods=24, stocks=10)
    fold = build_walk_forward_folds(panel, min_train_dates=3, max_train_dates=4)[-1]
    eligible = panel.loc[panel.label_end_date < fold.predict_date, "signal_date"]
    expected = sorted(eligible.unique())[-4:]
    train = panel.loc[list(fold.train_index)]
    assert len(train) == 40
    assert sorted(train.signal_date.unique()) == expected
