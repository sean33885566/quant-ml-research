"""Maturity-aware walk-forward validation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    predict_date: pd.Timestamp
    train_index: tuple[int, ...]
    predict_index: tuple[int, ...]


def require_times(
    frame: pd.DataFrame, columns: tuple[str, ...], *instants: pd.Timestamp
) -> None:
    """Require typed clocks before comparison. Aware values may use different zones."""
    if not frame.columns.is_unique:
        raise ValueError("duplicate columns")
    awareness = set()
    for key in columns:
        if key not in frame or not pd.api.types.is_datetime64_any_dtype(frame[key].dtype):
            raise ValueError(f"{key} must be a datetime column")
        awareness.add(frame[key].dt.tz is not None)
    for instant in instants:
        if not isinstance(instant, pd.Timestamp) or pd.isna(instant):
            raise ValueError("expected a non-missing pandas Timestamp")
        awareness.add(instant.tzinfo is not None)
    if len(awareness) > 1:
        raise ValueError("cannot mix timezone-aware and naive times")


def assert_information_set(train: pd.DataFrame, predict_date: pd.Timestamp) -> None:
    if train.empty:
        raise ValueError("training set is empty")
    require_times(train, ("signal_date", "feature_available_at", "label_end_date"), predict_date)
    if train["signal_date"].isna().any() or train["feature_available_at"].isna().any():
        raise ValueError("missing signal or feature time")
    if not (train["signal_date"] < predict_date).all():
        raise AssertionError("training signal date reaches prediction date")
    if not (train["feature_available_at"] <= train["signal_date"]).all():
        raise AssertionError("feature was not available at its signal date")
    if train["label_end_date"].isna().any():
        raise AssertionError("training set contains an immature label")
    if not (train["label_end_date"] > train["signal_date"]).all():
        raise AssertionError("training label horizon must be positive")
    if not (train["label_end_date"] < predict_date).all():
        raise AssertionError("training label was not mature before prediction")


def build_walk_forward_folds(
    panel: pd.DataFrame,
    min_train_dates: int = 24,
    max_train_dates: int | None = 48,
) -> list[WalkForwardFold]:
    required = {"signal_date", "feature_available_at", "label_end_date"}
    missing = required.difference(panel.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")

    if not panel.columns.is_unique:
        raise ValueError("duplicate panel columns")
    if not panel.index.is_unique:
        raise ValueError("walk-forward requires unique row indices")
    # Indices are handed back to .loc. Never round, truncate or relabel rows.
    if not pd.api.types.is_integer_dtype(panel.index.dtype) or panel.index.hasnans:
        raise ValueError("walk-forward requires non-missing integer row indices")
    if min_train_dates < 1 or (max_train_dates is not None and max_train_dates < min_train_dates):
        raise ValueError("invalid training window")
    require_times(panel, ("signal_date", "feature_available_at", "label_end_date"))
    if panel["signal_date"].isna().any():
        raise ValueError("missing signal date")
    if "stock_id" in panel and (
        panel["stock_id"].isna().any()
        or any(isinstance(key, str) and not key.strip() for key in panel["stock_id"])
        or panel.duplicated(["signal_date", "stock_id"]).any()
    ):
        raise ValueError("missing, blank or duplicate stock identity within a signal date")
    available = panel["feature_available_at"]
    if available.isna().any() or available.gt(panel["signal_date"]).any():
        raise ValueError("unavailable training or prediction features at signal date")
    if panel["label_end_date"].le(panel["signal_date"]).any():
        raise ValueError("label horizon must be positive")
    dates = pd.DatetimeIndex(sorted(panel["signal_date"].unique()))
    folds: list[WalkForwardFold] = []
    for predict_date in dates:
        mature = panel.loc[
            (panel["signal_date"] < predict_date)
            & panel["label_end_date"].notna()
            & (panel["label_end_date"] < predict_date)
        ]
        mature_dates = pd.DatetimeIndex(sorted(mature["signal_date"].unique()))
        if len(mature_dates) < min_train_dates:
            continue
        if max_train_dates is not None:
            selected_dates = mature_dates[-max_train_dates:]
            mature = mature[mature["signal_date"].isin(selected_dates)]

        predict = panel.loc[panel["signal_date"] == predict_date]
        if predict.empty:
            continue
        assert_information_set(mature, pd.Timestamp(predict_date))
        folds.append(
            WalkForwardFold(
                predict_date=pd.Timestamp(predict_date),
                train_index=tuple(mature.index),
                predict_index=tuple(predict.index),
            )
        )
    return folds


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.scale


def fit_train_only_standardizer(values: np.ndarray) -> Standardizer:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError("values must be a non-empty 2D array")
    mean = np.nanmean(array, axis=0)
    scale = np.nanstd(array, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    return Standardizer(mean=mean, scale=scale)

