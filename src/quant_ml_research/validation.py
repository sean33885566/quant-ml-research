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


def assert_information_set(train: pd.DataFrame, predict_date: pd.Timestamp) -> None:
    if train.empty:
        raise ValueError("training set is empty")
    if not (train["signal_date"] < predict_date).all():
        raise AssertionError("training signal date reaches prediction date")
    if not (train["feature_available_at"] <= train["signal_date"]).all():
        raise AssertionError("feature was not available at its signal date")
    if train["label_end_date"].isna().any():
        raise AssertionError("training set contains an immature label")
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

    dates = pd.DatetimeIndex(sorted(panel["signal_date"].dropna().unique()))
    folds: list[WalkForwardFold] = []
    for predict_date in dates:
        mature = panel.loc[
            (panel["signal_date"] < predict_date)
            & panel["label_end_date"].notna()
            & (panel["label_end_date"] < predict_date)
            & (panel["feature_available_at"] <= panel["signal_date"])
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
                train_index=tuple(int(i) for i in mature.index),
                predict_index=tuple(int(i) for i in predict.index),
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

