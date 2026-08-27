"""Small deterministic ridge baseline for the synthetic example."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .validation import Standardizer, fit_train_only_standardizer


@dataclass(frozen=True)
class RidgeModel:
    standardizer: Standardizer
    coefficients: np.ndarray
    intercept: float

    def predict(self, values: np.ndarray) -> np.ndarray:
        transformed = self.standardizer.transform(np.asarray(values, dtype=float))
        return self.intercept + transformed @ self.coefficients


def fit_ridge(values: np.ndarray, target: np.ndarray, penalty: float = 1.0) -> RidgeModel:
    x = np.asarray(values, dtype=float)
    y = np.asarray(target, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("invalid ridge input dimensions")
    mask = np.isfinite(y) & np.isfinite(x).all(axis=1)
    if mask.sum() <= x.shape[1]:
        raise ValueError("not enough finite observations")

    x = x[mask]
    y = y[mask]
    standardizer = fit_train_only_standardizer(x)
    z = standardizer.transform(x)
    intercept = float(y.mean())
    centered = y - intercept
    gram = z.T @ z + float(penalty) * np.eye(z.shape[1])
    coefficients = np.linalg.solve(gram, z.T @ centered)
    return RidgeModel(standardizer=standardizer, coefficients=coefficients, intercept=intercept)

