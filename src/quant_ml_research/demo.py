"""End-to-end synthetic walk-forward example."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .model import fit_ridge
from .portfolio import construct_cap_tilt, legal_friction_cost
from .provenance import sha256_file, write_strict_json
from .synthetic import make_synthetic_panel
from .validation import build_walk_forward_folds


FEATURES = ["feature_momentum", "feature_quality"]


def rebalance_cost(previous: dict[str, float], target: dict[str, float]) -> float:
    """Trade from the prior target, assuming no price drift. Include exited names."""
    universe = sorted(previous.keys() | target.keys())
    if not universe:
        return 0.0  # Both positions are explicitly empty.
    before = np.array([previous.get(asset, 0.0) for asset in universe])
    after = np.array([target.get(asset, 0.0) for asset in universe])
    return legal_friction_cost(before, after)


def run_demo(output_dir: str | Path = "artifacts/demo") -> dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panel = make_synthetic_panel()
    folds = build_walk_forward_folds(panel, min_train_dates=24, max_train_dates=48)
    predictions: list[pd.DataFrame] = []
    previous_by_stock: dict[str, float] = {}
    costs: list[float] = []

    for fold in folds:
        train = panel.loc[list(fold.train_index)]
        predict = panel.loc[list(fold.predict_index)].copy()
        model = fit_ridge(train[FEATURES].to_numpy(), train["future_return"].to_numpy(), penalty=2.0)
        predict["score"] = model.predict(predict[FEATURES].to_numpy())
        weights = construct_cap_tilt(predict, active_gross=0.10, max_weight=0.12)
        predict = predict.merge(weights, on="stock_id", how="left", validate="one_to_one")

        target = dict(zip(predict["stock_id"], predict["target_weight"], strict=True))
        costs.append(rebalance_cost(previous_by_stock, target))
        previous_by_stock = target
        predictions.append(
            predict[["signal_date", "stock_id", "score", "benchmark_weight", "target_weight"]]
        )

    combined = pd.concat(predictions, ignore_index=True)
    csv_path = output / "synthetic_predictions.csv"
    combined.to_csv(csv_path, index=False, encoding="utf-8")
    summary: dict[str, object] = {
        "status": "SYNTHETIC_ENGINEERING_DEMO_ONLY",
        "fold_count": len(folds),
        "prediction_rows": len(combined),
        "mean_rebalance_friction_fraction": float(np.mean(costs)),
        "max_weight_sum_error": float(
            combined.groupby("signal_date")["target_weight"].sum().sub(1.0).abs().max()
        ),
        "prediction_sha256": sha256_file(csv_path),
    }
    write_strict_json(output / "summary.json", summary)
    return summary

