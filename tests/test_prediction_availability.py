"""The prediction set can only use features available at decision time."""
import pandas as pd
import pytest

from quant_ml_research.synthetic import make_synthetic_panel
from quant_ml_research.validation import build_walk_forward_folds


def make_folds(frame):
    return build_walk_forward_folds(frame, min_train_dates=12, max_train_dates=24)


@pytest.mark.parametrize("missing", [False, True], ids=["late", "missing"])
def test_unavailable_prediction_input_stops_batch(missing):
    frame = make_synthetic_panel(periods=48, stocks=20, seed=7)
    first = make_folds(frame)[0]
    row = first.predict_index[0]
    frame.loc[row, "feature_available_at"] = (
        pd.NaT if missing else first.predict_date + pd.Timedelta(days=1)
    )
    with pytest.raises(ValueError, match="prediction features"):
        make_folds(frame)


def test_current_predictions_do_not_require_future_labels():
    frame = make_synthetic_panel(periods=48, stocks=20, seed=7)
    first = make_folds(frame)[0]
    assert len(first.predict_index) == 20
    frame.loc[list(first.predict_index), "label_end_date"] = pd.NaT
    assert make_folds(frame)[0] == first


def test_nonunique_rows_cannot_reintroduce_other_dates_by_index():
    frame = make_synthetic_panel(periods=48, stocks=20, seed=7)
    frame.index = [0] * len(frame)
    with pytest.raises(ValueError, match="unique row indices"):
        make_folds(frame)


def test_missing_signal_date_stops_split():
    frame = make_synthetic_panel(periods=48, stocks=20, seed=7)
    frame.loc[0, "signal_date"] = pd.NaT
    with pytest.raises(ValueError, match="missing signal date"):
        make_folds(frame)
