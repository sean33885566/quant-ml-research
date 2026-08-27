from __future__ import annotations

import json

from quant_ml_research.demo import run_demo


def test_demo_is_reproducible_and_writes_strict_json(tmp_path) -> None:
    first = run_demo(tmp_path / "first")
    second = run_demo(tmp_path / "second")
    assert first["prediction_sha256"] == second["prediction_sha256"]
    assert first["fold_count"] > 0
    payload = json.loads((tmp_path / "first" / "summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "SYNTHETIC_ENGINEERING_DEMO_ONLY"

