from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quant_ml_research.demo import run_demo  # noqa: E402


if __name__ == "__main__":
    result = run_demo(ROOT / "artifacts" / "demo")
    print(f"status={result['status']}")
    print(f"fold_count={result['fold_count']}")
    print(f"prediction_rows={result['prediction_rows']}")

