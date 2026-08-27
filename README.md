# Quant ML Research Workflow Demo

這是一個使用**合成資料**的金融機器學習研究範例，整理我在台股機器學習研究中使用的部分流程，包括資料時間對齊、rolling training、回測與防止未來資訊洩漏的測試。

它不是交易建議，不包含真實市場資料，也不宣稱 demo 能在真實市場獲利。

## Why this repository exists

金融 ML 最常見的錯誤不是模型無法 fit，而是：

- 特徵在 signal date 當下尚不可得。
- overlapping label 尚未成熟就進入 train set。
- 使用完整 OOS 分布選 threshold。
- 只報預測指標，忽略 benchmark、成本、容量與現金。
- 把研究 artifact 當成 live／production 證據。

本 repo 以可執行測試呈現這些邊界。公開版本使用合成資料，不包含付費資料或真實交易結果。

Public executable demo uses Ridge as a minimal baseline for temporal-validation controls; the historical research described in the portfolio primarily used LightGBM.

## Pipeline

```mermaid
flowchart LR
  A[Synthetic PIT panel] --> B[Availability checks]
  B --> C[Maturity-aware walk-forward]
  C --> D[Train-only transform]
  D --> E[Ridge baseline]
  E --> F[Benchmark-relative tilt]
  F --> G[Legal-friction replay]
  G --> H[Strict JSON + provenance]
```

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
python scripts/run_demo.py
pytest -q
python scripts/publication_guard.py .
```

或直接執行：

```powershell
cmd /c '.\scripts\release_check.bat'
```

`release_check.ps1` 也保留給允許 PowerShell scripts 的環境；Windows 預設限制 script execution 時請使用 BAT。

## Repository map

- `src/quant_ml_research/`：合成資料、時序切分、ridge baseline、投組與成本。
- `tests/`：future-information、預測期間檢查、train-only transform、成本與約束測試。
- `docs/research_design.md`：證據層與研究設計。
- `docs/data_quality_audit.md`：資料品質稽核案例。
- `docs/intraday_validation_controls.md`：日內時間一致性、門檻校準與成交條件驗證。
- `scripts/publication_guard.py`：發布前秘密／資料檔／個人路徑掃描，只回報規則與路徑，不印出疑似秘密值。

## Evidence status

| Component | Meaning |
|---|---|
| Synthetic demo and unit tests | 可在乾淨環境重跑 |
| Historical Taiwan-equity research described in docs | 僅描述研究方法與限制，不附授權資料 |
| Deployable alpha / live trading | 本 repo 不作此宣稱 |

## Public-data boundary

所有輸入均由 `make_synthetic_panel()` 產生。本 repo 不包含付費資料、真實證券預測、模型 checkpoint、token、個資或原始研究工作區。

## License

目前未採用 open-source license；公開內容保留著作權，供作品集與技術審閱使用。

## Quant ML Portfolio

[查看完整 Quant ML Portfolio](https://github.com/sean33885566/quant-portfolio)
