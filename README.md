# Quant ML Research · 金融機器學習研究流程

以合成股票資料示範如何限制訓練時可用的資料、在報酬到期前檢查訊號，並將排名轉成有單檔上限的投組權重。

[台股歷史研究與圖表 ↗](https://github.com/sean33885566/quant-portfolio/tree/review/taiwan-quant-research)

[營收修訂與歷史回測](docs/data_quality_audit.md) · [LightGBM 與模型追蹤](docs/model_monitor.md) · [時間切分](src/quant_ml_research/validation.py) · [投組與成本](src/quant_ml_research/portfolio.py) · [測試案例](tests/test_prediction_availability.py)

## 從預測到評估

|時點|處理方式|程式證據|
|---|---|---|
|月末預測|剔除未到期的訓練標籤。若本批特徵晚到或缺可得日，停止預測。|[預測批檢查](tests/test_prediction_availability.py)|
|下一個觀察日|比較排名前一成與全體的報酬，拆分市值風格及剩餘差異。|[LightGBM 回放](examples/model_monitor.py)|
|整批結果到期後|計算 RankIC。另做反例測試，改寫未來報酬並確認舊分數不變。|[追蹤與時序測試](tests/test_model_monitor.py)|

合成股票面板由固定亂數種子產生，不需串接外部服務。私人台股資料、模型與歷史績效不在此範例中。

## 三個可執行範例

使用 Python 3.10 以上。合成面板使用月末頻率 `ME`，請搭配 pandas 2.2 以上。以下指令在儲存庫根目錄執行。

```text
python -m pip install -e ".[dev,monitor]"
python -m quant_ml_research.revenue_vintages
python scripts/run_demo.py
python examples/model_monitor.py
```

**營收修訂**　同一筆合成營收從 100 修訂為 120。更新當天 18:00，供應商已提供 120，本機仍只能讀到 100。[查看五個查詢時點](docs/data_quality_audit.md) · [查看程式](src/quant_ml_research/revenue_vintages.py)

**Ridge 基準**　[主流程](src/quant_ml_research/demo.py) 逐月選取已成熟的資料，在訓練集上標準化，依模型分數調整市值權重，再計算交易摩擦。輸出包含預測筆數、權重誤差與檔案雜湊。

同分使用平均名次。所有股票同分且上限未觸及時，維持市值權重。單檔達上限後，只把剩餘權重分給尚有空間的股票。成本以相鄰兩期的目標權重差估算，含首期買入與退出名單的賣出，未模擬期間價格漂移、滑價或期末清倉。

**LightGBM 追蹤**　[範例解讀](docs/model_monitor.md) 說明三個月末預測批次。觀察日的 `rankic_next_close` 為 `null`，報酬到期後才有 `rankic_after_maturity`。這個例子展示評估時序，沒有檢驗提前預警的準確度。

## 研究檢查

```text
python -m pytest -q tests/test_revenue_vintages.py
python -m pytest -q tests/test_validation.py tests/test_prediction_availability.py
python -m pytest -q tests/test_model_monitor.py tests/test_portfolio.py
python scripts/publication_guard.py .
```

- [營收版本測試](tests/test_revenue_vintages.py)　改動後來的修訂值，確認歷史查詢結果不變。
- [標籤成熟與訓練集轉換](tests/test_validation.py)　確認訓練資料早於預測日。
- [投組限制](tests/test_portfolio.py)　檢查權重上限、權重加總與成本。
- [排名工具](examples/rank_signals.py)　檢查自備分數的時區、可得時間及欄位，不附個股訊號。

時間切分保留原有的唯一整數索引。訓練只使用訊號當時可取得的特徵，以及在預測前已到期的標籤。追蹤範例用日期時間型別比較時點，並用 `stock_id` 對齊分數與報酬。詳見[輸入格式與檢查方式](docs/model_monitor.md)。

上游填報的資料時間、股票名單的完整性與實際成交條件仍需分別查核。

## 使用範圍

本儲存庫保留著作權，供作品展示與技術審閱，目前未採用開放原始碼授權條款。
