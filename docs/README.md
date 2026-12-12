# 文件導覽

## 現行入口

| 文件 | 查什麼 |
| --- | --- |
| [STATUS.md](../collaboration/STATUS.md) | 本次環境狀態、阻礙與下一步 |
| [COMPUTE.md](COMPUTE.md) | 遠端 API 契約、compute CLI、模擬後端與設定分工 |
| [協作協議](../collaboration/PROTOCOL.md) | 兩人各自算力、Agent 任務認領、統一結果與交接 |
| [COMPETITION.md](COMPETITION.md) | 競賽規則、來源差異、繳交階段 |
| [SUBMISSION.md](SUBMISSION.md) | 實際 JSON 格式、限制與格式檢查 |
| [SCORING.md](SCORING.md) | kit 評分契約與本地代理分數限制；其中測試紀錄來自先前環境 |

## 操作與技術契約

- [ENVIRONMENT.md](ENVIRONMENT.md)：既有環境安裝說明；歷史命令須核對本機路徑。
- [PIPELINE.md](PIPELINE.md)：既有管線設計與入口，含當時實作紀錄。
- [TOOLS.md](TOOLS.md)：通用模組契約。

研究、基線、實驗結果、審查報告、彙總證據與舊工單已集中到 [協作工作區](../collaboration/README.md)，其 [報告目錄](../collaboration/reports/catalog.json) 保留歷史來源及尚未重現標記。現行任務與交接也從該區開始，不另在 docs 維護一份任務清單。

## 避免誤用的執行入口

- `scripts/prepare_official.py`：官方資料讀取及稽核，需實際依賴與正確路徑，不是訓練。
- `src/aicup_solar/official_export.py`：官方格式匯出實作；配合 SUBMISSION 的格式檢查流程。
- `scripts/export_submission.py`：舊的 internal JSON demo，不能當作官方提交工具。
- `scripts/smoke_official_export.py`：空預測接線檢查，不是模型結果。
- `synthetic*`、`smoke*`、`scoring_placeholder.yaml`：合成或接線驗證用途，不以其分數判斷競賽品質。
- `train_seg.py`、`train_text.py`、`cv_seg.py` 等訓練入口：先核對依賴、設定、資料、資源與輸出位置，不直接照抄歷史命令。

## 文件維護約定

現行狀態更新 STATUS，規則更新 COMPETITION，格式更新 SUBMISSION。實驗結果留可追溯的環境、設定與證據；歷史文件若被新結論取代，補註取代關係。調整程式目錄前先查設定、測試與腳本引用，避免單純搬檔造成失效。
