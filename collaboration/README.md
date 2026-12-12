# 協作工作區

兩位隊員與各自 Agent 共用此區的任務、研究、實驗結論與交接；Agent 先讀 [協議](PROTOCOL.md) 與 [索引](index.json)，再看 [目前狀態](STATUS.md)。

| 區域 | 存放內容 | 維護方式 |
| --- | --- | --- |
| `tasks/` | 現行任務、owner、預算、狀態及 handoff | 認領／接手依協議合併確認 |
| `results/` | 新實驗的結構化結果 JSON | 每次實驗獨立一檔，與 task 互相引用 |
| `reports/` | 研究分析、比較表、基線、環境驗證及審查報告 | 由 task/result 引用；標清來源及驗證範圍 |
| `evidence/` | 小型、可公開的彙總測量 JSON | 每次使用唯一檔名；不混入私有原始資料 |
| `templates/` | 任務／結果範本 | 不當作執行紀錄 |
| `archive/orders/` | 舊 WP 工單與交接 | 歷史參考，不重新授權執行 |
| `archive/path-migrations.json` | 舊位置對應新位置 | 用於追查搬移，不作實驗紀錄 |

## 新工作的分配與歸檔

先在 tasks 認領，再以共用實驗規格搭配自己的運算設定執行。結果先寫 results，再有需要才新增 reports 分析文章與 evidence 彙總檔。把這些路徑放回 task 的 handoff.evidence，隊友就能從同一個任務找到實作、結果與下一步。

新報告建議命名 `<task_id>--<experiment_id>.md`，開頭標示 task_id、experiment_id、作者代號、程式版本、結論與限制。多個人的補充透過 PR 審閱，不覆蓋其他人的實驗結果。硬體、完整日誌、權重與資料仍在各自運算儲存，Git 只放可分享的摘要及產物識別。

## 搬入的舊紀錄

[歷史報告目錄](reports/catalog.json) 列出此次搬入的報告。它們來自先前工作環境，尚未在目前雙人資源上重現；不補造 owner、commit、任務認領或成功結果來讓舊數據看似符合新協議。需要重驗時建立新 task，再產生新 result 並引用舊報告。

固定競賽規則、提交與評分契約、程式操作說明仍在 `../docs/`。可執行的實驗參數仍在 `../configs/experiments/`，協作紀錄只引用設定，避免維護兩份參數。
