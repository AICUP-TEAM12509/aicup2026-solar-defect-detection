# 目前狀態

更新：2026-11-16。此處只描述本次工作階段確認的狀態；既有 WP 報告的測量來自先前環境，尚未在本機重現。

## 已確認

- 專案 clone 至 `F:/AICUP/aicup-solar`。
- 正式資料在 `F:/AICUP/資料集/`：訓練 EO／IR 各 1,046 張 JPG 與同數 JSON，測試各 696 張 JPG。已核對檔案數，尚未逐檔驗證影像、標註及檔案完整性。
- 補充資料及 `author-kit_1012` 已存在；規則與提交格式已整理。
- Git、uv、uv 管理的 Python 3.13 與 Harness² CLI 已安裝；這不是模型訓練依賴已完成安裝的證明。
- Harness² 登入與 doctor 通過，dry-run 可規劃任務；一輪 Codex 文件檢查成功。
- Harness² 後續改進遇到 stdin 非 UTF-8，status／續跑遇到 WinError 87；本次程序已停止，尚無完整成功的最佳化結果。
- 已建立雙人／雙 Agent 協議、共用任務與結果格式、各自資源設定範例，以及不需 GPU 的協作紀錄檢查器；尚未與隊友完成實際交接。
- 既有研究報告、彙總證據與歷史工單集中到 collaboration/reports、evidence、archive/orders；舊紀錄未視為本機重現或新協議成功實驗。

## linick 端（D:/aicup-solar 機器）併入狀態，2026-11-17

- 合併 johnlai0719 的結構整理（65df491）與 linick 端 WP9～WP12 commit。WP9～WP11 報告移到 `collaboration/reports/`（catalog 標 legacy-unverified），彙總證據移到 `collaboration/evidence/`，WP9b～WP11 工單移到 `collaboration/archive/orders/`；對照見 `archive/path-migrations.json`。
- 會寫報告的腳本（`report_generated_validation.py`、`report_relative_thermal.py`、`wp11_report_baseline.py`）已改寫到新位置。
- 合併後在 linick 機器 `aicup-solar` conda 環境：`collaboration.py validate` 通過，pytest 254 passed／16 deselected。
- Public LB 已上傳 sub03＝0.57（2026-11-16）。WP12（免訓練 IR 熱斑／EO 碎裂分數）程式已進 master，尚未有新提交。
- 這些 WP 尚未改寫成 `tasks/` 任務；之後新工作照協議先開 task。

## 尚未完成

- `configs/official_paths.yaml` 與多數既有設定仍有舊機器 `D:/aicup-solar` 路徑。
- 本機未執行模型訓練，也未產生正式模型提交。
- 學校 VPN／SSH、GPU 環境、排程方式與儲存位置尚未確認。
- 已建立提交、查詢、取消及結果 CLI、mock 與 HTTP 用戶端；學校端 gateway／SSH／排程後端尚未實作，見 COMPUTE.md。
- 結果與交接格式已有協議及本機驗證；資料版本、驗證切分與評分版本的實值、各人資源預算仍待共同確認，遠端尚未落實執行。

## 建議順序

1. 確認學校主機 OS、SSH 與 Slurm 等排程介面，不在 repo 記錄憑證。
2. 建立對應環境的資料與產物路徑設定，核對資料完整性及 group 切分。
3. 固定程式版本、驗證切分、實驗設定與指標回傳格式。
4. 跑通一次人工指定的小型遠端實驗，再擴充到 Agent 自動提交。
5. 最後接入 Harness²，評估它是否改善實驗分析與操作品質。

上述為工作順序，不代表已取得正式訓練或雲端支出授權。
