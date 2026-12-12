# 遠端運算介面

本機分析 → 實驗規格 → compute CLI → 後端 → 結果 JSON → 本機分析。

兩位隊員可各選自己的後端，任務認領與結果交換依 [協作協議](../collaboration/PROTOCOL.md)。`configs/local/participant.example.json` 是資源別名映射範例，尚非 CLI 自動選擇器；選定資源後，明確以 `--config` 指定對應 compute 設定。

目前提供可用的 mock 後端與 HTTP 用戶端；**沒有部署伺服器，也還沒有 SSH／Slurm 執行器**。Harness² 尚未自動整合此 CLI。先用相同契約驗證流程，學校端確認後再實作 gateway，不需要重寫分析端。

## 本機試用

以已安裝的 Python 執行，無須模型套件或 GPU。在 repo 根目錄：

```powershell
python -I scripts/compute.py submit configs/experiments/smoke.example.json
python -I scripts/compute.py status <回傳的job_id>
python -I scripts/compute.py result <回傳的job_id>
python -I scripts/compute.py cancel <回傳的job_id>
```

範例的全零 commit 僅為占位；正式任務換成已同步到遠端的完整 Git commit。mock 將任務保存在忽略的 `runs/compute-mock/`，狀態只有 queued／cancelled，result 永遠 ready=false，沒有假分數或訓練結果。不要依 queued 判斷真的有遠端工作。

## 設定分工

| 設定 | 用途 |
| --- | --- |
| `configs/compute/mock.json` | 預設模擬後端 |
| `configs/compute/remote.example.json` | 未來 gateway URL、認證環境變數名稱、網路逾時 |
| `configs/experiments/*.json` | 任務、程式 commit、資料版本、模型參數與資源預算 |
| `configs/local/official_paths.example.yaml` | 本機正式資料路徑範例 |
| 既有根層 YAML | 歷史模型／管線設定，尚未全面遷移；不得假設已能直接與新 gateway 串接 |

複製 remote 範例成 `configs/compute/remote.local.json`，設定真實網址。憑證透過 `AICUP_COMPUTE_TOKEN` 環境變數提供，不寫入 JSON、日誌或 Git。CLI 以 `--config configs/compute/remote.local.json` 切換後端。範例網址無法使用，並未自動連線學校。

## 預留 HTTP 端點

以下是待學校端實作的 API 契約；用戶端已支援呼叫。URL 基址可包含 gateway 前綴。

| 方法 | 路徑 | 意義 |
| --- | --- | --- |
| POST | `/v1/jobs` | 提交實驗 JSON，回傳 job_id、state |
| GET | `/v1/jobs/{job_id}` | 查詢排隊、執行、完成或失敗狀態 |
| POST | `/v1/jobs/{job_id}/cancel` | 請求取消；回覆實際狀態 |
| GET | `/v1/jobs/{job_id}/result` | 取得結果摘要與產物位置 |

採 JSON 請求／回應；設定 token_env 時帶 `Authorization: Bearer ...`。用戶端不自動重試 POST，避免網路逾時重複提交。逾時不代表工作未被接收；正式 gateway 應補上冪等提交及按客戶端請求 ID 查詢機制，再開放自動重試。

實驗必填 schema_version=1、name、完整 git_commit、task、dataset_version、parameters 及 resources（gpus ≥ 0，timeout_minutes ≥ 1）。task 是遠端預先註冊的工作名稱，不是任意 shell 指令；本機不驗證遠端是否有該 task、資料或 commit，由 gateway 執行前核對。不可在規格夾帶影像、標註或憑證。

建議遠端狀態集合：queued、running、succeeded、failed、cancelled。result 回應包含 job_id、state、ready、metrics、artifacts；未完成時 ready=false、metrics=null。完成時另記錄實際 commit、設定雜湊、資料版本、耗時、日誌位置與產物雜湊；失敗應附可讀錯誤原因。產物先回傳遠端位置，不由本機自動下載未知路徑。

## 接學校資源時要實作

1. 確認 VPN、SSH、主機 OS、儲存與 Slurm 等排程方式。
2. gateway 驗證身分、任務白名單、參數與 GPU／時間／併發上限，映射資料版本至遠端資料路徑。
3. 在指定 commit 的隔離工作區排程；工作生命週期不依賴本機 VPN 或 SSH 連線。
4. 持久化 job_id 與排程 ID；重連可查詢，取消必須落實到排程器與子程序。
5. 統一輸出驗證指標、錯誤、設定及產物索引；先驗證一次非訓練工作，再小型訓練。

現有用戶端是接口骨架，不宣稱已具備上述伺服器能力。正式訓練預算與執行授權另外確認。
