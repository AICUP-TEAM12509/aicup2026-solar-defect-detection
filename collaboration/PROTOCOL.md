# 雙人／雙 Agent 協作協議 v1

這個區塊是兩邊 Agent 的共同入口。`AGENTS.md` 供會自動讀取該檔的 Agent 使用；其他 Agent 請由使用者指定先讀本文件與 `index.json`。協議是 Git 交換的結構化任務與結果，不是即時訊息服務，也不會自動啟動其他 Agent。

## 各自運算，共用實驗

每人使用自己的 clone／worktree、分支、登入與運算資源。Git 共用程式、實驗規格、任務與結果摘要；資料、完整日誌、權重與預測留在各自儲存空間。需要集成時，透過隊內核准的私有管道交換產物並核對 SHA256。

共享設定使用邏輯資源別名（例如 member-a-gpu、member-b-gpu），不寫主機地址或個人絕對路徑。每人在 `configs/local/participant.local.json` 填 participant_id 和自己的別名映射；對應 compute 設定使用被 Git 忽略的 `*.local.json`。遠端資料目錄依各自環境映射，不要求兩台機器路徑相同。

## 協作紀錄

| 檔案 | 用途 |
| --- | --- |
| `tasks/<task_id>.json` | 假設、任務負責人、狀態、驗證規格、進度及交接 |
| `results/<experiment_id>.json` | 一次實驗的版本、結果、耗時、產物索引與限制 |
| `templates/` | 複製用範本，不視為已執行或已認領 |
| `reports/`、`evidence/` | 共用研究報告與小型彙總證據，由 task/result 引用 |
| `archive/orders/` | 歷史工單；不視為現行任務或執行授權 |
| `configs/experiments/` | 可傳給 compute CLI 的實驗規格 |

檔名 ID 使用小寫英數及 `-`／`_`。實驗 ID 建議 `<participant>-<UTC日期時間>-<短名稱>`，避免兩邊重複命名。相同任務的多個實驗使用不同 experiment_id。participant_id 是固定隊員代號，不是每次更換的 Agent 名稱。

## 任務流程與衝突處理

1. 開始前同步共同分支，讀 STATUS、所有非 done 任務與相關結果。提案放一個 task JSON，寫清楚假設、交付、驗證與 GPU 預算。
2. 狀態：open → claimed → running → review → done；可進 blocked 或 cancelled。claimed／running／review／done 必須有 owner；blocked 保留 owner 與具體原因。不要把「等待網路」當作成功。
3. 認領透過短分支／PR 修改 owner、resource_alias、status、updated_at，revision 加一；**以共同分支合併結果為準**。合併前再次確認 owner，若同時認領產生衝突，先協調誰負責。未合併的 branch 或本機檔案不是鎖，不能據此兩邊同時開跑昂貴實驗。
4. 真正跑實驗前，將程式與實驗規格同步為可取得的 commit。從自己的 local profile 選後端，以 `compute.py --config ... submit ...` 提交。把 resource_alias、job_id 與 experiment_id 寫回 task；VPN 中斷後查原 job_id，不直接重送。
5. 完成後新增 result 記錄、交付變更，以 PR 進 review。reviewer 對照指標、版本及證據後標 done。模擬、失敗或只回傳 job_id 不能標成成功訓練。
6. 只修改自己認領任務。接手別人的工作，先經 GitHub Issue／PR 或本人確認，在 handoff 中留下前 owner、原因與接續點，再合併 owner 變更。updated_at 過舊不代表可以自動搶走工作。

不要靠自動合併解決同一 task 的 owner／revision 衝突。優先每個任務一份檔案、每個實驗一份結果，避免兩邊反覆改同一份大清單。GitHub Issues 可用來討論，JSON 用作 Agent 可讀的交接依據；目前沒有替你建立 Issue 或傳訊息。

新報告及 evidence 以 task_id／experiment_id 命名並在 handoff.evidence 引用；共用參數只存 configs/experiments，勿在協作區複製另一份。舊報告的搬移不代表重現，依 reports/catalog.json 標示 legacy-unverified；不得替歷史資料補造新協議的成功 result 或認領人。

## 版本與公平比較

任務的 validation 必須寫 dataset_version、split_sha256、evaluator_version；尚未固定可為 null，但正式成功的結果必須填實值。結果記錄完整 code_commit、原始實驗 spec 的 SHA256、相同驗證識別及硬體概要。

只在資料版本、切分雜湊與評分版本一致時比較為同組實驗；硬體／精度、種子、batch 等差異須留在 spec 或 limitations。以訓練 group 切分，不以排行榜反覆試探代替本機驗證。metrics 的值只接受有限數字；無結果用 null，禁止填 0 冒充量測。

成功結果可列產物邏輯位置（例如 member-b-store:experiments/<id>/best.pt）與 SHA256，不將權重或個別測試答案進 Git。引用檔案應可由隊友經私有管道取得；尚未分享需在 limitations 註明。不是看見指標就宣稱已獨立重現。

## Agent 交接內容

task 的 handoff 固定包含 summary、next_action、blockers、evidence。完成一輪工作就更新，包含失敗。證據使用 repo 相對路徑或不含憑證的邏輯產物位置，不貼私有影像、reason 原句或認證 URL。

交接訊息可直接提供：「先讀 AGENTS.md 與 collaboration/index.json，再接 task_id，核對 owner／revision，依 handoff.next_action 繼續」。接收方仍需取得 Git 更新，協議不會自行傳遞訊息。

## 目前能力及邊界

`scripts/collaboration.py validate` 檢查任務／結果格式、基本跨檔引用與必要來源資訊；不提供分散式鎖、Git 同步、自動調度、成果上傳、憑證管理或預算執行。GPU 上限由實際 gateway／排程器執行。正式比賽提交由指定隊員操作，兩個 Agent 不自行上傳排行榜。
