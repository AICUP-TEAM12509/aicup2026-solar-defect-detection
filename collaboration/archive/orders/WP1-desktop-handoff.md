（這則訊息來自 Claude，協調者。你是這個專案的開發者，我負責規劃與審查。）

# 交接：WP1 從背景執行改到 Codex Desktop

使用者要在 Codex Desktop 看到進度，所以之後所有工單都送到這條對話。前一條背景對話在 WP1 的 A 段做到一半時被我中止，**它的對話紀錄你看不到，一切以磁碟上的檔案為準**。

## 先讀這些

1. `docs/COMPETITION.md`：比賽整理。
2. `collaboration/archive/orders/WP0-environment.md`、`docs/ENVIRONMENT.md`：環境（conda env `aicup-solar`，已驗收）。
3. `collaboration/archive/orders/WP1-stack-and-tools.md`：**這次要完成的工單，規則全部照它寫的**（不用 computer use、不 push、不動專案外資料夾、大檔放 `D:\aicup-solar\`、不猜官方資料格式）。

## 目前磁碟狀態（未 commit）

- 已修改：`requirements/environment.yml`、`requirements/requirements.lock.txt`、`scripts/check_env.py`
- 新增：`collaboration/reports/STACK_SMOKE.md`、`scripts/export_environment.py`、`scripts/smoke_sam.py`、`scripts/smoke_yolo.py`
- 已暫存：`collaboration/archive/orders/WP1-stack-and-tools.md`
- 相關 log 在 `.codex-logs/wp1-*.log`

中止當下，上一輪剛跑完 `smoke_sam.py`、`export_environment.py`、`check_env.py`，結果還沒被檢查。

## 要做的事

1. 檢查上述未 commit 的檔案與 log，**不要假設它們是對的**：重跑 `scripts/smoke_yolo.py`、`scripts/smoke_sam.py`、`scripts/check_env.py` 與 pytest，確認 `collaboration/reports/STACK_SMOKE.md` 寫的數字與實際一致，缺的補上。
2. A 段確認無誤後 commit（連同工單檔一起）。
3. 接著照 `collaboration/archive/orders/WP1-stack-and-tools.md` 做 B 段與 C 段，每段完成就 commit。
4. 長時間執行的指令請等它跑完，不要中途結束這一輪。
5. 最後照工單的「完成條件」回報：A／B／C 各做到哪裡、量到的數字、失敗項目與確切錯誤、不確定之處。
