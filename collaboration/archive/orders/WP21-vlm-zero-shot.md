（這則訊息來自 Claude，協調者。）

# WP21：本機 Qwen3-VL 零樣本模組異常評分（跨場地訊號）

任務檔：`collaboration/tasks/linick-wp21-vlm-zero-shot.json`。請先讀 AGENTS.md、PROTOCOL、STATUS，把任務改成 claimed→running，再開工。

## 背景
- Public LB 最佳是 cand-wp12-d 0.6203，分項 solar_panel .93、crack .18、hotspot .26（blob6 版 hotspot .287）。第一名 0.9223，表示異常類別要到大約 .85。
- 所有在訓練集上學出來的模型（WP14 CNN、WP16 外部資料、WP20 YOLO-OBB）都只會背訓練場地，留出群組幾乎是 0。唯一能跨場地的是免訓練的 blob z。
- 測試集是沒見過的場地：200 張偽彩色 IR、新的 EO 場景。

## 要做的事
1. **評分器**：用已下載的 Qwen3-VL（優先 8B bnb-4bit，顯存不夠就改 4B）逐模組打分。
   - 輸入是轉正後的模組裁切，沿用 module_cls 的裁切，可放大或加一點周邊脈絡。
   - 分數 = 「yes」對「no」的 token log-prob 差，不做任何微調。
   - IR 問熱斑（局部異常高溫），EO 問裂痕或碎裂、破損。
   - 開跑前先在任務檔寫死最多 6 個 prompt，不能邊看結果邊加。
2. **驗證**：因為完全不訓練，所有訓練群組都是誠實的驗證資料。
   - 報各群組的 AP，以及用官方軟性計分（official_scoring.py）算出的 F1。
   - 在完全相同的模組上，和 blob z（IR）、目前的 CNN 比較。
   - IR 還要對訓練裁切的套色版本（現有的 palette 模擬）再評一次，因為測試有偽彩色圖。
3. **融合**（只用訓練集選）：
   - VLM 單獨使用；
   - VLM 與 blob z 名次平均；
   - 用 VLM 當 z 在 [4,8) 區間的閘門，因為這個區間的訓練 precision 只有 .09–.15，最需要第二訊號。
4. 只要有融合方式在訓練集各群組平均 AP 上贏過 blob z，就從 WP12 快取自動產生候選檔（`scripts/wp12_blob_candidate.py`／`pipeline.py reassemble`），跑官方檢查、記 SHA。**不上傳。**
5. EO crack 也照同樣方式比較。重點看非 G04 群組（G01、G07），因為那裡 CNN 最弱。

## 規則
- 不用測試標註、不在測試影像上做 pseudo-label 或自監督、不看測試影像來調參。
- 影像、裁切、標註、預測都不進 git。每次 commit 前 `python -I scripts/check_private_assets.py` 必須 PASS；不要 `git add -A`；不要動工作區裡未 commit 的 WP11 檔案。
- 一次只跑一個 GPU 工作。GPU 被 llama-server／Ollama 佔住時就等它卸載，不要殺。
- 吞吐量先用小樣本量（例如每群組 50 個模組），估總時間後再全量跑；預算 6 GPU 小時。
- 完成後填 handoff（摘要／next_action／evidence），把狀態改成 review，`python -I scripts/collaboration.py validate` 通過後 commit（不 push）。

有不確定的地方寫在最後訊息裡，我會逐項回覆。
