（這則訊息來自 Claude，協調者。）

# WP26：稽核 WP25 外部熱斑偵測器流程，並做分組驗證的模組融合

開工前先讀 AGENTS.md、PROTOCOL 和 STATUS，再看 `collaboration/tasks/linick-wp25-external-hotspot.json`（commit e4b4a08、70fcf0e）。新建任務檔 `collaboration/tasks/linick-wp26-audit-fusion.json`，狀態依序 claimed→running。

## 背景

- Public LB 最佳是 .6203，第一名 .9223。hotspot 分項約 .29，是最大的槓桿。
- WP25 用外部資料集 PV-HSD-2025 訓練了 YOLO11s 熱斑點偵測器。
  - 資料在 `D:/aicup-solar/external/pvhsd2025/x`，切分在 `D:/aicup-solar/runs/wp25/{train,val}.txt`，依序列分組。
  - 權重在 `D:/aicup-solar/runs/wp25/{y11s,y11m,y26m}/weights/best.pt`。
- 偵測器的用法：在測試偽彩色 IR 幀上，模組內最大信心 ≥.4 就升為 hotspot，見 `scripts/wp25_det_gate.py`。
- 產出的候選是 `submissions/cand-wp25-z6-det04-splitir.json`，sha `afef1ff9…`，比 wp23 多 151 個熱斑。還沒上傳。
- 測試分數 `D:/aicup-solar/runs/wp25/test-det-scores.json`（11s）和 `test-det-scores-y26m.json`（26m）都已算好。

## 第一部分：稽核（請把結果逐項寫進任務檔）

1. **重現候選**：從 `D:/aicup-solar/runs/wp22/cache-gate-z6.json` 依序跑 `wp25_det_gate.py --t 0.4` → `wp23_split_merged.py` → `pipeline.py reassemble`。輸出寫到新的檔名，確認 sha 和 `afef1ff9…` 一致。
2. **對齊**：檢查 `wp25_det_scores.py` 的模組順序、`test-blob-scores.json` 的 z／small、快取 `raw.anomaly` 三者是否逐模組對齊。
   - 抽 5 張圖畫出模組框和偵測框，存到 scratch（不要進 git），確認偵測框中心確實落在被升級的模組內。
3. **座標**：確認偵測時 BGR／RGB 和座標系沒有搞錯。
   - 原圖是 640×512。檢查 `model.predict` 傳入的 BGR 陣列和 boxes.xyxy 是否都在原圖座標。
4. **資料洩漏**：確認 PV-HSD 依序列重切後，train／val 沒有序列重疊。同時檢查和我們的測試圖沒有重複影像（感知雜湊相似度 ≥.95 要列出來）。
5. **排除條件**：確認 det gate 不會碰到灰階 IR 和 EO。確認 small 模組有被排除，以及被升級的模組會從 solar_panel 移除、不會重複輸出。
6. 發現 bug 就修正、補測試，並重做候選。

## 第二部分：分組驗證的模組融合

目標：找到在留出群組上贏過「blob z 單獨」和「det≥.4 規則」的偽彩色模組判定方式。

1. **資料**：訓練 IR 的 G01–G04 模組，用 `D:/aicup-solar/runs/wp26/test_palette_curve.npy（已複製）` 的測試色盤渲染。
   - 參考 `D:/aicup-solar/runs/wp26/det_eval.py`：灰階 → CURVE[g]，背景保持黑色，再做 JPEG q90。
   - 兩個檔都已經複製到 `D:/aicup-solar/runs/wp26/`。
2. **每個模組的特徵**：
   - 11s 和 26m 的最大信心、框數；
   - blob z、模組平均亮度 z；
   - 模組面積相對中位數。
3. **模型**：只用簡單模型（logistic regression，或最多 3 層深的 GBM），依群組做 leave-one-group-out。
   - 報各群組的 AP，以及新增模組（z<6）的 precision 和數量。
   - 基準是 blob z 和 det≥.4 規則。
4. **注意**：這個渲染重現不了測試雜訊（測試偽彩色峰值的 MAD 約是訓練的 2 倍），所以模型不能用絕對門檻。
   - 用排名或相對分數；門檻用「測試偽彩色幀新增數量」對齊 det≥.4 的 151 個，不要用測試影像來調參。
5. 只有 LOGO 平均 AP 和新增模組的 precision 都贏過兩個基準，才自動產生候選。
   - 產生方式是從 wp22 cache 開始，接著跑 split 和 reassemble。
   - 產出後跑官方檢查、記錄 sha。**不上傳。**

## 規則

- 不用測試標註，不在測試影像上做 pseudo-label 或自監督。
- 影像、裁切、標註、預測、權重都不進 git。每次 commit 前 `python -I scripts/check_private_assets.py` 必須 PASS。
- 不要 `git add -A`，不要動未 commit 的 WP11 檔案。
- 一次只跑一個 GPU 工作。llama-server／Ollama 佔用 GPU 時就等，不要殺。
- python 用 `C:/Anaconda/envs/aicup-solar/python.exe -I`（conda run 的輸出接 pipe 會 abort）。
- 完成後填 handoff，把狀態改成 review，`python -I scripts/collaboration.py validate` 通過後 commit（不 push）。

有不確定的地方寫在最後訊息裡，我會逐項回覆。
