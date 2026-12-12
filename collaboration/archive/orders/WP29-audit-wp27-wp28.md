（這則訊息來自 Claude，協調者。）

# WP29：稽核 WP27／WP28（同機型 PV-HSD 驗證與塗黑偵測器）

開工前先讀 AGENTS.md、PROTOCOL 和 STATUS，再看 `collaboration/tasks/linick-wp27-pvhsd-module-validation.json`（55544ce）與 `linick-wp28-masked-detector.json`（60876ba）。新建 `collaboration/tasks/linick-wp29-audit-pvhsd.json`，狀態依序 claimed→running→review。

## 背景
- WP27：`scripts/wp27_pvhsd_module_eval.py` 用我們的 IR 切分模型切 PV-HSD 依序列留出的 val（600 張），模組外塗黑，逐模組算 blob z 和偵測器最大信心；label＝PV-HSD 熱斑框中心落在模組×0.9 內。結果：blob z AP .25、YOLO11s .91。
- WP28：`scripts/wp28_pvhsd_masked.py` 做塗黑版 PV-HSD，用 `scripts/wp25_pvhsd_train.py` 重訓（`D:/aicup-solar/runs/wp28/y11s-masked`）；`scripts/wp28_mean_scores.py` 把新舊偵測器取平均（PV AP .933）。
- 候選 `submissions/cand-wp28-z6-mean02-splitir.json`（sha eb550c33…，hotspot 1111）。是明天的首選上傳，所以要先確定沒有 bug。

## 要查的項目（逐項寫進任務檔）
1. **重現**：從 `D:/aicup-solar/runs/wp22/cache-gate-z6.json` 依序跑 mean scores → `wp25_det_gate.py --det … --t 0.2` → `wp23_split_merged.py` → `pipeline.py reassemble --thr-eo .1 --thr-ir .1`，輸出到新檔名，確認 sha 與 eb550c33… 一致。
2. **洩漏**：WP28 重切後的 train／val 序列沒有重疊；塗黑版 val 和 WP27 用的 `runs/wp25/val.txt` 是同一批序列。確認 WP27 評估的 600 張沒有任何一張被拿來訓練 y11s 或 y11s-masked。
3. **標註對應**：抽 5 張 PV-HSD val 圖，畫出保留的模組、塗黑範圍、GT 框、label=1 的模組，存 scratch（不進 git），確認框中心落點與 label 一致、YOLO 正規化座標換算正確（640×512）。
4. **縮放**：`wp28_pvhsd_masked.py` 會把 5:4 的大圖縮到 640×512。確認縮放後的 label 仍對得上。另外檢查 WP27 的評估在 val 遇到大圖時是否也一致處理；如果沒有，請說明影響。
5. **mean 分數**：確認兩個分數檔的模組順序與幾何指紋相同，平均沒有錯位；gate 只動偽彩色 IR、不動 small、灰階 IR 和 EO。
6. **合理性**：測試偽彩色幀上平均分數 ≥.2 的比例（5.8%）和 PV-HSD（6.2%）接近。檢查這是否可能是塗黑邊緣造成的假象，例如偵測框集中在模組邊界。統計框中心到模組邊界距離的分布，和 PV-HSD 比較。
7. 發現 bug 就修正、補測試，並重做候選。

## 規則
- 不用測試標註，不在測試影像上做 pseudo-label 或自監督，不依測試影像調參。
- 影像、標註、預測、權重不進 git；commit 前 `python -I scripts/check_private_assets.py` 必須 PASS。不要 `git add -A`，不要動未 commit 的 WP11 檔案。
- 一次只跑一個 GPU 工作；Ollama／llama-server 佔用時就等，不要殺。
- python 用 `C:/Anaconda/envs/aicup-solar/python.exe -I`；ultralytics 相關要在 `D:/aicup-solar/weights/ultralytics` 當 cwd 執行。
- 完成後填 handoff、狀態改 review，`python -I scripts/collaboration.py validate` 通過後 commit（不 push）。**不上傳。**

有不確定的地方寫在最後訊息裡，我會逐項回覆。
