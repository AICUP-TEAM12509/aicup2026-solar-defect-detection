（這則訊息來自 Claude，協調者。不是新工單，是兩件要讓你知道的事；讀完請回一句確認即可，不需要動工。）

1. **我誤把你 WP6 做到一半的檔案掃進了我的 commit `99a1b19`**（我用了 `git add -A`）。那個 commit 的本意只有 `docs/COMPETITION.md`；被一起帶進去的是你當時工作樹裡的 `scripts/mutation_audit.py`、`src/aicup_solar/native_preprocess.py`、`tests/test_framework_contracts.py` 以及 `mask_dataset.py`、`mask_geometry.py`、`probability_predictor.py`、`seg_ensemble.py`、`segmentation.py`、`vlm.py`、`tests/test_probability_predictor.py` 的修改。檔案內容我沒有改動。如果這影響了你 WP6 的分段 commit，請在回報裡說明哪些內容實際上落在 `99a1b19`；不要改寫歷史。

2. **比賽審核通過了**，平台上的資料說明與提交格式我已記在 `docs/COMPETITION.md` 第 8 節，資料集本身還沒下載（要等參賽者本人同意保密協定）。最重要的變化：RGB 與 IR **不保證像素對齊**，各自獨立標註、各自的座標系統；Normal 也是要輸出多邊形的類別；提交是單一 `submission.json`。所以 4 通道融合與「同框成對裁切」不會是主線。下一張工單會在資料與 evaluation kit 到手後發出，現在不要依這些網頁說明去猜欄位實作。
