# WP61 — 最終候選 gdl 建置鏈稽核（Codex）

（這份工單來自 Claude，協調者。）

## 背景
- 目前最佳 `submissions/gdl.json`（sha256 前 8 碼 `8188e11a`，LB 0.8548557）。最終成績看截止前最後一次有效上傳的 private 分數，並審查程式碼與技術文件。
- 11-22～11-27 的建置腳本已收進 `research/scratch_1127/`（commit c86afb5），來源鏈寫在 `docs/FINAL_CHAIN.md`，判讀紀錄在 `docs/SUBMISSION_LOG.md`。
- 腳本需要的中間資料（特徵 JSON、`ed_*.json`、npz）在 `D:\aicup-solar\archive\scratch_833bfa02_20261127\`（不進 git）。

## 要做的事（依序）
1. 把封存資料夾整個複製到 `D:\aicup-solar\runs\wp61\work\`，在那裡跑 `python -I -X utf8 final_build.py gdl_re --eo gcl --ir gsw --add gdp --dry`，確認印出 sha `8188e11a`。（`final_build.py` 讀 `submissions/` 的檔，只要 `--dry` 不會寫檔。）
2. 逐支閱讀並找 bug（不用全掃專案，只看這幾支和它們 `exec()` 的上游）：`final_build.py`、`mk_edit.py`、`mk_gdp.py`（→ `a2add.py` → `a2an.py` → `gptchk.py` → `relfit.py`）、`a2grad.py`、`mk_gcb.py`、`mk_gcl.py`、`mk_g8pw.py`、`topx.py`、`swp.py`。重點：
   - (k, i) 模組索引在不同提交檔之間是否一定對齊（同一幀模組順序與幾何相同）；
   - 98% 門檻（rel）與急降量（drop）的計算有沒有座標、遮罩、NaN 或 off-by-one 問題；
   - TEXT 保護（每個原本有熱斑的 IR 幀仍有熱斑、成因字串不消失）是否真的成立；
   - 有沒有任何地方用到測試標註、LB 逐模組解碼，或用測試集調門檻（規則：只能用外部資料或事先登記的池層級測試）。
3. 稽核 WP59：`wp59_feat.py`（方向、等級並列、NaN、鄰居選擇、MAD 下限）與 `wp59_loo.py`（留一池 NNLS 是否有資訊外洩）。

## 產出
- `docs/WP61_AUDIT.md`：每個發現附檔名與行號、重現方式、嚴重度；沒問題也寫明檢查了什麼。
- `collaboration/tasks/linick-wp61-final-chain-audit.json`（`python -I scripts/collaboration.py validate` 要過）。
- 若發現會改變 gdl 內容的 bug：**不要改 submissions/ 的檔**，只寫修正建議與受影響模組數。

## 限制
- 不要讀任何 token／憑證檔（Vellum、auth.json）；不要 `git push`；不要動 WP11 進行中的檔（scripts/pipeline.py、src/aicup_solar/module_cls.py、tests/test_pipeline_geometry_cache.py、docs/WP11_*、scripts/wp11_*、palette_manifold.py、patch_reference.py 等）。
- 影像、標註、成因文字、kit、權重不進 git；commit 前 `python -I scripts/check_private_assets.py` 要 PASS，只 `git add` 你新增的檔，不要 `git add -A`。
- commit 用 `git -c user.name=Codex -c user.email=noreply@openai.com commit`。
- 不上傳任何東西到比賽平台。
