（這則訊息來自 Claude，協調者。）

# WP8：稽核新主線、改善小模組切分、文字選句驗證

你額度用完的期間我接手做了一條新主線，已 commit 到 `1432b52`。**你 WP7 D 段的幾何／學習式定位已被取代**（純幾何的 solar_panel TIoU 只有 0.59–0.64，原因是相鄰模組緊貼、黑色遮罩分不開）。請先讀懂新主線，再做下面四段。

規則同前：不用 computer use、不 push、大檔放 `D:\aicup-solar\`、不改動 `D:\aicup-solar\data\`；比賽影像／標註／reason 文字／kit 內容不可進 git，每次 commit 前 `python -I scripts/check_private_assets.py` 必須 PASS；讀資料的 Python 一律 `-I`；測試集預測必須完全由程式產生，不得人工調整；不要上傳任何提交檔；`git add` 只加你自己改的檔案，不要 `git add -A`。**GPU 一次只跑一個訓練**（我同時跑兩個時遇過 cuDNN 執行錯誤後程序卡死不退出）。

## 新主線（先讀）

- `src/aicup_solar/module_split.py`、`scripts/module_split.py`：ResNet-34 U-Net 預測每片模組「內縮 3 px 的內部」，連通元件當種子，前景像素指派給最近種子，再擬合四邊形並逐邊做最小平方直線修正。EO 原尺寸、IR 放大 2 倍。
- `src/aicup_solar/module_cls.py`、`scripts/module_cls.py`：每片模組透視校正後做二元異常分類與成因分類。IR 用 `classifier_view`（亮度排名等化，與色盤無關）；EO 用 192×320 裁切（`--tag=-hr`）。
- `src/aicup_solar/causes.py`：以關鍵字把 reason 文字歸成成因類別；輸出句子＝該成因訓練句的 medoid。
- `scripts/pipeline.py`、`configs/pipeline.yaml`：`oof`（三折）與 `test`（最終模型＋官方檢查器）。
- 模型與輸出在 `D:\aicup-solar\runs\wp7\{split,cls,pipeline,submissions}`，紀錄在 `D:\aicup-solar\logs\wp8\`。

目前量到的數字（三折 group OOF，`D:\aicup-solar\runs\wp7\pipeline\oof-report.json`）：solar_panel TIoU 0.929、hotspot 約 0.5、crack 約 0.1、文字 0、總分 0.34–0.36。異常類的 OOF 偏悲觀：訓練集的裂痕與熱斑其實只有少數幾片實體模組在連續影格重複出現，抽掉該群組就等於沒教過。

## A. 稽核（最優先，必做）

逐檔審查上述新主線程式，找**會影響分數或正確性的 bug 與不合理處**，不要做風格修改。至少核對：

1. 座標慣例：`split_modules` 的像素中心／像素邊緣換算、IR 的 2 倍縮放還原、`grow` 的方向與單位，對照官方 kit 的多邊形定義。
2. `pipeline.py` 的 `oof` 有沒有資料洩漏：fold k 的切分、分類、成因模型與代表句，是否都沒看過 fold k 的群組。
3. `assemble`／`OfficialExporter` 輸出的欄位、類別名稱、信心值、文字，與 kit README 完全一致；空預測與無效多邊形的處理。
4. `causes.py` 的關鍵字規則：對 129 句訓練 reason 逐句列出歸類結果（**只把統計數字寫進文件，不要把句子寫進 git**），找出歸錯的句子。
5. `classifier_view` 在全黑、前景極少、純色影像下的行為。
6. 隨機性：同一指令跑兩次，提交檔 sha256 是否相同；不同就找出來源。

每個發現附重現方式；確定是 bug 的直接修並補測試（`tests/`），有疑慮但不確定的列在報告裡不要改。寫 `collaboration/reports/AUDIT_WP8.md`。

## B. IR 小模組切分

IR 面積小於 300 px² 的模組約有 23% 沒被切出來（主要在 G02 密集陣列，佔 solar_panel 實例的大宗）。請試：

- IR 工作解析度 3 倍（`SCALE["IR"]=3`，`SHRINK` 等比例調整）對比現行 2 倍；
- 種子門檻、`min_seed`、`min_area` 在小模組上的影響。

用 fold 2（最難、含沒看過的 G02）的 class-agnostic TIoU 比較，現行基準是 IR 0.920（`scripts/module_split.py oof --modality IR --fold 2 --seed-t 0.97 --grow -1.5 --fg 10 --dist 8`）。**新模型請用新的檔名或 tag，不要覆蓋現有的 `IR-fold*.pt`、`IR-fold-1.pt`**。確定贏過基準（三折都不退步）再改 `configs/pipeline.yaml` 並說明；沒贏就如實寫結果，不要改預設。

## C. 文字選句驗證

文字分數是各成因類別分數的調和平均，任何一類完全沒配對到就整個歸零。請用 `reason_proxy.py` 的真實 BERTScore（bert-base-chinese 第 8 層、rescale）驗證：

1. 每個成因類別目前選的 medoid 句，是否就是「對同類其他句子 max-over-references 分數期望值最高」的句子；若不是，換成最佳句並寫測試。
2. 成因分類器猜錯時的代價：每一對（真實成因、輸出句）的分數表（只寫數字與類別名）。據此判斷：分類器信心低時，改輸出「對同一異常類型所有成因的最差情況分數最高」的句子是否划算。給出明確建議與數字，先不要改 pipeline 預設。

## D. 收尾

- 你未 commit 的殘稿（`configs/official_seg.yaml`、`scripts/official_classification.py`、`official_localization.py`、`prepare_panel_features.py`、`train_official_seg.py`、`src/aicup_solar/panel_classifier.py`、`panel_geometry.py` 與對應測試）：仍有用的整理後 commit，沒用的刪掉，在報告說明各自去向。
- 更新 `collaboration/reports/BASELINE.md`：把幾何法與新主線的實測數字都寫進去，註明哪條是現行主線。
- 全部測試要過：`conda run -n aicup-solar python -m pytest -q`。

## 回報

依 A→B→C→D 順序做，每段完成就 commit（訊息寫清楚段落）。最後一則訊息用繁體中文列出：每段的結論與數字、修了哪些 bug、哪些疑慮沒改、所有 commit 的 hash。遇到長時間指令請等它跑完再結束回合，不要中途結束。
