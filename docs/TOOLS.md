# WP1 B：記憶體內通用工具

範圍：不讀官方資料、不假設類別／提交格式、不實作官方評分。`pyproject.toml（原 pytest.ini）` 把 `src` 加到測試路徑；獨立腳本請使用 `$env:PYTHONPATH='src'` 或在呼叫端設定套件路徑。

## geometry.py

`mask_to_polygons(mask)` 回傳 shapely Polygon list；每個 Polygon 的 `interiors` 保留洞，不可只取 exterior 當完整表示。座標是像素邊界，pixel (y,x) 佔 `[x,x+1]×[y,y+1]`，包含單像素、4-connected 不連通區域。以水平連續區段的方塊 union 建立精確幾何，避免 OpenCV contour 對單像素／洞的位移。`polygons_to_mask(polygons, (height,width))` 逐列取像素中心（含邊界）以限制暫存記憶體。任意向量圖形 rasterize 有取樣損失，但此工具自己產生的遮罩幾何可精確往返。

`repair_polygon` 接 shapely 或 Nx2 外環，使用 make_valid 保留所有有面積部分，丟棄點／線殘留；少於 3 個不同點／共線回傳空 Polygon，非有限座標報錯。`simplify_polygon` 保持 topology、容差非負；`clip_polygon(value,width,height)` 裁到 `[0,width]×[0,height]`。`polygon_iou` 空 union 回傳 0；`iou_matrix(predictions,ground_truth)` 大小永遠為 (P,G)，包含 P 或 G 為 0 的情況。這些約定不是比賽配對規則。

## text_select.py

`select_medoid(sentences, scorer=None, **bert_options)` 回傳 Selection：sentence/index/scores/means。注入 scorer 接收同長度 candidate、reference list，回傳逐對 scalar 分數；`scores[i,j]` 是候選 i 對參考 j 的方向性分數，不假設對稱。平均排除 diagonal；同分選最早位置；重複句保留頻率權重；空輸入報錯，單句回傳它自己。完整矩陣需要 O(n²) 配對，不適合直接對龐大語料全量運行。

預設 `bert_f1` 延遲 import bert-score，呼叫者必須指定 `model_type` 或 `lang`，可傳 `num_layers`、`rescale_with_baseline`、`device`；不把官方語言、模型、rescale 寫死。空白／空白=1、僅一邊空白=0 是此工具明定的選句約定，非官方評分；避免 BERT 對空參考產生未定義結果。

## augment.py

`copy_paste(source_images,target_images,source_mask,target_masks,position=(x,y),...)` 接任意數量對齊模態，可混 RGB uint8 與 IR float32，但每組 source/target 的 dtype/channel 必須一致。選取一個來源實例 tight crop，在目標指定左上位置共用 affine，支援 scale_range、angle_range、flip_probability 與 seed。影像 bilinear、遮罩 nearest；回傳的 transform 是來源 pixel-index 到目標 pixel-index 的 2×3 矩陣。負位置會自然裁切。

PasteResult 包含新 images、可見 masks、每個 mask 的 polygons、retained_indices（保留舊實例的原 index），新實例若非空則放最後；完全落在影像外則不新增。舊遮罩扣除新前景、全遮蔽者移除。feather 是向內的距離羽化，幾何仍採硬遮罩，遮罩外影像不變。呼叫端用 retained_indices 重排自己的任意 metadata；此工具不猜類別／根因資料欄位。

## ledger.py

紀錄工具是工單中必須寫檔的例外。`append_record(path,repo=...,config=b'...',local_score=...,notes=...,submission=b'...',public_score=...)` 以精確原始 bytes 算設定／提交 SHA256，UTC timestamp、HEAD commit、git porcelain（含未追蹤檔）dirty；submission 未傳則是 experiment，傳入則增加 file_sha256、public_score（可 null）。local_score 可是 JSON number 或分項 dict；非有限數拒絕寫入。不會提交比賽或改寫任何既有紀錄。

JSONL parent 須先存在；以 portalocker 對協作寫入者加鎖，append、flush、fsync。**不能保證其他不遵守 lock 的程式或斷電的最後一行完整性**。建議把 ledger 放 D 槽 runs，避免它本身令 repo dirty；紀錄發生前的 dirty 狀態是一次 snapshot，不是整段訓練期間的變更追蹤。

## 驗證

```powershell
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python -m pytest -q
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python -m pytest -q -m slow
```

預設排除 slow、完全不下載模型。slow 使用 CPU distilbert-base-uncased layer 5 的真 BERTScore 做 3 句完整矩陣，僅驗證接線，非官方評分配置。模型快取繼承環境的 D 槽 HF_HOME。

本次可持續沿用的座標／洞、文字空值與方向性、遮擋 metadata 對應及 ledger 範圍約定記於本文；沒有修改全域記憶。

實測：一般測試 38 passed、1 deselected（8.64 秒，新增 portalocker import 檢查前）；slow 1 passed（39.87 秒，首次含下載）。640×640 矩形帶洞遮罩：轉多邊形 0.0213 秒、rasterize 0.0235 秒，往返逐像素相同；這不是最壞情況 benchmark，高度碎裂遮罩的 union 成本會更高。portalocker 已由 SAM 間接依賴安裝為 4.4.2，本段直接使用並加入 check_env，無新增 wheel。

最後重跑（包含 portalocker）：39 passed、1 deselected in 8.57s；check_env.py FP32／autocast FP16 forward/backward PASS，exit 0。測試另驗證 90° 旋轉與翻轉的預期像素、保留洞的負位置裁切，以及 8 筆並行 ledger append 不丟失／不破壞 JSONL。
