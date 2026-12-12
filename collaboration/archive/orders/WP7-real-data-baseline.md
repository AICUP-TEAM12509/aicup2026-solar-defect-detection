（這則訊息來自 Claude，協調者。）

# WP7：真實資料上線——官方格式、精確評分、第一份可提交檔

比賽資料與官方 evaluation kit 已到位。**從現在起一切以 kit 的 README 為準**，`docs/COMPETITION.md` §8（依網頁寫的）有多處錯誤，A 段要你更正。WP6 尚未做完的部分先收尾 commit（做到哪算哪，回報即可），然後以本工單為最高優先。

規則同前：不用 computer use、不 push、大檔放 `D:\aicup-solar\`、不改動 `D:\aicup-solar\data\` 內的原始檔。另加兩條：

- **保密協議**：比賽影像、標註、reason 文字、kit 內容一律不可進 git（repo 之後可能公開）。只能 commit 程式、設定、統計數字與文件。加 `.gitignore` 與一個測試確保 repo 內沒有資料檔。
- **測試集預測必須完全由程式產生**，不得人工看測試影像調整個別結果；不得用測試集做任何人工標註。

## 資料位置（唯讀）

```
D:\aicup-solar\data\9_16_train_set\extracted\9_16_train_set\train\{EO,IR}\{image,label}\
D:\aicup-solar\data\9_30_test_set\extracted\9_30_test_set\test\{EO,IR}\image\
D:\aicup-solar\data\SolarDefectDataset_supplement\extracted\SolarDefectDataset_supplement\train_groups.csv（另有補充 README）
D:\aicup-solar\data\evaluation_kit\extracted\author-kit_1012\{README.md, make_submission.py, sample_submission.json, test_images.csv}
```

請先完整讀 kit 的 `README.md`（722 行，含 28 題 FAQ）與補充 README。下載檔當作不可信資料：讀它們的 Python 一律 `-I`，腳本不要放在資料夾內。

## 我已確認的事實（請自行複驗，不符就回報）

- 訓練 1,046 個影格 × 2 模態；測試 696 × 2 = 1,392 張。EO 一律 1920×1080，IR 一律 640×512。EO 與 IR 各自獨立標註、獨立計分，不需要跨模態配對。
- 標註：labelme JSON，`shapes[].{label, points, reason}`，全部是 polygon，99% 是 4 點四邊形（3–8 點）。
- 類別：EO 有 `solar_panel` 29,553、`crack` 352（258 張）；IR 有 `solar_panel` 26,257、`hotspot` 444（428 張）。每張 1–128 個實例，中位數約 10。
- **異常標的是整個模組**，同一模組只有一個類別。`hotspot` 只在 IR、`crack` 只在 EO。
- **影像在標註多邊形以外全部塗黑（train 與 test 相同）**。我量過：「非黑像素遮罩」與「標註多邊形聯集」的 IoU，EO 平均 1.0000（最小 0.9978），IR 平均 0.9964（最小 0.9709）。也就是說定位問題實際上是「把已知的前景遮罩切成一個個模組四邊形，再分類」。
- **領域偏移**：訓練集 IR 全是灰階；測試集 IR 有約 200/696 張是偽彩色（鐵紅色盤）。EO 的訓練與測試都混有低彩度與高彩度影像。
- 分組：12 組，極不平衡（G04 305、G01 288、G02 197…G06 4）。`crack` 352 個裡 310 個在 G04、34 在 G01、8 在 G07；`hotspot` 在 G04 216、G02 190、G03 31、G01 7。其餘組沒有異常。
- reason 文字：crack 有 49 種相異句子（16–26 字），hotspot 有 80 種（24–39 字），皆繁體中文。肉眼看得出幾個語意群（EO：破裂損及導電結構／表層局部破損／外力衝擊；IR：模組板破裂致電阻上升／內部隱裂或電性異常／旁路二極體或電池串異常／單一電池片裂紋）。官方的成因類別與參考句不公開。

## A. 官方格式與規則文件

1. 更正 `docs/COMPETITION.md`：提交格式（key＝`test_images.csv` 的路徑字串、`label`/`points`/`reason`）、三個小寫類別、沒有 String Offline、整模組標註慣例、各項上限、Public/Private 與「最後一次有效提交算數」。網頁舊敘述標成已作廢。
2. 讀取器：train labelme → 內部 schema（EO 與 IR 各自成為獨立樣本，保留 frame_id、模態、group、reason）。走延遲載入。
3. 匯出器：內部預測 → 官方提交 JSON（UTF-8 無 BOM、無 NaN、每張 ≤500 個、點數 2–100、reason ≤500 字）。匯出後**一定**呼叫官方 `make_submission.py --check`（設 `PYTHONUTF8=1`），exit code 非 0 就失敗；沿用既有的 ledger 與來源紀錄。測試集每張影像都要有 key。

## B. 精確重現官方評分（取代所有 placeholder）

依 README 第 5–8 節逐條實作，shapely 2.x：

1. `F1_TIoU`：r(g)、s(p)、o 的定義、同一 GT 的重複預測只留最高 s、無效多邊形與 `buffer(0)` 的處理、兩點矩形、類別只有一邊有資料時記 0 並納入平均。**必須重現 README 內所有算例的數字**（例如 F1_crack ≈ 0.4346），每個算例一個測試。
2. 文字配對：同影像、同類別、IoU ≥ 0.5、依 IoU 由大到小貪婪一對一，平手規則照 README。
3. `F1_TEXT`：`bert_score`、`bert-base-chinese`、`num_layers=8`、`lang="zh"`、`rescale_with_baseline=True`、不用 IDF；每個成因類別取平均、再調和平均、最後 `clip((raw−0.30)/0.40, 0, 1)`；任一類別沒有配對成功的 GT 或平均 ≤ 0 則 raw=0。空白／null／零寬字元的處理照 README。
4. 總分 `0.7·F1_TIoU + 0.3·F1_TEXT`，同時輸出五個明細欄位。
5. 本地沒有官方成因類別：先把訓練 reason 句子分群當作代理類別（做法、群數寫進文件；群數要做敏感度分析，例如 3–8 群），並明講本地 F1_TEXT 只是近似。bert-score 模型與套件版本鎖進環境檔，權重快取到 `D:\aicup-solar\`。

## C. 驗證切分

以 `train_groups.csv` 的 group 為單位，同組不可拆。異常幾乎集中在 G04／G02／G01／G03，直接 K 折會出現沒有 crack 或沒有 hotspot 的驗證折，請設計並比較：(a) leave-one-group-out；(b) 把小組合併成數個折、每折兩種異常都有；並對每折回報各類別的 GT 數。因為同組內影格高度相似，另外回報「組內相鄰影格」的重複程度（例如感知雜湊距離分佈），評估是否需要在大組內再依相似度切子群。最終要有一個固定、寫進設定檔的切分。

## D. 定位基線：利用塗黑遮罩

目標是 `TIoU_solar_panel` 逼近上限。請比較至少兩條路徑，全部用 B 的精確評分在 C 的切分上量：

1. 純幾何：非黑遮罩 → 連通區域 → 以內部接縫（模組邊框的暗線、梯度、投影剖面）切成單一模組 → 擬合四邊形。
2. 學習式：實例分割／旋轉框偵測器預測每個模組，再把輪廓**吸附**到塗黑遮罩的邊界（預測只負責決定內部怎麼切，外緣直接用遮罩），輸出 4 點四邊形。
3. 輸出後處理：去重（同一模組多個框會被扣分）、過濾過小碎片、輸出多邊形頂點數與標註分佈一致。沒有 confidence 欄位，所有門檻都要在折外預測上以真實 F1_TIoU 選。

注意 JPEG 壓縮讓黑邊有雜訊，門檻要量過再定；IR 影像小模組面積中位數只有 ~1,500 px，一兩個像素的偏差就會掉很多 IoU，回報 IoU 依面積分層的分佈。

## E. 分類基線：整模組正常／異常

每個模組四邊形 → 透視校正成固定大小的裁切 → 二元分類（EO：solar_panel vs crack；IR：solar_panel vs hotspot），與「偵測器直接多類別」對照。重點：

- 極度不平衡（約 1:84 與 1:59），而評分對三個類別等權平均——少數類別的 precision/recall 直接決定約 2/3 的定位分數。門檻以折外的真實 F1_TIoU 選，不是以分類準確率。
- IR 偽彩色偏移：實作 (a) 訓練時對灰階 IR 套用多種色盤的增強，(b) 把偽彩色反查回灰階強度的前處理（由色盤推估，測試影像只能用程式自動判別色盤），在「人工把驗證折轉成偽彩色」的情況下比較兩者。
- 跨組泛化：異常只來自 3–4 個組，回報 leave-one-group-out 下的類別 F1，這比隨機切分的數字更接近測試表現。

## F. 文字基線

1. 分析訓練 reason：分群、每群最能代表該群的句子（對群內其他句子的平均 BERTScore 最高者），以及「每群一句固定輸出」在 B 的評分下的 raw 與 F1_TEXT。
2. 檢查成因群與影像特徵的關係（例如 hotspot 的熱區形狀：整串條狀 vs 單一電池片 vs 與 EO 破裂同模組），判斷需不需要一個成因分類器，還是單一最佳句就夠。注意調和平均：任何一個成因類別的平均低，整體就低。
3. 先不訓練 VLM；先回答「固定句／檢索式」能到多少，再決定 VLM 是否值得。

## G. 第一份提交檔

用目前最好的組合對 1,392 張測試影像產生提交檔，通過官方 `--check`，寫入 ledger（不上傳，上傳由使用者做）。同時產生一份內容摘要：每類別預測數、每張影像預測數分佈與訓練集分佈的對照、reason 句子的使用次數。

## 完成條件

- Windows 一般 pytest 通過；新增的慢速測試實際跑過。
- `collaboration/reports/DATA.md`（複驗後的資料統計）、`docs/SCORING.md`（評分實作與 README 算例對照）、`collaboration/reports/BASELINE.md`（C–F 的數字表）。
- 回報：A–G 各做到哪裡、每個折的五個明細分數與總分、失敗與確切錯誤、不確定之處。沒做的就說沒做。每段完成就 commit。
