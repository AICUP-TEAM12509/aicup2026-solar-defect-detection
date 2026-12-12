# WP9b Public 回饋調查

## 1：已提供套件的基準來源

2026-11-16，以隔離Python唯讀掃描解壓資料與四個正式資料ZIP的檔名，沒有執行資料包Python。未找到訓練／推論baseline或預設模型預測。隨訓練包附的工具及新版kit工具都只提供空範本與格式檢查，不會從影像推論異常。

| 已提供範例 | 影像key數 | solar_panel | crack | hotspot |
| --- | ---: | ---: | ---: | ---: |
| 訓練包 sample_submission | 6 | 6 | 1 | 2 |
| 新版kit sample_submission | 6 | 7 | 1 | 1 |
| 工具產生的空範本 | 1392 | 0 | 0 | 0 |

新版README明確說範例框刻意不對應真實模組，直接提交為0分。兩個範例不是可比較的異常演算法，也沒有證據能產生0.6348486。這個數字沒有出現在kit README／工具中。只能排除已提供包內的這些候選，無法由相同排行榜分數證明其他隊使用哪個公開基準；未搜尋／上傳私人資料到外部服務。

重現：`conda run -n aicup-solar python -I scripts/audit_lb_assets.py`。私人檔案清單報表在資料碟runs/wp9b/asset-audit.json，git不含套件原文或範例內容。

程序盤點：沒有WP9訓練或模型產物，沒有本專案訓練程序。GPU約14.5GB被其他應用佔用，沒有終止其他應用或啟動額外GPU工作。

## 2：既有機率的CPU複驗

使用sub03內部預測：異常confidence=p、正常confidence=1-p，恢復二元機率；沒有臆造未保存的完整成因向量。OOF用既有oof-best的相同恢復方式，幾何不變。灰階／假色用前景maxRGB>10、其中色差>10像素比例>.1自動分組；模組數分箱是每圖預測數，不是真實測試GT數。

| 門檻 | test全部 | test灰階 | test假色 | OOF全部 | OOF hotspot TIoU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| .5 | 117 | 73 | 44 | 153 | .479182 |
| .3 | 130 | 77 | 53 | 166 | .505000 |
| .2 | 143 | 83 | 60 | 171 | .516038 |
| .1 | 169 | 88 | 81 | 182 | .536479 |
| .05 | 196 | 98 | 98 | 184 | .540676 |
| .02 | 251 | 117 | 134 | 190 | .550336 |

test共696圖、28044模組：灰階496圖11688模組、假色200圖16356模組；OOF1046圖26379模組，全灰階。test灰階／假色機率中位數3.45e-5／6.41e-5，P99=.01994／.01018。假色不是整體機率都更低，中位數反而較高，但高機率尾部及異常比例不同；未知GT與場景構成混雜，不能因此證明或排除palette的因果domain shift。

| 每圖模組數 | test模組 | test .5/.3/.2/.1/.05/.02 | OOF模組 | OOF同門檻 |
| --- | ---: | --- | ---: | --- |
| <10 | 1214 | 13/13/15/17/20/25 | 4132 | 10/11/11/11/11/11 |
| 10–49 | 5110 | 43/43/45/47/50/55 | 3433 | 7/7/7/7/7/8 |
| ≥50 | 21720 | 61/74/83/105/126/171 | 18814 | 136/148/153/164/166/171 |

完整交叉分組、分位數與OOF precision/recall見evidence/wp9b-probabilities.json。OOF降低至.02仍只有190預測，相對444 GT，recall .39071、precision .93049；單純降門檻只能補部分漏檢。

**無法從Public F1=.072唯一反推GT數**：Public影像清單、其中的預測數及真實precision／幾何品質都未知。僅以理想二元框近似F=2*q*P/(G+P)，假設全部117框皆屬Public，q=.25/.5/.9/1對應G約696/1508/2808/3133。這些是條件情境，不是GT估計值；對真正Public應改用未知的P_public。TIoU軟面積與去重又使二元近似不精確。不能把3133當成推測的真實標註數。

重現：`python -I scripts/analyze_lb_probabilities.py`。未變更代表句、設定、權重或原始資料。3／4段及WP9驗證／訓練尚未完成。

## 3：原始機率與CPU重組

test現在另寫raw-probabilities.json：每圖每個多邊形依固定順序保存二元異常機率、完整成因機率向量與名稱，連同凍結代表句、設定及來源雜湊。`reassemble`只讀快取並套全域門檻，驗證模型來源未變、寫ledger／往返檢查、呼叫官方checker，不載入模型或影像。test／reassemble只接受每模態一個[0,1]門檻；oof仍可用網格。

既有sub03沒有完整向量，因此另寫cache_saved_modules.py：沿用既有全部幾何，用相同權重、256 batch上限、四視角與CUDA autocast重算兩個分類頭，不是臆造正常模組成因；原有異常代表句全部相容才繼續。最終精確快取在資料碟runs/wp9b/sub03-raw-probabilities-exact.json，241.82秒。早期CPU局部補算停止後留作局部產物，沒有混入最終CUDA快取；另有先以confidence恢復p的中間快取，最終probe不使用它。

控制：`pipeline.py reassemble --cache <精確快取> --name wp9b-control-exact05 --thr-eo .5 --thr-ir .5`，全部1392 key、65064物件、hotspot117、crack24，官方checker exit0。與sub03逐位元相同，SHA256均為52418094a8b7659a393b9b952f82b052f34d27e195159037ba03ecb06cfab388。

快取／重組測試3項通過，含門檻邊界、凍結文字、形狀／有限性檢查、來源變更拒絕、mock模型載入必失敗但重組成功。連同既有稽核19項通過；真實test路徑以-I慢測1passed／12.44秒。沒有改代表句演算法、configs/pipeline.yaml或權重。

## 4：探測檔（未上傳）

三檔均從精確快取CPU重組，1392張、65064物件、官方checker exit0、ledger uploaded=False。輸出位於D:/aicup-solar/runs/wp7/submissions/下各自同名目錄與同名JSON，不覆寫sub03。

| 名稱 | EO/IR門檻 | hotspot | crack | SHA256 |
| --- | --- | ---: | ---: | --- |
| probe-ir02 | .5/.2 | 143 | 24 | a67ee66f0d2e5f60a43b9c2136450bed9775d231acce9dd7ee6df57bba0bd0e9 |
| probe-eo02 | .2/.5 | 117 | 47 | 4ecec61afe27d5abd15063d134c98eb2d93df88416f22844df28d2c439bfbfb3 |
| probe-both01 | .1/.1 | 169 | 72 | 2ccd91e44b6d1f42a584034ddd307be2a90fea7bb0d5594bc9f0e0241b305154 |

重現範例：`python -I scripts/pipeline.py reassemble --cache D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json --name <全新名稱> --thr-eo .5 --thr-ir .2`。cache凍結代表句，不重新選句。完整summary（含checker輸出）只留資料碟；公開數字與hash見evidence/wp9b-probes.json。
