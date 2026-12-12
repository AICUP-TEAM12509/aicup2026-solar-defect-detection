# WP6 合成規模演練

本文件全部數字來自程式合成資料，僅量接線、資源及工時，不表示模型品質。查核2026-11-16，RTX5070Ti 16GB，Windows既有aicup-solar環境。協調者已確認官方RGB/IR不保證對齊且分開標註；本次已知resize僅為合成案例，4ch及成對裁切不是正式主線，沒有實作官方格式。

## 一個指令

```powershell
conda run --no-capture-output -n aicup-solar python scripts/rehearse.py --root D:/aicup-solar/runs/<new-directory>
```

預設count=300，size=768 1024，ir-size=384 512，instances=10。可用同名CLI旗標覆寫。資料逐樣本生成存RGB NPY、原始低解析度uint16 IR NPY、nearest示範對齊後IR NPY；內部JSON只帶`npy:`來源描述。seed42，各圖seed+index；三假類別機率0.8/0.15/0.05。alignment.json明示此為已知合成resize，不能拿來處理真實相機配準。

三等份group split先保留約100張outer holdout；約200張tuning做2-fold OOF，另以全部tuning訓練outer模型。三模型各1epoch、imgsz320、batch4、workers2、AMP、mosaic0.5，TTA identity+h，max_det12。只在tuning OOF選conf/mask_threshold/min_area/simplify共16組，heldout只在選定參數後報一次分。選定參數重新實例化heldout再交文字基線與匯出，另附search.json的來源SHA。評分全部明示placeholder。

文字代表句只取tuning；VLM用官方2B載入NF4、side64、4張×1實例短訓練2step、holdout2張×1實例驗證與推論。這個VLM子實驗刻意用GT裁切做接線，**不把GT裁切輸出當完整流程成績**。正式demo匯出使用分割預測加文字基線；另實跑standalone predict_seg及ensemble_seg CLI，確認npy:來源都可讀。

## 延遲載入與修正

schema預設resolver只接受本專案明示的`npy:`，np.load(mmap_mode='r',allow_pickle=False)，核對shape/dtype；其他opaque來源仍需adapter/resolver，不猜副檔名或官方格式。全部主要入口透過resolve_image共用，CLI不需要把陣列嵌入JSON。路徑目前是本機絕對路徑；跨機/Windows→WSL搬移須改寫我們的描述URI或提供resolver，不能宣稱同一份Windows路徑JSON直接可攜。

發現並修正：OOF只hash descriptor JSON會漏掉「同路徑影像被覆寫」，新增dataset_digest對每個唯一來源檔內容SHA取指紋，nested outer狀態亦一致；新回歸改一像素即拒絕舊快取。VLM每個實例原先重讀兩次每個模態、縮放整張圖才切crop，現在每個模態讀一次、先裁切再套同一明訂scaling；lazy/eager與既有crop逐值相等。

## 測量方法

每階段獨立subprocess，parent約每0.5秒加上nvidia-smi查詢耗時取樣程序樹RSS及整張GPU memory.used。RSS把worker/CLI子程序加總，shared pages可能重複計入；GPU包含桌面/其他程序且可能漏短峰值，不冒稱模型獨占或精確allocator峰值。各stage另存*-allocator.json的Torch allocated/reserved；baseline/VLM透過CLI子程序時該檔只涵蓋stage parent，精確VLM allocator峰值另看vlm/training-report.json及推論ledger report。disk是每階段結束的累積實體檔案大小，非整個資料碟大小。並行一般pytest可能影響工時，非隔離硬體基準。

root內保留每階段log、resources.json、參數、split JSON、三模型、ROI快取、搜尋表、文字與匯出結果。大檔全部在資料碟；repo只保留小型測量摘要。

## 實跑：300張／3000個實例

`D:/aicup-solar/runs/wp6-rehearsal-300`，八階段全部exit0，原版總工時1087.16秒（18.12分）。假類別spot/ring/pair實際2399/443/158；tuning200張、heldout100張。最新一般pytest三環境均124 passed/13 deselected（Windows18.89秒、WSL3.11 134.88秒、WSL3.13 131.73秒）。

| 階段 | 秒 | 程序樹RSS峰值MiB | 抽樣整張GPU已用MiB | 階段結束累積GB |
| --- | ---: | ---: | ---: | ---: |
| 生成／示範對齊 | 78.36 | 584.10 | 1274 | 1.302 |
| 分組切分 | 3.02 | 564.53 | 1244 | 1.304 |
| 三模型訓練 | 324.36 | 7710.43 | 3860 | 2.731 |
| tuning OOF＋heldout TTA／快取 | 211.76 | 5160.98 | 2262 | 4.998 |
| 原版16組搜尋／選定後套用 | 415.19 | 3365.87 | 1673 | 4.998 |
| 文字基線訓練／推論 | 4.28 | 604.98 | 1665 | 5.000 |
| VLM子集訓練／驗證／推論／計分 | 33.61 | 3232.14 | 6277 | 5.088 |
| 完整性／往返匯出＋兩種CLI | 16.57 | 2310.68 | 2225 | 5.090 |

Torch精確allocator：分割訓練allocated/reserved 796.14/2068 MiB，機率推論252.78/284 MiB；VLM訓練3525.44/4164 MiB，2step實際train loop3.234秒，載入2.830秒。VLM推論精確allocated峰值3515.36 MiB，兩實例生成0.9020秒（0.4510秒／實例，不含模型載入；僅8-token短句、side64）。這些與整張GPU抽樣值定義不同，不能互相替代。

descriptor JSON只有2,254,054bytes；同300組RGB+aligned IR若內嵌base64，僅像素部分估計1,572,864,000bytes，約698倍，尚未計JSON結構及讀取時副本。三個壓縮機率cache合計2,259,350,852bytes；ROI在這組較大候選框上仍很貴，不採177倍示例假設。匯出涵蓋100個ID、1514個預測（TTA各視角max_det=12不代表融合後仍≤12）。placeholder保留集分數0.05973僅為接線，不能解讀為本比賽分數；所有預測文字由訓練pool的代表句自動提供。

搜尋瓶頸修正：相同(mask_threshold,simplify_tolerance)只建立一次幾何，conf/min_area改成對相同幾何作過濾；複製Instance避免可注入scorer改到快取。一般測試對16列brute-force分數與最佳參數逐列相等，幾何建立16次→4次，heldout仍僅評一次；正式300張另以不可變cache及原search.json做完整結果對照，bench不改原來源檔，數字見後續記錄。完整流水線的415.19秒是修正前基準，不冒稱已是加速版工時。OOF實作hash因搜尋程式變更而改變，舊run不會靜默當成最新程式續用。

`python scripts/benchmark_search.py --root D:/aicup-solar/runs/wp6-rehearsal-300`實跑：cache讀取11.14秒、加速版搜尋209.00秒，16列分數、最佳參數、heldout分數及ID列表與原結果**完全相等**，exit0；完整小型OOF/巢狀搜尋與VLM續訓慢測另2 passed/73.77秒（各33.57/38.47秒，包含測試初始化的總時間）。搜尋比較不是嚴格隔離benchmark：原階段415.19秒另含process啟動、讀cache及再次生成提交多邊形；新bench的220.14秒未包含後者。可確認主要瓶頸明顯降低，不把兩者宣稱完全同一計時邊界。數據保存在collaboration/evidence/wp6-search-optimized.json。

Windows check_env再次PASS，鎖檔重新匯出無內容差異。本輪失敗只包括A的oracle缺im_name／fake predictor缺stride與初輪存活mutants（已補測）；300張八階段、加速版相等性bench與受影響慢測沒有失敗。大型真實官方影像、正式評分、跨模態配準與大模型全量文字訓練尚未做。

## 工時估算與迭代策略

用N影像、P=H×W、I每圖實例數、K折、Eepoch、V個TTA視角、M模型、D平均偵測數、a平均ROI面積、S網路邊長、L生成token數表示：

- 資料原始儲存約N×(3P_rgb+2P_ir_raw+2P_aligned) bytes，本演練未壓縮NPY；內嵌JSON還會增加base64約4/3且在讀取時同時保有多份陣列，應用descriptor。
- 標準K折一次訓練掃描量約E×N×(K−1)張，另加每折val/final-eval、一次性轉換及模型載入；本次strict holdout+2 inner共有3模型，不能直接當任意K/E總工時。
- 推論近似N×M×V×[t_net(S)+D×t_native_mask(P)]+幾何/IO。320固定時提高原圖尺寸仍增加native upsample、ROI、geometry成本，不能只用GPU網路FPS估算。
- ROI快取raw約N×M×V×D×a×4 bytes，融合後ROI可能擴張；目前一次保留整個OOF集合，樣本數增加仍線性占RAM，必要時按圖/分片消費。NPZ壓縮比例由資料決定。
- 文字逐實例生成約N×I×t_crop/scaling + N×I×t_VLM(side,L,batch)；baseline不需VLM生成。全量validation文字選模每次也須加N_val×I_val次生成，不能只算train step。

粗估情境（同S320、相同候選分佈/增強/儲存/1epoch、同strict holdout結構，依修正前18.12分線性縮放，**不是保證**）：1000張同768×1024約60.4分，磁碟約17GB；3000張約181分、51GB。若1000張變1536×2048，像素成本部分可增4倍，整輪約60–242分的粗範圍；需先量native mask/IO，不把網路時間也機械乘4。若標準3-fold、50epoch、1000張，訓練暴露量約100,000張次，相對本次400張次約250倍，**僅訓練迴圈**按比例估，轉換/載入不應每epoch重加；完整300張短演練不能直接整體乘250。

先固定小規模group holdout與baseline，驗官方kit後再擴resolution/epoch；重用immutable原圖與轉換結果、先單模態/單折選設定，再做完整CV及少數候選整合。模型/設定每次只變一個主因，搜尋只用tuning，保留集最後報分。正式資料先量實際正常模組/異常實例數與長文成本，再決定是否全量VLM及共識，不能由此短合成題推算品質。
