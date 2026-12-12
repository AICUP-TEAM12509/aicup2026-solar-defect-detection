# WP9：異常來源泛化驗證

## 驗證定義與邊界

原始資料與測試影像沒有寫入git，所有私人裁切／模型／逐模組預測留在D:/aicup-solar/runs/wp9。未人工看測試影像判斷個別結果；未push、未上傳、未改主線pipeline.yaml或代表句。

來源留出：依訓練標註找出有異常的group，EO為G01/G04/G07、IR為G01/G02/G03/G04。每次排除整個group的所有影格與正常模組，其餘group全部訓練。在被排除group的GT模組裁切上量AP、AUC、precision≥.9的最佳可達recall。這是分類器隔離評估，不包含切分器漏檢／輪廓誤差，不能視為官方TIoU。

補充README明載匿名檔名不含時間資訊，CSV也只有frame_id/group。協調者已接受替代方案：每group按匿名frame_id排序，前70%訓練、後30%驗證，稱**匿名排序70/30代理**，不是時間切分。近重複會使它偏樂觀，不能把它當真正未來影格的估計。若日後取得順序，可用--validation ordered --order-csv（frame_id,ordinal）重跑；沒有順序時程式不允許冒稱ordered。

precision90數字是在驗證PR曲線上找出的描述性上限，分數平手整批處理，不拆開同分樣本；無符合條件的非空預測則recall=0、threshold=null。這不是部署時能保證的precision，C段另評估跨來源門檻。單類驗證的AP/AUC記null，不捏造為滿分。

## A基準設定與來源

ResNet34、torchvision ImageNet1K_V1，EO192×320（既有-hr裁切）、IR96×160（classifier_view排名），margin=.25。保留既有弱增強、30%正例抽樣、AdamW lr5e-4/weight_decay.01、OneCycle、AMP，12epochs×300iter、batch64、seed42+case序號。workers改4以控制Windows資源，不聲稱與先前3折逐參數相同。

舊NPZ裁切分成mmap的x.npy與小型索引，worker只pickle路徑與索引，避免每worker複製EO約5.5GB。EO29905、IR26701裁切；每次run核對全部row的模態／標籤與manifest，另20個裁切以現行warp/classifier_view重新生成，逐位元一致才訓練。所有權重用新tag，完成的相同身份checkpoint只讀復用；身份不同直接拒絕，不覆蓋。存下來源manifest／cropbank hash、訓練群組、設定與預測；新訓練入口使用gpu.lock避免自身多工。

| 模態／留出來源 | 正例 | AP | AUC | Recall@P≥.9 | 門檻 |
| --- | ---: | ---: | ---: | ---: | ---: |
| EO G01 | 34 | .069567 | .902540 | 0 | 無 |
| EO G04 | 310 | .435190 | .715943 | .132258 | .0000699011 |
| EO G07 | 8 | 1 | 1 | 1 | .993716 |
| IR G01 | 7 | 1 | 1 | 1 | .999295 |
| IR G02 | 190 | .986147 | .999629 | .963158 | .000141332 |
| IR G03 | 31 | .305938 | .860180 | 0 | 無 |
| IR G04 | 216 | .467420 | .955152 | .004630 | .978824 |

IR G02排序很好卻需要極低門檻，顯示場景間絕對信心偏移；G03／G04還有排序與高precision召回不足。不能只用一個平均分數解讀。G01/G07的小驗證數滿分不代表普遍能力。

| 模態 | 來源macro AP | 來源macro AUC | 來源macro Recall90 | 匿名代理 AP | 匿名代理 AUC | 匿名代理 Recall90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EO | .501586 | .872828 | .377419 | .995117 | .999957 | 1 |
| IR | .689876 | .953740 | .491947 | .996017 | .999946 | 1 |

匿名代理EO有102正例／9135負例、IR137正例／8102負例；其Recall90描述性門檻分別.00622311/.00112038。全部9個完整預算模型已完成，正常exit0。權重與逐模組預測留資料碟，公開彙總evidence/wp9-validation-base.json包含每來源模型SHA與耗時。EO來源3模型各約280–305秒，IR來源4模型各約115–119秒；代理EO290.79秒、IR117.14秒。這些耗時受同機CPU準備工作影響，不當硬體公平benchmark。

## 重現入口

```powershell
conda run -n aicup-solar python -I scripts/anomaly_validate.py prepare --modality IR
conda run -n aicup-solar python -I scripts/anomaly_validate.py run --modality IR --validation source --tag wp9-base-v1
conda run -n aicup-solar python -I scripts/anomaly_validate.py run --modality IR --validation anonymous70 --tag wp9-base-v1
```

EO同指令換modality。切分、指標與mmap測試4項通過；置換、相對中位數、強增強、供體不跨訓練邊界、EfficientNet接口9項合成測試通過。實際變體比較尚未宣稱完成。

更新後test／原始機率快取以-I慢測重驗：1passed／11.22秒。`--config`、獨立異常／成因裁切設定及防止final權重誤用OOF的接口另有2項合成測試，尚未把任何新模型設定改進主線。所有未來候選仍需真實變體結果；本段僅驗證基準與實驗基礎。

## B比較預先設定

每個變體單獨跑，不先組合：swap、margin005、margin0、relative、strong、efficientnet_b0。paired screening使用相同取樣與初始化策略，3epochs×100iter、batch64；另跑相同小預算baseline，不拿小預算變體直接與3600步基準比較。先比較來源macro AP/AUC/Recall90與匿名代理的pooled指標；候選需來源macro AP、Recall90及代理AP不退步，且至少一項來源指標改善≥.01，才進完整預算確認。只有確認後才建議寫入候選設定，主線不自動修改。小預算落後不等於證明該方法在所有訓練預算都無效。
