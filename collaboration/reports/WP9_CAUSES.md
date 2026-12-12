# WP9 E：修正標籤後的IR成因模型

新tag為wp9-cause-corrected-relative-v1。修正後四類完整數量為199/197/31/17；順序固定panel_break、internal、diode、cell_crack。使用C中偏重新場景的IR相對差分輸入，96×160、margin.25、四翻轉推論；12epochs×300iterations、batch64，成因採存在類別均衡抽樣、CE label smoothing .05。沒有改代表句，也沒有聲稱相對輸入對成因本身優於同預算baseline：這項獨立成因消融未做。

下列矩陣列是真實類別、欄是預測，皆依上述順序。所有驗證僅用訓練資料GT裁切／同影像無標籤同伴參照，不含定位錯誤。

| 留出來源 | 驗證數 | 正確率 | 非零混淆列 |
| --- | ---: | ---: | --- |
| G01 | 7 | .571429 | internal→[3,4,0,0] |
| G02 | 190 | .921053 | internal→[0,175,15,0] |
| G03 | 31 | 0 | diode→[0,31,0,0] |
| G04 | 216 | 0 | panel_break→[0,199,0,0]；cell_crack→[0,17,0,0] |

來源合併179/444=.403153；四來源正確率macro .373120。G03訓練沒有diode；G04訓練沒有panel_break/cell_crack，這是整個成因來源被留出的限制，不能以代理高分掩蓋。

匿名排序70/30代理為134/137=.978102，矩陣為[[61,1,0,1],[0,57,0,0],[0,0,14,0],[1,0,0,2]]。它不是時間切分，且高度相似影格可能樂觀。全資料模型用444筆重訓，沒有另外留驗證集，因此final的accuracy為null，不能寫成100%。每個模型／時間／SHA與完整零列見evidence/wp9-causes.json。六個訓練與驗證命令正常exit0，每個約129–135秒。

候選設定configs/pipeline.wp9.yaml的IR成因checkpoint指向此新final，cause_relative=true；EO成因保留原模型。句子池、代表句選擇與reason_selection保持原設定，沒有新文字LB評分，不能保證沿用Public的F1_TEXT=1。跨模態先驗關閉。

```powershell
conda run -n aicup-solar python -I scripts/run_cause_validation.py --recipe relative --tag wp9-cause-corrected-relative-v1
conda run -n aicup-solar python -I scripts/refit_wp9_binary.py
conda run -n aicup-solar python -I scripts/pipeline.py test --config configs/pipeline.wp9.yaml --name unique-wp9-candidate
```

第三步完整測試推論應由程式自動執行，不得逐圖修改；不上傳。候選是C的maximin偏好，來源與代理有取捨，不是B的AP gate全面過關；主線configs/pipeline.yaml未改。取得真正順序或新異常來源後仍須重驗。最終驗證紀錄另見WP9_CLOSEOUT.md。
