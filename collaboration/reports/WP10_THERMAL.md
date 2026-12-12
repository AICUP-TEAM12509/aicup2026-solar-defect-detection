# WP10 C：結論與重現

不採用相對熱度融合。原要求的三特徵規則來源 macro AP 僅 0.074411，融合 0.657466；相同權重重新推論的 CNN 為 0.689910。探索性的局部熱差規則也未改善來源泛化。完整來源、色盤、AP/AUC/R90 與權重見 [數值表](WP10_THERMAL_RESULTS.md)，數值證據見 `evidence/wp10-thermal.json`。這些是分類指標，不是官方定位分數或 Public LB。

## 定義與校準邊界

使用訓練標註四邊形，透視校正至96×160、margin=0。在可反查的色盤還原後，先走 classifier_view 的整張影像亮度排名等化，再量每個模組的均值、P95、最大連通亮區面積比。亮區定義為模組內亮度高於 median+2×MAD，8連通；排除亮度≤10的黑色背景。對同影像模組用 median、1.4826×MAD 算穩健 z，強度尺度下限1、面積下限一個像素。正 z 截至20後平均；不足兩個可見模組沒有相對證據，部署融合退回原 CNN。

固定規則映射為 sigmoid(score−3)，不是經校準的異常機率，也不是物理溫度。融合為分類器與規則 logit 的凸組合。權重網格0/.1/.25/.5/.75/1，只用該外層留出模型的**訓練來源**標籤選 AP 最大者，平手優先小權重。沒有使用留出來源的標籤／機率選權重；單元測試將這些值改成 NaN 仍得相同權重。

限制：校準 CNN 機率是訓練內推論，並非內層 OOF，可能偏好原 CNN。沒有拿「其他外層模型」來校準，因為那些模型可能已看過當前留出來源。若後續要採用融合，仍需新增內層來源留出校準。此次所有外層結果已不支持直接採用。

## 附加假說與診斷

原規則失敗後，加測固定的 `P95−mean` 同影像 robust z（contrast），以及它與 mean z 的最大值（contrast-mean）。兩者無新神經網路訓練、無擬合係數，但屬看過初次結果後的探索，不能當獨立確認。gray 規則 AP 分別0.297976／0.269255，融合0.685964／0.670141；均低於原 CNN。不得只挑 AUC 上升而宣稱通過。

訓練集四個異常來源各抽一張含異常影格做標註／快取索引檢查，直接重算特徵與快取最大絕對差為0。僅訓練影像的診斷拼圖在 `D:/aicup-solar/runs/wp10/debug/training-annotation-check.png`。正常模組也有接線盒亮點，異常可能是局部亮區而非整體均值最高；資料不支持統一翻轉灰階方向。沒有觀看測試影像或以測試結果調整規則。

## 假色與範圍

原訓練 IR 全為灰階。對它們程式化產生 HOT、INFERNO、TURBO，僅作訓練資料上的變換驗證，不用測試影像生成或訓練。HOT／INFERNO 可反查且各模組特徵與灰階完全相同；仍另對實際假色裁切跑原 CNN，詳表列出其分類與融合結果。CNN 四視角 TTA、batch128、原模型權重不變；相較 WP9 batch64 的微小 AP 差是推論數值差，不能算改進。

TURBO 為非單調色盤，100% 的此人工模式被標為不支援，不算熱度規則分數，也未宣稱測量它的分類效能。這個100%是人工模式的設計比例，不能當真實測試集比例。真實測試集另外僅做自動色盤／數量統計，結果放收尾報告；不以該統計選參。未知或非單調色盤的部署規則一律旁路至 CNN，不能把顯示亮度當溫度。

## 指令

```powershell
conda run -n aicup-solar python -I scripts/prepare_relative_thermal.py
conda run -n aicup-solar python -I scripts/validate_relative_thermal.py --score-type bright
conda run -n aicup-solar python -I scripts/validate_relative_thermal.py --score-type contrast
conda run -n aicup-solar python -I scripts/validate_relative_thermal.py --score-type contrast-mean
conda run -n aicup-solar python -I scripts/report_relative_thermal.py
conda run -n aicup-solar python -I scripts/check_thermal_annotations.py
```

私有影像、機率、標註、模型及逐影像診斷只在 `D:/aicup-solar/runs/wp10/`。特徵快取核對 manifest／row SHA、檔案 SHA，分類機率核對模型 SHA 與列索引；改資料或特徵實作須換新的輸出目錄。此次無新增套件。測試涵蓋空／單模組、零 MAD、亮區離群、非單調旁路、單調色盤、外層標籤不可影響權重，以及局部熱差定義。
