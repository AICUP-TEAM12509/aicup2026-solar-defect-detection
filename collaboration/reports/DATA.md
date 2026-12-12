# WP7 資料複驗

2026-11-16，所有原始資料唯讀。原始影像、labelme、reason原句、kit與完整manifest只放資料碟，本文及evidence/wp7-data.json只含統計。資料讀取程式以python -I執行；沒有人工檢視測試影像或逐筆調整預測。

| 項目 | EO | IR |
| --- | ---: | ---: |
| 訓練影像 | 1046 | 1046 |
| 測試影像 | 696 | 696 |
| 尺寸H×W（全部核對） | 1080×1920 | 512×640 |
| solar_panel實例 | 29553 | 26257 |
| 異常實例 | crack 352 | hotspot 444 |
| 有異常影像 | 258 | 428 |
| 每圖實例min/median/max | 2/10/128 | 2/9/98 |
| reason相異數／字數範圍 | 49／16–26 | 80／24–39 |
| 原始4點實例數 | 29647 | 26492 |
| buffer(0)後多部件實例數 | 0 | 1 |

類別／reason統計吻合交接；**本次訓練實例最小數為2而非1**。原始點數EO3–7、IR3–8；判定與修復採官方buffer(0)，不是make_valid。修復後的MultiPolygon在內部完整保留，不能假設每個GT都能只讀exterior。

每筆獨立Sample有frame_id、modality及group；EO/IR同frame共用group，但影像／實例獨立。影像用rgbfile:延遲來源，讀取時核對shape/dtype。群組CSV無重複／缺漏，12組；逐群各類別數見evidence/wp7-data.json，不把原frame清單進git。

## 塗黑遮罩與JPEG門檻

定義：GT頂點轉int32後OpenCV fillPoly取聯集，前景為每像素RGB最大值>threshold，算binary IoU。這是明示的像素化稽核，不是官方連續面積TIoU。

| 門檻 | EO均值／最小 | IR均值／最小 |
| --- | --- | --- |
| 0 | 0.970421／0.845924 | 0.967472／0.834931 |
| 2 | 0.989913／0.941530 | 0.989781／0.956568 |
| 5 | 0.995183／0.974051 | 0.993718／0.971628 |
| 10 | 0.995531／0.975282 | 0.993332／0.958912 |
| 20 | 0.995529／0.975282 | 0.991924／0.926644 |

與交接的非黑IoU數字不一致，可能涉及非黑門檻／GT像素化定義；未假定交接數字等價。JPEG邊緣雜訊確實有影響，D需用TIoU在訓練折選門檻，不能直接把threshold0當已知完美外緣。

## 模態偏移

自動判別規則：前景maxRGB>10，其上有超過10%像素的maxRGB−minRGB>10視為彩色。IR train0/1046、test200/696，吻合偽彩色偏移；EO train1046/1046、test686/696。這個離散判定不是完整低／高彩度分佈，也不是用測試答案調參，沒有人工逐圖判讀。

## 執行及保密檢查

`conda run --no-capture-output -n aicup-solar python -I scripts/prepare_official.py`。輸出D:/aicup-solar/runs/wp7/prepared，首次完整統計56.77秒。首次稽核把修復後GT當全為Polygon，遇MultiPolygon報AttributeError；已改用原始點數及原始輪廓做像素統計，內部幾何保持官方修復。一次多行conda -c命令被conda拒絕，之後改用腳本／單行，未送出錯誤報告。

`scripts/check_private_assets.py`在-I下檢查git可見檔案、副檔名、labelme特徵、非合成內嵌Sample、所有129種訓練reason原句與kit整檔複本；一般pytest自動呼叫。gitignore另擋影像、陣列、清單、kit工具及提交。這不能取代審查者對新文件／新格式洩漏的檢視。

A測試：20項一般adapter/submission測試通過；一項慢測用1392個空key驗官方checker、roundtrip與ledger，exit0。該檔明示空接線測試，**不是G的模型提交**。官方檢查器在隔離模式、明確UTF8選項下執行，檔案原地唯讀；任何非0結束碼都使匯出失敗。官方輸出不含confidence，roundtrip只比對明確的公開投影；一般內部JSON匯出仍比較完整資料。
