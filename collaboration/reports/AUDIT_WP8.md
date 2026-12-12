# WP8 A：新主線正確性稽核

2026-11-16，基於 1432b52。只檢查程式與自動統計，沒有人工查看測試影像、調整測試個別結果或上傳。使用 project 工作流程；私人逐句結果留在 `D:/aicup-solar/runs/wp7/audit-wp8/`。

## 確定問題與修正

| 位置 | 重現與舊行為 | 修正／證據 |
| --- | --- | --- |
| causes.cause | hotspot 描述的「導電性」包含「電性」，明確板體破裂被歸 internal；129 種中 1 種、4 個實例 | 明確板體破裂優先於 internal 的子字串；合成非原句測試 |
| module_split.fold_indices | fold=-2 也進入全訓練集，無效值可能造成錯誤驗證 | 只允許 -1/0/1/2，3 個拒絕測試 |
| 兩個訓練 CLI | workers=0 仍傳 persistent_workers=True，DataLoader 拋錯 | 依 workers>0 啟用 |
| module_cls.Crops | 訓練折只有單一類別時，隨機抽空 pool 崩潰 | 退到有資料的 pool；兩類各測 20 次 |
| pipeline.assemble | zip 長度不一靜默漏實例；NaN 比較後可能當正常 | 長度／有限性先檢查；成因平手以名稱既有順序穩定排序 |
| pipeline.test | 直接呼叫 exporter，繞過既有來源驗證、往返測試與 ledger | 載入前雜湊三模型與文字矩陣，附加來源；走 export_submission，再由 OfficialExporter 呼叫官方檢查器 |
| pipeline.test | 同名重跑可能先覆寫 predictions.json，再因提交檔已存在才失敗 | 載入資料與模型前先拒絕覆寫，測試舊檔逐字保留 |

## 座標與縮放

kit 的 points 是左上原點的連續像素座標，Shapely 直接計面積；沒有強制的「一律平移半像素」規則。targets 使用 OpenCV rint/fillPoly，邊界像素包含端點，是**近似訓練柵格**，不是官方計分柵格。findContours 回傳整數索引輪廓；`+0.5` 是向外 buffer，不是平移。更正解讀，未擅自替換已校準的輪廓政策。

合成前景 x=12:42、y=10:30（右端不含），grow=0，輸出 bounds=(11.5,9.5,41.5,29.5)。這把整數像素視為中心，與 schema 的像素邊緣註解存在半像素解讀落差；**不能由 kit 判定哪個外擴對真實 GT 最佳**，列為需驗證的校準疑慮。未改座標公式。scale=1/2/3 均測試先於工作解析度處理再除 scale；grow=1 的原圖外擴分別是 1/0.5/0.3333 px，負數內縮。IR 預設 grow=-1.5 即原圖 -0.75 px。max_distance、min_seed、min_area 也都是工作解析度單位，不能把 2x 數值原封不動解讀為 3x 同物理尺度。

## OOF 資料路徑

splitter、二元分類器、cause classifier 三個訓練入口均用同一 fold_indices；val 群組完全排除。分類裁切預先對全訓練集產生，但 fit_model 之前以 rows 的樣本索引篩訓練折；沒有跨影像 normalization fit。代表句 pool 也只取 train_idx，三折可用訓練句種類為 66/111/88。ReasonMatrix 是固定 BERT 對句子的配對計算，不是用驗證圖學習的模型。

**限制**：舊分類 checkpoint 只有 state_dict，splitter 只有 args/images，沒有不可竄改的實際 train IDs/hash；能證明目前程式分組互斥，無法獨立證明磁碟舊模型當時確實依此訓練。OOF 以所有訓練句作評分 references，屬樂觀文字代理，不能當隱藏官方 reference；選參又在同一份 OOF 報最佳分也偏樂觀。

EO 三折 cause 訓練數 [conductive,surface,impact] 分別 [0,34,8]、[310,0,8]、[310,34,0]，驗證準確率全 0。原因是整個驗證成因在訓練折不存在，不能靠改 medoid 修好。規則修正後若繼續訓練 IR cause，應重新產生 labels 並使用新模型名稱；本段不悄悄重訓／覆蓋現有權重。

## 格式與異常輸入

assemble 不輸出空／無效／面積≤0多邊形；無預測是 []，不是漏 key。solar_panel 無 reason，異常 reason 可為 null（官方允許但文字不得分）；confidence 只留內部 schema，OfficialExporter 不輸出。輸出限定三個小寫 label、points、異常 reason；UTF-8 無 BOM、allow_nan=False、全部 1392 key，以及數量／字數／點數／檔案大小上限仍由 exporter 和官方 checker 雙重檢查。官方允許越界座標，不以一般提交框架的零容差額外裁切；本入口以官方座標絕對值上限檢查為準。

## 成因逐句檢查（不公開原句）

`python -I scripts/audit_wp8.py` 寫私人 129 列歸類結果與公開可用的摘要。逐句比對語意後確認上述 1 種誤判，其餘未發現確定錯誤；代理成因不是官方類別。

| 類型 | 成因 | 句子種類 | 實例數 |
| --- | --- | ---: | ---: |
| crack | conductive / surface / impact | 26 / 18 / 5 | 310 / 34 / 8 |
| hotspot | panel_break / internal / diode / cell_crack | 26 / 26 / 17 / 11 | 199 / 197 / 31 / 17 |

## classifier_view 與隨機性

全黑／強度≤10 全為0；單一前景／純色前景都映到136（mid-rank），有限、uint8、三通道。這會消除絕對亮度，屬模型設計而非程式 bug。

合成 ramp 20..255，七種 OpenCV palette 的排名等化 vs 灰階 MAE：INFERNO .161、HOT .178、PLASMA .275、MAGMA .182、JET 77.390、TURBO 91.572、CIVIDIS .263；JET/TURBO 亮度遞減步數96/101。原「與色盤無關」註解過強，已改成只對單調亮度近似成立；未知測試色盤不據此人工改個別影像。未替換前處理，需訓練折模擬偏移後決定。

訓練設 cudnn.benchmark=True，並非跨硬體 bitwise 可重現保證。推論沒有隨機增強（固定三視角分割、四視角分類），連通元件與最近種子在相同套件輸入下固定。

本輪連續執行 `python -I scripts/pipeline.py test --name wp8-repeat-a` 與 `--name wp8-repeat-b`（僅輸出名稱不同），每次完整1392張、65064物件、10039848 bytes、空影像0、官方checker exit0。兩份 SHA256 完全相同：`a82df8e40cf88d9ebc9d5230c1f11d34fceeaf652e6bc1812cc0a71100b151b9`，也等於協調者先前 sub02 的檔案。solar_panel=64923、hotspot=117、crack=24。來源檢查通過，ledger 每筆2組來源、共1392樣本，uploaded=False。此結果只證明固定硬體／版本下這兩次一致，不保證重新訓練或跨版本一致。

## 驗證狀態

新增真實模型慢測 `test_module_pipeline_official_export_and_lineage` 已實跑：1 passed，12.09秒；各模態一張實際推論、其餘key空輸出，官方checker通過且全1392樣本有來源。此smoke不代表全資料品質；上方兩次完整執行才是完整預測的重現性證據。

執行疏漏更正：A最初的pytest父程序沒有-I；推論子程序有-I，但父程序仍讀了私人輸出JSON，沒有完全遵守隔離要求。B已新增強制sys.flags.isolated檢查，之後用`python -I -m pytest`重跑通過（B17.24秒、C12.31秒）。保留原紀錄，不將最初執行描述為全程隔離。

合成針對測試最初22 passed；含既有提交／adapter測試42 passed、1 deselected。新增覆寫保護後本檔17 passed。一般完整回歸173 passed、15 deselected（覆寫保護與新slow測試加入之前），D會重跑最終狀態。一次誤用不存在的 tests/test_official_export.py 造成 pytest exit1、no tests ran；已改用實際 test_official_adapter.py，這不是程式測試失敗。原PID47084的log已有saved記錄，後續確認程序已不存在，本輪沒有終止它，也沒有原啟動器的exit code可回溯。

B段補充更正PID觀察：Get-Process仍找不到47084，但CIM/tasklist仍列出同一個舊啟動時間的IR fold0程序、1個thread、約84MB，CPU計時仍增加。新訓練正常exit0後才嘗試taskkill，exit1：`The process with PID 47084 could not be terminated. Reason: There is no running instance of the task.` 因此不能把它描述成已證實正常退出；是Windows程序查詢不一致的殘留，原因未確定。未重啟／重設GPU，未改動其已存權重。
