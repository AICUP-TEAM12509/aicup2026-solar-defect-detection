# 實際提交格式與檢查流程

更新日期：2026-11-16。本文件為自行整理的實作摘要，不附官方 kit、影像清單、樣本或標註。規則及交付階段見 [COMPETITION.md](COMPETITION.md)，評分細節見 [SCORING.md](SCORING.md)。

## 格式依據

依本機 `F:/AICUP/資料集/author-kit_1012/README.md` 第 3 節與官方 sample、格式工具實作。kit 第 3.3 節明確指出網頁格式不適用；網頁規則也指定細節以隨資料發布的 sample 與 kit 為準。

| 網頁敘述 | kit 實際格式 |
| --- | --- |
| `image_id` | 最外層以官方測試清單的影像相對路徑作 key |
| `modality` | 無此欄位，EO／IR 已在路徑中 |
| `predictions` | 無此欄位，key 的值直接為預測物件陣列 |
| `polygon` | `points` |
| `root_cause` | `reason`；寫在 root_cause 不會讀取文字 |
| Normal | `solar_panel` |
| Crack | `crack` |
| Hot Spot | `hotspot` |
| String Offline | 無對應類別；不得輸出此 label |

## JSON 結構

單一 `submission.json`，最外層為物件，各影像路徑對應陣列。每個預測包含：

- `label`：僅 `solar_panel`、`hotspot`、`crack`，全小寫。依 kit 標註慣例，crack 在 EO、hotspot 在 IR。
- `points`：2–100 組 `[x, y]`，使用該影像原始像素座標，左上為原點。2 點表示對角矩形，3 點以上依序連成多邊形。
- `reason`：異常模組的中文根因字串，最多 500 Unicode 字元。缺漏／null 不退件，但該配對文字分數為 0。正常 `solar_panel` 可省略，填了不讀取。

本專案要求涵蓋官方清單全部 1,392 張影像（EO／IR 各 696）。無預測填 `[]`。平台雖將缺少 key 視為空預測，專案仍檢查完整覆蓋。路徑須與 `test_images.csv` 逐字一致，不自行猜檔名或改斜線方向。

正常和異常均框整個模組；EO／IR 各自輸出，不共用座標。所有提交預測由系統自動產生，不人工修改答案。

## 上限與常見退件原因

| 項目 | 限制 |
| --- | --- |
| 檔案 | 單一標準 JSON，UTF-8 無 BOM，最多 52,428,800 bytes |
| 物件數 | 每圖最多 500，全檔最多 400,000 |
| 頂點 | 每物件 2–100 個，每點恰為 `[x, y]` |
| 座標 | 有限 JSON 整數或小數，絕對值 ≤ 1,000,000；不可用 bool、null 或字串 |
| 異常 reason | 字串、null 或省略；字串最多 500 Unicode 字元 |
| 非有限值 | 檔案任何位置的 NaN、Infinity、-Infinity 均退件，包含被忽略的欄位；數值溢位也不允許 |

只讀 label／points／reason；confidence 不參與評分，每個提交物件都影響定位分母。無效幾何可能通過格式檢查但不得分；不要把格式檢查通過視為預測正確。幾何處理細節見 SCORING.md。

存檔使用 `encoding="utf-8"`、`json.dump(..., allow_nan=False)`；NumPy 型別先轉 Python 數值。不要使用 utf-8-sig。依上傳頁要求提交 JSON，本次沒有確認需要壓縮。

## 本機格式檢查（PowerShell）

只做範本與格式檢查，不執行訓練。先啟用含 Python 的環境；此處的 python 指實際 Python，不能是 Windows Store 佔位捷徑。檔案路徑依實際輸出調整。

```powershell
$kit = 'F:\AICUP\資料集\author-kit_1012'
# 以下範本只產生空陣列，不能當成有效模型預測。
python -I "$kit\make_submission.py" --template 'F:\AICUP\submission-template.json'
# 模型自動推論產生 submission.json 後，再檢查它。
python -I "$kit\make_submission.py" --check 'F:\AICUP\submission.json'
```

檢查結束碼 0 後才進入上傳步驟；仍須確認影像覆蓋與選用的模型版本。sample 只是格式展示，不是可用答案。下載的工具先讀取確認來源再執行，不將官方工具複製進 repo。

## 上傳前清單

- 模型自動產生全部測試影像答案，無人工改框或改根因。
- 使用 kit 三類 label 與 points／reason，沒有沿用網頁舊欄位。
- JSON 無 BOM、無非有限值，通過官方格式工具與專案覆蓋檢查。
- 保存 commit、設定、權重版本、輸出雜湊及檢查結果。
- 核對當日提交次數與最新排行榜規則；最後一次提交會影響最終排名，來源差異見 COMPETITION.md。
- 原始影像、標註、根因原句、官方 kit、提交檔與權重不提交至 Git。
