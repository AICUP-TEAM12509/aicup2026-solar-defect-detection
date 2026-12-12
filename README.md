# AI CUP 2026｜無人機太陽能板瑕疵檢測與根因分析（TEAM_12509）

> **隊伍名稱**：`TEAM_12509`（隊員：`linick`、`johnlai07197`）  
> **GitHub 儲存庫**：https://github.com/AICUP-TEAM12509/aicup2026-solar-defect-detection  
> **Hugging Face 模型權重**：https://huggingface.co/TEAM12509/aicup2026-solar-hotspot-weights  
> **Public LB 最高紀錄**：`0.8703571`（`gdl_0870_v12p1.json`）  
> **最終鎖定提交**：`gdl_0870_v12p2.json` — **Public LB `0.8685452`（Rank 102 / 368） / Private LB `0.8360559`（Rank 74 / 368，前 20.1%）**  
> **技術報告**：[docs/AI_CUP_2026_Technical_Report.md](docs/AI_CUP_2026_Technical_Report.md) ｜ [docs/AI_CUP_2026_Technical_Report.pdf](docs/AI_CUP_2026_Technical_Report.pdf)

---

## 任務與方法總覽

本專案針對 **AI CUP 2026 無人機太陽能板瑕疵偵測競賽**，從 EO 可見光與 IR 熱像（各 696 張測試影像，其中 IR 含 496 張灰階與 200 張偽彩色）預測每片太陽能模組的多邊形、類別（`solar_panel` / `crack` / `hotspot`）及中文成因描述。

整體架構分為兩個接力推進的階段：

### Stage 1：幾何切分、多視角裂痕傳播與物理規則基線（`0.5787 → 0.8549`）
- **模組切分（`TIoU_solar_panel ≈ 0.9327`）**：利用官方背景塗黑特性，以 **U-Net 內縮遮罩** 切分相鄰模組，搭配 IR 合併框切割（WP23）與 EO ResNet18 角點偏移校正。
- **成因文字（`F1_TEXT = 1.0000`）**：依官方成因說明建立 3（裂痕）+ 4（熱斑）成因群組，並以最大期望 BERTScore（`E[max]`）挑選各群代表句，確保所有群組完整涵蓋。
- **EO 裂痕偵測（`TIoU_crack = 0.9472`）**：以官方 PRB-FPN 作為高召回候選，透過 **ORB + RANSAC 多視角跨幀傳播** 補齊漏檢，並以實體模組層級後驗過濾樹影誤報。
- **IR 熱斑基線（`TIoU_hotspot = 0.4984`）**：灰階 IR 採用免訓練穩健 `blob z ≥ 6` 閘門；偽彩色 IR 整合 6 組塗黑版 **PV-HSD-2025** 訓練之 YOLO11/YOLO26 偵測器（800 px 推論），搭配「整幀最熱 98% 門檻」與「急降量（drop ≥ 30）」物理規則，產出基線 `gdl.json`（`0.8548557`）。

### Stage 2：跨架構物理熱先驗與鄰板殘差精煉（`0.8549 → 0.87035`）
針對偽彩色 IR 存在的嚴重域落差與「整片均勻過曝誤報」瓶頸，在完全合規（不使用任何測試集偽標籤）前提下，以外部 **PV-HSD-2025** 訓練多組異質視覺骨幹，並結合鄰板對齊物理特徵進行高精度假陽性清除：
- **`v6 / v8` 異質物理熱先驗集成**：以 `32×32×32` 3D LUT 反轉 `INFERNO` 偽彩色為線性熱度，結合 `ConvNeXtV2-Base`、`DINOv3-ConvNeXt-Base` 與 `Swin-Base` 清除高信心誤報（單步 `-195` 顆即推升至 `0.86162`，實測誤報率 95.8%）。
- **`v9 / v10` 高空降質域對齊熱圖偵測器**：`Stride-2 FPN`（`ConvNeXtV2-Base + CAFormer-B36`）搭配高空縮放模糊降質增強，保護白環型真熱斑。
- **`v11` 白環 vs 過曝對比分類器**：`CAFormer-B36` 搭配合成均勻過曝難負樣本與白環飽和難正樣本（PV-HSD 驗證 AP `0.9561`）。
- **`v12` 鄰板對齊相減殘差網路 + Method 2 物理鎖**：將目標模組與鄰居模組對齊至 `36×54` 網格，計算像素級熱殘差 `res_p98` 與內部 RGB Sobel 梯度 `rgb_grad_p98`；`CAFormer-B36` 6 通道殘差網路（PV-HSD 未見序列 AP `0.9184`）結合 `rgb_grad_p98 < 250` 物理白環鎖，將 `TIoU_hotspot` 推至 **`0.56126`**、`TIoU_solar_panel` 推至 **`0.93589`**，Public LB 最高達 **`0.8703571`**。

---

## 主要里程碑成績

| 階段 | 提交檔案 | `F1_TEXT` | `TIoU_crack` | `TIoU_solar_panel` | `TIoU_hotspot` | `F1_TIoU` | **Public Score** | **Private Score** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 起點 | `sub03.json` | 1.00000 | 0.190 | 0.932 | 0.072 | — | `0.5787315` | — |
| Stage 1 基線 | `gdl.json` | 1.00000 | 0.94722 | 0.93270 | 0.49840 | 0.79266 | `0.8548557` | — |
| Stage 2 v6 | `gdl_del195.json` | 1.00000 | 0.94722 | 0.93371 | 0.52599 | 0.80231 | `0.8616176` | — |
| Stage 2 v8+v10 | `gdl_del195_onlyv8.json` | 1.00000 | 0.94722 | 0.93424 | 0.53735 | 0.80627 | `0.8643929` | — |
| Stage 2 v11+M2 | `gdl_0867_m2t4.json` | 1.00000 | 0.94722 | 0.93517 | 0.55129 | 0.81123 | `0.8678619` | — |
| Stage 2 v12 最高 | `gdl_0870_v12p1.json` | 1.00000 | 0.94722 | 0.93589 | 0.56126 | 0.81479 | **`0.8703571`** | — |
| **最終鎖定提交** | **`gdl_0870_v12p2.json`** | **1.00000** | **0.94722** | **0.93584** | **0.55355** | **0.81220** | **`0.8685452`** | **`0.8360559`** |

---

## 專案目錄結構

| 目錄 | 說明 |
| :--- | :--- |
| `src/aicup_solar/` | Stage 1 核心套件（模組切分、多視角對齊、物理熱斑規則、BERTScore 成因選擇、評分與提交匯出） |
| `scripts/` | Stage 1 訓練、驗證、評分與實驗腳本（WP0–WP52） |
| `stage2_hotspot_refinement/` | Stage 2 跨架構物理熱先驗（v9–v12）訓練、鄰板殘差特徵萃取與物理鎖融合組檔腳本 |
| `configs/` | 流程與實驗 YAML 設定檔 |
| `docs/` | 完整技術報告（Markdown & A4 PDF）與競賽／評分／提交流程文件 |
| `collaboration/` | 雙人協作協議、實驗紀錄與稽核證據 |
| `tests/` | 單元與整合測試（執行 `python -m pytest`） |
| `requirements/` | Windows / Linux / Colab 環境依賴鎖定檔 |

---

## 環境安裝與測試

```bash
# 1. 建立 Python 虛擬環境並安裝依賴（依作業系統選擇 requirements/ 下對應檔案）
pip install -r requirements/requirements-linux.txt
pip install -e .

# 2. 執行單元測試確認管線契約正常
python -m pytest
```

> **資料保護與合規聲明**：依 AI CUP 2026 競賽規定，官方影像、標註、成因原文、author kit、外部資料集原檔、模型權重（`.pt/.pth`）與提交 JSON 皆已透過 `.gitignore` 排除，不包含於本公開儲存庫中。
