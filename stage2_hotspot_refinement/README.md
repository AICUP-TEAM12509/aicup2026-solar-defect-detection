# Stage 2：跨架構物理熱先驗與鄰板殘差熱斑精煉管線（0.8549 → 0.87035）

本目錄整理第二階段（2026-11-28 ～ 2026-12-03）針對 **偽彩色 IR 熱斑假陽性（False Positives）** 所建立的跨架構視覺模型與物理保護鎖管線。在鎖定 Stage 1 的 `F1_TEXT = 1.0`、`TIoU_crack = 0.94722` 與模組幾何切分的前提下，將 Public LB 最高推進至 **`0.8703571`**（`TIoU_hotspot`：`0.49840 → 0.56126`、`TIoU_solar_panel`：`0.93270 → 0.93589`），最終鎖定提交版 `gdl_0870_v12p2.json` 取得 **Public `0.8685452` / Private `0.8360559`（Rank 102 / 368）**。

## 目錄結構

```text
stage2_hotspot_refinement/
├── train/
│   ├── train_v9_heatmap_highres.py         # v9 高解析 Stride-2 FPN 熱圖偵測器（ConvNeXtV2-Base, 6ch）
│   ├── train_v10_heatmap_domain_aligned.py # v10 高空降質域對齊熱圖偵測器（ConvNeXtV2 + CAFormer-B36）
│   ├── train_v11_ring_vs_overexp.py        # v11 白環真熱斑 vs 均勻過曝對比分類器（CAFormer-B36, 6ch）
│   ├── train_v12_grid_residual.py          # v12 鄰板對齊相減殘差網路（CAFormer-B36, 6ch）
│   └── train_track2_seg.py                 # Track 2 YOLO26m-seg 輔助分割驗證腳本
├── features/
│   ├── test_method2_grid_residual.py       # Method 2 鄰板對齊相減殘差與 RGB 梯度特徵（res_p98 / rgb_grad_p98）
│   ├── inspect_only_v8.py                  # v8 與 v10 候選分歧檢視
│   └── render_v10_pools.py                 # 候選池視覺化抽檢工具
├── fusion/
│   ├── analyze_v10_and_build_cands.py      # v10 候選池分析與建置
│   ├── build_v10_candidates.py             # v10 刪補候選組檔
│   ├── build_v11_tomorrow_cands.py         # v11 階梯閾值候選組檔
│   ├── build_m2_guarded_cands.py           # Method 2 物理白環鎖（res_p98 + rgb_grad_p98）組檔
│   └── merge_full_submission.py            # EO / IR 全模態提交檔合併與格式檢查
└── scripts/
    ├── run_v12.sh                          # v12 訓練與推論執行腳本（Linux / H200）
    └── run_track2.sh                       # Track 2 分割訓練執行腳本
```

## 核心設計重點

1. **INFERNO 3D LUT 線性溫度反轉（`v6 / v8 / v11 / v12`）**：透過 `32×32×32` 5-bit 3D LUT 將 DJI 偽彩色 `INFERNO` BGR 影像即時反轉為線性熱度圖，消除偽彩色映射帶來的非線性失真。
2. **異質視覺骨幹集成否決（`v6 → v8 → v11 → v12`）**：結合 `ConvNeXtV2-Base`、`DINOv3-ConvNeXt-Base`、`Swin-Base` 與 `CAFormer-B36`，全部於塗黑版外部資料集 **PV-HSD-2025**（依序列切分不洩漏）與官方訓練集上訓練，嚴禁使用任何測試集偽標籤。
3. **Method 2 鄰板對齊相減與白環梯度物理鎖**：
   - 將目標模組與同列鄰居模組對齊至固定網格（`36×54`），計算像素級熱殘差 $R = T_g - N_g$（取第 98 百分位 `res_p98`）與內部 RGB Sobel 梯度（取第 98 百分位 `rgb_grad_p98`）。
   - `v12` 網路直接以 6 通道輸入學習鄰板殘差特徵；後處理搭配 `rgb_grad_p98 < 250` 物理鎖，精準區分「整片均勻過曝假陽性」與「高梯度飽和白環真熱斑」。

## 執行說明

- 訓練與推論腳本預設讀取環境中的官方測試集路徑與已預處理的 `pvhsd2025_masked` 資料夾；執行前請依本機／伺服器環境調整路徑常數。
- 依競賽規定，所有比賽影像、標註、外部資料集壓縮檔、模型權重（`.pt`）與提交 JSON 均不納入版本控制。
