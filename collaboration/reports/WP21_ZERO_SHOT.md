# WP21：零樣本模組評分，pilot 完成、全量受阻

2026-11-18，linick。本輪**未完成全量驗證或候選產生**，任務標 blocked；不能從吞吐量推論異常辨識有效。

## 已完成與實測

兩個提示詞在 `eec9abc` 固定後才執行模型，沒有依分數或測試影像增修。官方 Qwen3-VL-8B-Instruct（revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`）本機載入時 NF4，視覺編碼器及 LM head 不量化，沒有 CPU offload、微調或文字生成。

`module_cls.warp` margin .25，EO 384×640、IR 192×320 原始 RGB；VLM 不走 classifier_view。視覺面積預算 384²。IR 另在整張訓練影像先套 INFERNO／MAGMA／HOT（依 sample ID 雜湊固定選一種），JPEG90 後裁切。所有裁切留資料碟。

| 項目 | 模組／正例數 | 實測時間 |
|---|---:|---:|
| IR 原圖快取 | 26,701／444 | 合併於下列準備時間 |
| IR 套色快取 | 26,701／444 | 同上 |
| EO 快取 | 29,905／352 | 同上 |
| 全部 CPU 準備 | 83,307 次待評分 | 98.92 秒；33,122,011,496 bytes |

pilot 不按標籤取樣，每模態每群組最多 50 個，12 群組共 600 個；IR 原圖、IR 套色、EO 各跑 600 個。

| 8B NF4，batch 4 | 模組數 | 秒／模組 | 推論秒數 |
|---|---:|---:|---:|
| IR 原圖 | 600 | .073216 | 43.93 |
| IR 套色 | 600 | .071098 | 42.66 |
| EO 原圖 | 600 | .065369 | 39.22 |
| 平均 | 1,800 | .069894 | 載入與 pilot 全程 152.27 秒 |

載入 19.92 秒；PyTorch allocated 峰值 7,180.40 MiB。yes token 9693、no token 2152；首批以完整詞表的最後位置 log-softmax 對照兩列 head 分數，最大誤差 **0.0**。不建立「全序列×詞表」logits。

最保守全量估計：`1.25 × .069894 × (83,307 + 65,064) + 2 × 19.92 + 180 = 13,182.70 秒`，約 3.66 小時。65,064 是測試模組快取的數量，僅讀快取做排程估算，沒有解碼測試影像。實際候選若只用 band gate，需評分的測試模組更少。

## 未完成原因與資源證據

為減少全量耗時，另以相同模型／解析度／提示詞測 batch 16，尚未查看 AP。該程序在 Qwen decoder layernorm 報：

```text
torch.AcceleratorError: CUDA error: out of memory
```

當時系統實體可用記憶體約 1 GB、虛擬記憶體餘額約 .5 GB；觀察到非本工單 `language_server_windows_x64` 的 private bytes 約 156.45 GiB、working set 約 40.97 GiB。沒有終止該語言伺服器；稍後它消失，系統可用記憶體回到約 47 GiB。**因此不能把 batch 16 的錯誤直接當成 8B 的顯存容量上限，因果尚未確定。**

失敗 Python PID 28860 留在 nvidia-smi；系統列出一個 thread、working set 約 68 KiB，GPU 使用量仍約 9 GiB。Get-Process／taskkill 均回報沒有 running instance；嘗試只針對已核對命令的本工單失敗程序清理，沒有成功終止其他程序。清理本次 conda 包裝程序後，殘留仍未釋放。沒有重設 GPU／驅動。

回退 batch 4 的 full 指令停在 `require_idle()`：`GPU training/compute PID(s) [28860]; no process stopped`。等待數分鐘仍未恢復，14:08 停止**自己的 guard-wait 程序**；沒有重疊 GPU 推論，沒有背景全量工作繼續跑。失敗 pilot 保守計入 215 秒，加成功 pilot 共 367.27 秒；等待不冒充模型運算量。

## 評分與融合狀態

已實作 VLM、凍結訓練 empirical-CDF 名次平均，以及 IR z∈[4,8) 的 VLM gate；閾值只用訓練官方 soft F1 選，其他 z 區間保留。EO 沒有虛構 blob z，與 CNN 比較及融合。GT／CNN bank 的樣本、實例索引、群組、標籤與完整機率已逐列核對。

但 full 尚未產生完整分數，**各群組 AP、soft F1、融合比較及候選均未執行，沒有填 0 假裝量測**。未產生或上傳提交檔；代表句與主線預設不變。

未來結果是 GT-module 判別測試，不是 OOF 預測幾何的完整定位結果；CNN 是舊 group-OOF、VLM 免訓練。沒有異常的群組 AP 記未定義，但其 FP 納入整體 soft F1。融合／閾值在同一訓練集選擇，必須標示校準樂觀性。

## 版本、測試與續跑

成功 batch4 pilot 的 source commit：`3dc9bb531d985c7748cd4740cb866bdc15a7f339`；後續 budget／batch pin 紀錄與失敗 batch16／等待中的 full 使用 `5bfc6cfa756f99d936ee9482f62d68b1a1a8764d`，兩者的核心 token scorer 未變。實驗規格位於 `configs/experiments/linick-wp21-vlm-zero-shot.json`。資料版本沿用 task 中既有 pixels／labels SHA 標識；本輪重新核對 manifest SHA 與 row bank SHA，未重新雜湊全部原始影像。

- manifest SHA：`df4304aef0db09b5d4a4bc38c0bd9f2e40396e27d3d5e08691988a5c9a0e652e`
- GT-module bank 身分 SHA（非交叉驗證 split）：`3178497552abae940d6921ce228fa81ec7136be709c89bea13be31c9773e4caa`
- official scorer SHA：`a2d5eefaa0aef4bb3661976bb867efb0e362045a4e8f9cd86f8ac6d54ffb3ec4`
- pytest：327 passed、18 deselected，22.70 秒；針對測試 7 passed，含 EO 內部 target 改名與官方逐項分數等價、兩列 head 與完整 log-prob 差、padding、固定 CDF、gate 邊界。
- WP11 保護清單 19 檔 SHA 全未變。保密檢查 PASS。

私有產物：`linick-store:wp21/`（banks、成功 pilot、測試）；`linick-store:wp21-b16/`（失敗 trace）；`linick-store:wp21-final/`（batch4 續跑資料、identity、已停止的 guard log）。未透過協作管道交換私有產物。

先確認殘留 PID 消失、GPU guard 通過，必要時由使用者安排重啟；不要繞過 guard，也不自行關其他程式。核對舊 identity 的依賴 SHA 與目前檔案一致後，以新私有 output 目錄沿用 banks junction、成功的 batch4 scores、含前次預算的 pilot.json，重新 `pin --batch 4` 後執行 `full --batch 4`。runner 會檢查 identity／spec／HEAD，所以不能在 closeout commit 後直接假裝舊 pin 仍對應新 HEAD。餘下 AP／F1、融合與條件候選完成後才轉 review。

## Final result (2026-11-18, coordinator review)

Full run finished in 5862 s (one process, batch 4). Macro AP over training groups, GT module geometry:

| Domain | blob z / baseline | CNN | VLM alone | best fusion |
|---|---|---|---|---|
| IR original | .820 | .674 | .259 | band_gate .810 |
| IR palette | .852 | .665 | .263 | band_gate .845 |
| EO | .629 | .629 | .458 | rank_average .606 |

No fusion beats the baseline, so no candidate is eligible (none built). WP21 closes as a negative result.
