# WP1 A：Windows 訓練堆疊實測

2026-11-15，Windows 原生／Python 3.11.18／torch 2.15.0+cu132／torchvision 0.29.2+cu132／RTX 5070 Ti 16 GB。結論：**YOLO GPU 分割訓練、權重載入與多邊形推論成功；SAM 2.1 tiny 框提示 GPU 遮罩成功，但可選 CUDA 後處理 extension 編譯失敗**。不代表完整官方任務或模型品質通過。

GPU 已有其他工作（開始時約 8,846 MiB 已用、7,150 MiB 可用），未停止它們。下表顯存是本 Python 程序的 PyTorch allocator 峰值（`max_memory_allocated`／`max_memory_reserved`，涵蓋載入、實測與推論），不是整張卡總用量或驅動 context 的完整占用。時間為同步 CUDA 後的 wall time，受其他工作、首次 kernel／worker 啟動影響，沒有當成穩態 benchmark。

## Ultralytics：成功

版本 ultralytics 8.4.214，使用官方 [YOLO11n-seg 預訓練權重](https://docs.ultralytics.com/models/yolo11/) 與 [coco8-seg](https://docs.ultralytics.com/datasets/segment/coco8-seg/)（4 train、4 val），320 px、batch=2、3 epochs、seed=0、AMP=True、workers=2。

```powershell
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/smoke_yolo.py
```

* 完整 `model.train` 呼叫含資料／AMP 初始化、訓練與驗證：20.0212 秒（首次權重建立／下載不包含，coco8 下載若在 train 內則包含）。訓練器自身 epoch 報告 0.003 小時。
* AMP 自檢 `AMP: checks passed`；讀回 `trainer.amp=True`。
* Windows `requested_workers=2`，實際 `train_loader.num_workers=2`，三個 epoch 完成且沒有 worker crash／deadlock。四張小圖的結果不能推論大型資料的吞吐或穩定性。
* 峰值 allocated **174.0923 MiB**、reserved **198.0 MiB**。320 px 小 batch 的小模型，不能推算正式解析度與大型 backbone 的用量。
* 重新載入 `best.pt`，在 val 的 `000000000036.jpg` 推論：**0.1336 秒**（不含重新載入權重時間），取得 **2 個多邊形**（`masks.xy`，每個至少 3 點）。這是輸出可用性驗證，未人工判定分割品質。
* 權重：`D:/aicup-solar/runs/wp1-yolo/weights/best.pt`、`last.pt`。完整座標與數字：`D:/aicup-solar/runs/wp1-yolo-report.json`；訓練曲線數值：同 run 的 `results.csv`。
* 出現 Slow image access 提示（首次掃描約 15 MB/s），但訓練完成；沒有更改磁碟／系統設定。所有資料、權重、labels cache 與 runs 均在 D 槽。

## SAM 2.1 tiny：核心推論成功，extension 失敗

使用 [官方 repo](https://github.com/facebookresearch/sam2) 固定 commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`，distribution `sam-2==1.0`；hydra-core 1.3.8、iopath 0.1.10。官方 [模型與訓練程式授權 Apache-2.0](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/README.md#license)。

實際安裝（只修改 aicup-solar 環境；先將 PYTHONNOUSERSITE=1、PIP_CACHE_DIR 與 TEMP／TMP 設到 D 槽，見 ENVIRONMENT.md）：

```powershell
& C:/Anaconda/envs/aicup-solar/python.exe -m pip install -v --no-build-isolation -c configs/cuda-constraints.txt 'sam-2 @ git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
Invoke-WebRequest https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt -OutFile D:/aicup-solar/weights/sam2.1_hiera_tiny.pt
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/smoke_sam.py
```

預設安裝嘗試編譯 extension，確切錯誤／警告包括：

```text
FileNotFoundError: [WinError 2] 系統找不到指定的檔案。
('The detected CUDA version (%s) mismatches the version that was used to compilePyTorch (%s). Please make sure to use the same CUDA versions.', '12.8', '13.2')
Failed to build the SAM 2 CUDA extension due to the error above. You can still use SAM 2 and it's OK to ignore the error above, although some post-processing functionality may be limited ...
```

這是 **本機編譯 toolkit 與 wheel runtime 不同** 的實測限制，不是 sm_120 的 forward 不支援。遵循 setup.py 預設 `SAM2_BUILD_ALLOW_ERRORS=1` 的官方 fallback，pip 退出碼 0；沒有安裝／更改系統 toolkit、編譯器、PATH 或其他 conda 環境。`sam2._C` 不存在，可選連通區／小洞等 CUDA 後處理沒有驗證，不能說 extension 安裝成功。若要刻意重建相同純 Python 安裝，可在該次 pip 程序設 `SAM2_BUILD_CUDA=0`（此明確跳過編譯的重建方式未另行重裝測試）。

實際用同一張 coco8 val 圖，取前述 YOLO 第一個多邊形的外接框（不是人工修正測試資料），`set_image`＋`predict(box=..., multimask_output=False)`，GPU BF16 autocast。輸出 `(1, 640, 481)` 遮罩，非空。完整框、面積、時間、顯存與 confidence 保存在 `D:/aicup-solar/runs/wp1-sam-report.json`；遮罩 `D:/aicup-solar/runs/wp1-sam-mask.npy`。此分數是模型自身估計，不是官方指標。

初次成功實測：載入 **0.8923 秒**、set_image＋predict **0.4156 秒**，遮罩面積 **92,587 pixels**，模型分數 **0.9609375**；峰值 allocated **492.7124 MiB**、reserved **626 MiB**。初次 PIL→NumPy 的只讀陣列觸發 torchvision 警告，腳本已改用可寫副本並重新執行。

## Desktop 交接後重新驗證

以下是重新執行相同命令的當次結果；上文首次量測保留為歷史紀錄，D 槽 JSON／run 檔案已更新為本次結果。

| 項目 | 本次結果 |
|---|---|
| YOLO 訓練／單圖推論 | 15.0120 秒／0.1010 秒；3 epochs、AMP=True、實際 workers=2、2 個多邊形 |
| YOLO allocated／reserved 峰值 | 174.0923／198.0 MiB |
| SAM 載入／set_image＋predict | 0.8285／0.3794 秒；面積 92,587、分數 0.9609375 |
| SAM allocated／reserved 峰值 | 492.7124／626.0 MiB；extension_present=False |
| check_env.py | exit 0；FP32 與 autocast FP16 CUDA forward/backward PASS |
| python -m pytest -q | exit 0；22 passed in 7.84s |
| python -m pip check | exit 0；No broken requirements found. |

命令使用 `C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar`，依序執行 `python scripts/smoke_yolo.py`、`python scripts/smoke_sam.py`，另執行 `python scripts/check_env.py`、`python -m pytest -q`、`python -m pip check`。完整 log 在本機 `.codex-logs/wp1-desktop-*.log`（git 忽略）；關鍵數字保存在此文件。

修正環境匯出器：conda export 只輸出 `sam-2==1.0`，會遺失 Git 來源；現在用 pip freeze 的 PEP 610 直接來源補回，兩份環境檔皆固定同一 SAM commit。未另建環境測試重建。重新執行 SAM 僅有 torch.jit.script deprecated 警告，沒有只讀 NumPy 警告。

## AGPL-3.0 與程式交付

來源：[Ultralytics 官方授權](https://www.ultralytics.com/license)、[AGPL-3.0 正文](https://www.gnu.org/licenses/agpl-3.0.html)（尤其第 5、6、13 條）。Ultralytics 官方對其軟體與 AI 模型提供 AGPL-3.0 或 Enterprise 路徑，本專案目前按 AGPL-3.0 實驗。

「比賽後交完整程式碼」與提供 Corresponding Source 的方向相容，本身不是禁止使用理由；但**交主程式一份就不一定完成授權義務**。交付／散布受涵蓋程式及其衍生整合時，需保留版權與授權聲明，提供相應原始碼、修改、必要建置／執行資訊，並按適用的 AGPL 條件授權，不能對收件人另加剝奪 GPL 權利的限制。若修改程式並以網路服務讓使用者互動，第 13 條還要求提供取得相應原始碼的機會。私人本機訓練不等於立刻必須公開到 GitHub。

最終整合哪些檔案構成衍生／結合作品、模型與其他元件如何散布，仍需依實際交付包確認；不能把有獎金直接等同禁止，也不能承諾「整個任意閉源產品都沒問題」。目前未發現比賽要求交程式這件事與 AGPL 必然衝突。正式交付前需核對主辦方的原始碼保密／再散布條款與上述權利相容；本次沒有替專案選購 Enterprise 或對外發布。
