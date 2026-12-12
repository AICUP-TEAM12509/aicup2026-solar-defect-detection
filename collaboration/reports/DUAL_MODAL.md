# WP2 A：雙模態分割

**結論：本版 Ultralytics 原生 4／6 通道實例分割可訓練、推論及匯出 TorchScript；segmentation 的內建 TTA 不支援，會警告後退回單尺度。** 此結論限下述版本與路徑，不能概括所有 export backend。RGB＋IR 必須先對齊與明定通道順序／數值尺度，不能直接把兩張未校正影像拼接當可用方案。

所有影像都是程式合成的矩形：256×256，8 train＋2 val；IR 是自造灰階強度，6ch 用它重複三次。不是實際熱感測數值，也不是比賽資料／類別／評分。任何訓練指標及多邊形數量只證明接線，不代表模型品質。

## 官方依據及版本

Windows／Python 3.11.18／torch 2.15.0+cu132／Ultralytics 8.4.214／OpenCV 5.0.0.93／RTX 5070 Ti。

- [官方 multispectral 文件](https://docs.ultralytics.com/datasets/detect/coco8-multispectral/)：dataset YAML 的 `channels` 指定頻帶數，TIFF 儲存多通道。文件範例是 detection；本次額外實跑 segmentation。
- 固定版本 [SegmentationTrainer.get_model](https://github.com/ultralytics/ultralytics/blob/v8.4.214/ultralytics/models/yolo/segment/train.py)：建構 SegmentationModel 時傳入 `ch=self.data['channels']`。
- [BaseModel.load／DetectionModel._predict_augment](https://github.com/ultralytics/ultralytics/blob/v8.4.214/ultralytics/nn/tasks.py)：前者處理第一層權重部分移植，後者限制 TTA head。
- [augment.py](https://github.com/ultralytics/ultralytics/blob/v8.4.214/ultralytics/data/augment.py)：Mosaic、RandomPerspective、RandomFlip、RandomHSV、Albumentations、LetterBox、Format。
- [TIFF 讀取 patches.py](https://github.com/ultralytics/ultralytics/blob/v8.4.214/ultralytics/utils/patches.py)、[base.py](https://github.com/ultralytics/ultralytics/blob/v8.4.214/ultralytics/data/base.py)、[predictor.py](https://github.com/ultralytics/ultralytics/blob/v8.4.214/ultralytics/engine/predictor.py)：讀取旗標與 preprocess 通道順序。

## 第一層、頻帶、增強

`BaseModel.load` 先依相同 shape 轉移，再特別處理 `model.0.conv.weight`：4／6ch 的前三個輸入通道逐值複製原 3ch filter；新增通道保留建構時隨機值，沒有複製平均值或自動置零。腳本對前三個通道逐值相等、新增部分與 load 前相同各做 assert。後續訓練會更新新增 filter；不可把「Transferred」看成所有頻帶已預訓練。

多通道 TIFF／ndarray 不做 3ch 的 BGR→RGB reversal，因此本測試明定 `[R,G,B,IR]` 或 `[R,G,B,IR,IR,IR]`。直接餵多通道時也維持此順序；3ch OpenCV 影像路徑的行為不同。

| 增強 | 此版行為／處理 |
|---|---|
| mosaic、翻轉、縮放／平移 | 幾何作用在整個 HWC 陣列，共用位置，不分別抽樣各頻帶；實際訓練開 mosaic=1、flipud/fliplr=.5、scale=.2、translate=.1 |
| affine／letterbox padding | 此版 affine 使用四個相同 114 border 值，letterbox 對多通道建全頻帶 padding。等值頻帶經 affine／padding 仍逐值相同的探針通過 |
| HSV | 非 3ch 直接 bypass；本測試仍顯式 hsv_h/s/v=0。若要 RGB 色彩增強，須另寫只改 RGB slice 的版本；IR 不應套 Hue／Saturation |
| Ultralytics Albumentations wrapper | 對非 1／3ch bypass（即使啟動 log 列出 CLAHE／ToGray）；不能假設已套用。多模態專用強度增強需分頻帶實作，幾何仍共享 |
| Format／predict preprocess | 只有 3ch reverse，4／6ch 保留順序；腳本驗證 Format 像素順序 |

額外實測 multipage grayscale TIFF roundtrip 與原 HWC 完全相同；有洞／遮罩的工具語意仍依 TOOLS.md。重要限制：這版 loader 在一般 IMREAD_UNCHANGED 會把 uint16 取高 byte 成 uint8，trainer 再除以 255。正式 radiometric IR 必須在未來資料 adapter 明確校正／縮放，不能直接用此預設而默默丟精度。此工單沒有寫官方資料 adapter。

## 命令與實測

```powershell
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/smoke_dualmodal.py --channels 4
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/smoke_dualmodal.py --channels 6
```

YOLO11n-seg 預訓練，3 epochs、imgsz=256、batch=2、workers=2、AMP=True、seed=0。兩個命令均 exit 0。

| 項目 | 4ch | 6ch |
|---|---:|---:|
| train wall time（含初始化／驗證） | 14.4155 s | 13.3445 s |
| train peak allocated／reserved | 143.0322／196 MiB | 145.0376／194 MiB |
| 單圖 ndarray 推論（含首次初始化） | 0.1112 s | 0.1063 s |
| 非退化 polygons | 5 | 5 |
| TorchScript 匯出 | 0.5 s | 0.4 s |

多邊形使用 `conf=.001,max_det=5` 的刻意低閾值，只為檢查輸出型態，不能當定位品質。train 耗時差異也不是6ch比較快的證據。顯存是本程序 PyTorch allocator 峰值，不是整張卡總量。

推論 ndarray → masks.xy 成功。TorchScript 匯出後真的 `torch.jit.load`，用 `(1,C,256,256)` CUDA tensor 執行，輸出 `(1,37,1344)` detection/mask-coeff 與 `(1,32,64,64)` prototypes，所有值有限。未另做 TorchScript 高階 predictor 後處理或 PT／export 數值等價比較；ONNX、TensorRT、CoreML 等 backend 未測，不能承諾全支援。可視化／影片／相機等偏 RGB 的其他入口也未驗證。

實際 TTA 警告：`Model does not support 'augment=True', reverting to single-scale prediction.` 不是報錯，但沒有真正 TTA；與多通道無關，segmentation head 本身不在該 TTA 支援範圍。若需 TTA 要另做共用影像變換、反變換與 instance 融合，待官方規則再設計。

首次探針錯用舊 API 得 `AttributeError: 'RandomPerspective' object has no attribute 'affine_transform'`；查本機同版本原始碼後改 `get_params`＋`apply_image`，未改第三方套件。其餘提示為 TorchScript／half 介面的 deprecation。無新增套件。

報告／完整多邊形：`D:/aicup-solar/runs/wp2-{4,6}ch-report.json`；權重及 export：`runs/wp2-{4,6}ch/weights/`；合成 TIFF／labels：`D:/aicup-solar/data/wp2-synthetic-{4,6}ch/`。本機 log `.codex-logs/wp2-a-{4,6}ch.log`。

## 替代方案與建議

先保留 4ch early fusion 作為取得已對齊 RGB＋單波段 IR 後的第一個實驗，對尺度／順序加顯式檢查；6ch 重複 IR 沒有增加資訊。若感測器對位或標定有實質困難，可考慮：

- RGB 與 IR 各自一個 3ch model，再對可對應的座標融合：保留現成 3ch 生態與獨立增強，但推論兩次、需要額外配準／去重策略，不能假定提高 F1。
- IR 固定尺度映射成灰階重複或偽彩 3ch：直接沿用 3ch 權重與 export，但不是真正同時融合 RGB，偽彩可能扭曲定量溫度關係。

通道順序、16-bit 降精度與 segmentation TTA fallback 等可持續沿用的教訓記於此文件；沒有修改全域記憶。
