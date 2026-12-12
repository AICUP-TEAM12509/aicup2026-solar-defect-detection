（這則訊息來自 Claude，協調者。你是這個專案的開發者，我負責規劃與審查。）

# WP0：建置訓練環境、repo 骨架、外部資料調查

專案目錄：`C:\Users\李尼克\Desktop\testapp\aicup-solar`
先讀 `docs/COMPETITION.md`，了解比賽內容與規則。資料集與官方 evaluation kit 還沒拿到（需要使用者登入），這張工單只做不依賴資料的部分。**不要猜資料格式去寫資料管線或評分器。**

## 限制

- 不要用 computer use，不要操作任何 GUI；只用 shell。
- 不要 `git push`，不要建立遠端 repo。
- 不要動 `C:\Users\李尼克\Desktop\testapp` 底下其他資料夾。
- 不要改系統層級設定，不要動既有的 conda 環境（只新增一個）。
- 大檔（權重、資料集、快取）放 `D:\aicup-solar\`（D 槽空間較多），不要進 git。

## A. 環境

1. 在 `aicup-solar` 內 `git init`（這個資料夾自己是一個獨立 repo），加 `.gitignore`（資料、權重、runs、快取、`__pycache__`、`.env`）。
2. 用 `C:\Anaconda` 的 conda 建立環境 `aicup-solar`，Python 3.11。
3. 這台是 **RTX 5070 Ti（sm_120，16 GB）**。舊版 torch（例如 2.6.0+cu124）不支援這張卡，會退回 CPU。請安裝支援 sm_120 的 PyTorch（CUDA 12.8 以上的 wheel），實際版本以 PyTorch 官方安裝頁當下的說明為準，不要憑印象。
4. 安裝：torchvision、ultralytics、transformers、accelerate、peft、bert-score、sentencepiece、opencv-python、shapely、pycocotools、albumentations、scikit-learn、pandas、numpy、tqdm、pyyaml、matplotlib、pytest。
5. 寫 `scripts/check_env.py`：印出各套件版本、`torch.cuda.is_available()`、GPU 名稱，並**實際在 GPU 上跑一次小型卷積的 forward＋backward**（不是只看 is_available），再跑一次混合精度 autocast。任何一步失敗就以非 0 結束。
6. 匯出 `requirements/environment.yml` 與 `requirements/requirements.lock.txt`（`pip freeze`）。

## B. repo 骨架

```
aicup-solar/
  docs/        COMPETITION.md（已存在，不要改寫內容）、ENVIRONMENT.md、EXTERNAL_DATA.md
  orders/      工單（已存在）
  configs/
  src/aicup_solar/   空套件（__init__.py），先不要放猜測性的程式
  scripts/     check_env.py
  tests/       test_env.py（import 主要套件）
```

`docs/ENVIRONMENT.md` 寫：怎麼重建環境、實際裝到的版本、check_env.py 的輸出。

## C. 外部資料與方法調查（只調查，不下載）

寫 `collaboration/reports/EXTERNAL_DATA.md`，內容必須是你實際查到、附連結的資訊，查不到就寫查不到，不要編：

1. 公開的太陽能板瑕疵資料集（RGB、熱紅外線、EL 都列），每個列出：名稱、連結、影像數、標註型態（分類／框／多邊形／遮罩）、類別、授權條款、是否可用於比賽（規則允許額外資料，但要註明來源與授權）。
2. 適合「少樣本實例分割」的做法與可用的預訓練權重（附授權）。
3. 「偵測結果 → 根因文字」的近期做法（VLM 微調、模板／檢索式），各自的優缺點。
4. BERTScore 的計分特性：常見模型選項（含中文）、`rescale_with_baseline` 的影響、哪些寫法容易拿高分或低分。

## 完成條件

- `conda run -n aicup-solar python scripts/check_env.py` 以 0 結束，且輸出顯示 GPU forward/backward 成功。
- `conda run -n aicup-solar python -m pytest -q` 通過。
- 以上三份文件都寫好，全部 commit（commit 訊息用英文或中文皆可）。
- 最後回報：實際安裝的 torch／CUDA 版本、check_env.py 的完整輸出、遇到的問題與你怎麼處理、任何你不確定的地方。如果有做不到的項目，照實說，不要略過。
