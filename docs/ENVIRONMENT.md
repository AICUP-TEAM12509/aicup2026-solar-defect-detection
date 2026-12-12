# WP0 訓練環境

本機：Windows x86-64、RTX 5070 Ti 16 GB（compute capability 12.0 / sm_120），NVIDIA 驅動 596.49。只新增 `C:\Anaconda\envs\aicup-solar`；沒有修改其他環境或系統設定。資料、模型、套件下載快取與暫存使用 `D:\aicup-solar\`。GPU 當時有其他 Python 工作，本次僅執行 2×3×32×32 小卷積，不中止既有程序。

## 官方 wheel 選擇

2026-11-15 實際以 HTTP 讀取 [PyTorch 官方安裝頁](https://pytorch.org/get-started/locally/) 的 `pt_published_versions`：Windows stable CUDA 指令列出 `cu132` 與 `cu134`，`latest_stable=2.15.0`。[cu132 wheel 索引](https://download.pytorch.org/whl/cu132/torch/) 有 CPython 3.11 Windows wheel。由於本機 `nvidia-smi` 顯示驅動最高支援 CUDA 13.2，選 **cu132**。頁面的靜態 fallback 曾顯示 2.7.0，這次以動態安裝矩陣、實際 wheel 及執行結果交叉確認。

`nvidia-smi` 的 CUDA 是驅動能力，`torch.version.cuda` 才是所裝 torch 的 CUDA runtime 版本；不需安裝系統 CUDA Toolkit。舊版 torch 缺少 sm_120 kernel 時可能在執行 CUDA kernel 時報錯，不能把 `is_available=True` 當通過，也不能假設框架會自動安全切回 CPU。

## 重建（PowerShell）

在專案根目錄執行。若同名環境已存在，先選新名稱並一併調整命令；不要刪除或覆蓋既有環境。

```powershell
New-Item -ItemType Directory -Force D:/aicup-solar/cache/conda,D:/aicup-solar/cache/pip,D:/aicup-solar/tmp | Out-Null
$env:CONDA_PKGS_DIRS = 'D:/aicup-solar/cache/conda'
$env:PIP_CACHE_DIR = 'D:/aicup-solar/cache/pip'
$env:TEMP = 'D:/aicup-solar/tmp'
$env:TMP = $env:TEMP
$env:PYTHONNOUSERSITE = '1'
& C:/Anaconda/Scripts/conda.exe env create -f requirements/environment.yml
& C:/Anaconda/Scripts/conda.exe run -n aicup-solar python -c "from ultralytics import settings; settings.update({'datasets_dir':'D:/aicup-solar/data','weights_dir':'D:/aicup-solar/weights','runs_dir':'D:/aicup-solar/runs'})"
& C:/Anaconda/Scripts/conda.exe run -n aicup-solar python -m pip check
& C:/Anaconda/Scripts/conda.exe run -n aicup-solar python scripts/check_env.py
& C:/Anaconda/Scripts/conda.exe run -n aicup-solar python -m pytest -q
```

`requirements/environment.yml` 由 `conda env export` 匯出，移除機器絕對 prefix，並在 pip 區加入官方 CUDA extra index；包含精確 conda build、pip 版本與此環境專用變數，主要供本機 Windows 重建，**不是已驗證的 Colab/Linux 環境**。沒有另外建立第二個環境做完整重建測試。

另一條路是 `conda create -n aicup-solar python=3.11 pip -y` 後，以環境的 Python 執行：

```powershell
& C:/Anaconda/Scripts/conda.exe run -n aicup-solar python -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 -c configs/cuda-constraints.txt -r requirements/requirements.lock.txt
& C:/Anaconda/Scripts/conda.exe env config vars set -n aicup-solar PYTHONNOUSERSITE=1 HF_HOME=D:/aicup-solar/cache/huggingface TORCH_HOME=D:/aicup-solar/cache/torch YOLO_CONFIG_DIR=D:/aicup-solar/cache/ultralytics MPLCONFIGDIR=D:/aicup-solar/cache/matplotlib PIP_CACHE_DIR=D:/aicup-solar/cache/pip TEMP=D:/aicup-solar/tmp TMP=D:/aicup-solar/tmp NO_ALBUMENTATIONS_UPDATE=1
```

`requirements/requirements.lock.txt` 是實際 `python -m pip freeze`，未加入假想依賴；不含 conda 管理的 Python／系統 runtime。此鎖檔沒有 artifact hash，日後來源移除或供應鏈變動仍可能影響重建。安裝時使用 CUDA constraints，後續新增套件也應帶 `-c configs/cuda-constraints.txt`，防止解析器改換 torch 發行版。

上述 Ultralytics settings 命令將新建的 D 槽設定檔內 datasets／weights／runs 預設路徑也改到 D 槽；第二種重建路徑同樣需執行。它沒有變更其他環境的 Ultralytics 設定。Albumentations 會依賴 `opencv-python-headless`，而工單要求 `opencv-python`，因此鎖檔同時保留兩者的相同版本；兩個 wheel 共用 cv2 namespace，本次 import 通過，但未驗證 GUI API。後續如需調整 OpenCV 套件需一併重裝／驗證，避免解除其中一個套件時移除共用檔案。

`conda run` 會套用環境專用變數；直接呼叫 Python exe 不會自動套用它們，若不用 conda run，需先 activate。`check_env.py` 自帶主要模型快取的預設路徑，但不等同完整環境 activation。不要在 repo 直接啟動未指定輸出目錄的下載／訓練；後續資料、權重與 runs 明確指定到 D 槽。

## 問題與處理

* conda 建立尚未完成時，第一次直接呼叫新環境 Python 得到找不到 exe；等待 conda 建立成功後重試，沒有改動既有環境。
* 首次下游套件解析在 torch 安裝完成前開始，解析器選了 PyPI `torch-2.15.0` CPU wheel。已在安裝階段前中止該 pip 程序，待官方 CUDA 安裝成功後，以 `torch==2.15.0+cu132`、`torchvision==0.29.2+cu132` 約束重新解析。最終檢查驗證 CUDA 版本與真實 kernel 執行。
* 直接 Python pip 安裝提示 Scripts 不在 PATH：未修改全域 PATH；使用 `conda run ... python -m ...`。conda run 的 TEMP／TMP override 警告是環境專用 D 槽暫存覆蓋本程序繼承值，不是系統設定變更。
* Windows user-site 可能混入其他環境套件，因此設定 `PYTHONNOUSERSITE=1`，檢查腳本逐一核對 distribution 路徑位於 `sys.prefix`。

## 範圍與後續 gate

本次只驗證套件 import、原生小卷積的 CUDA FP32／autocast FP16 forward + backward。沒有下載預訓練權重、官方資料／evaluation kit，沒有訓練完整模型或驗證 BERTScore 模型載入、VLM 量化、SAM 自訂 extension、Colab 重現。`src/aicup_solar/__init__.py` 保持空白，未臆測資料管線或評分器。

專案可持續使用的環境教訓已記錄在本文件的 wheel 選擇、CUDA 約束、快取與 user-site 隔離段落，未修改全域記憶。


## 實際版本與完整驗證輸出

驗證日期：2026-11-15。以下保留第一次執行的完整合併 stdout/stderr（含首次建立 Ultralytics 設定與 conda 暫存變數提示），退出碼 0。各主要套件實際版本即列於輸出；全部間接依賴版本見根目錄鎖檔。

```text
Python: 3.11.18
WARNING: overwriting environment variables set in the machine
Executable: C:\Anaconda\envs\aicup-solar\python.exe
torch: 2.15.0+cu132
torchvision: 0.29.2+cu132
Creating new Ultralytics Settings v0.0.8 file
View Ultralytics Settings with 'yolo settings' or at 'D:\aicup-solar\cache\ultralytics\Ultralytics\settings.json'
overwriting variable ['TMP', 'TEMP']
Update Settings with 'yolo settings key=value', i.e. 'yolo settings runs_dir=path/to/dir'. For help see https://docs.ultralytics.com/usage/settings
ultralytics: 8.4.214
transformers: 5.23.0
accelerate: 1.15.0
peft: 0.21.3
bert-score: 0.3.13
sentencepiece: 0.2.3
opencv-python: 5.0.0.93
shapely: 2.2.0
pycocotools: 2.0.11
albumentations: 2.0.8
scikit-learn: 1.9.1
pandas: 3.1.1
numpy: 2.4.6
tqdm: 4.70.1
pyyaml: 6.0.3
matplotlib: 3.11.2
pytest: 9.2.0
torch.version.cuda: 13.2
torch.cuda.is_available(): True
GPU: NVIDIA GeForce RTX 5070 Ti
Compute capability: (12, 0)
Compiled CUDA architectures: ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']

FP32: CUDA forward/backward PASS; output=(2, 8, 32, 32); dtype=torch.float32; finite nonzero weight gradients
autocast FP16: CUDA forward/backward PASS; output=(2, 8, 32, 32); dtype=torch.float16; finite nonzero weight gradients
Environment check: PASS

```

pytest 退出碼 0：

```text
WARNING: overwriting environment variables set in the machine
...................                                                      [100%]
19 passed in 10.85s
overwriting variable ['TEMP', 'TMP']


```

另執行 python -m pip check：No broken requirements found.（退出碼 0）。

## WP1 後續環境紀錄

上文為 WP0 當次驗收的歷史輸出。WP1 新增 SAM 2.1／hydra／iopath 等依賴與 bitsandbytes，當前版本以 requirements/environment.yml／requirements/requirements.lock.txt 為準；匯出器保留 SAM 固定 Git 來源。Windows 實際模型驗證、可選 extension 編譯失敗見 [STACK_SMOKE.md](../collaboration/reports/STACK_SMOKE.md)，通用工具與測試約定見 [TOOLS.md](TOOLS.md)，量化推論／LoRA 數字與 HTTPS 下載恢復方式見 [VLM_FEASIBILITY.md](../collaboration/reports/VLM_FEASIBILITY.md)。仍未以另一個乾淨環境重建，未宣稱已驗證 Colab。

WP2 已另外建立**全新 WSL 純 pip venv**，GPU FP32／FP16／原生 NF4 與 pytest 通過；安裝命令、獨立 Python、headless 套件、Linux 鎖檔及 DrvFS capture 限制見 [REPRODUCIBILITY.md](../collaboration/reports/REPRODUCIBILITY.md)。這不等於 Windows conda 從零重建或 Colab 驗證；Windows 環境仍維持原套件組合。
