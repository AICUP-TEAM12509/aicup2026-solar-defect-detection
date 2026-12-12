# WP2 C：Linux／Colab 重現

**結論：本機 WSL 的全新獨立 Python＋venv 安裝成功，pip check、GPU FP32／FP16 forward/backward 與全部預設 pytest 均通過；另測原生 NF4 CUDA forward/backward 成功。Colab 與完整 YOLO／VLM 在 Linux 上的訓練／推論尚未測。** 不把 WSL Running 或 nvidia-smi 可見當成 PyTorch GPU 通過。

## 實際驗收（2026-11-16）

新環境 `/mnt/d/aicup-solar/venvs/linux-wp2-20261116`，base_prefix 是本次 D 槽獨立 CPython，沒有 system-site-packages／user-site，也沒有借用既有 conda。完整套件版本見 requirements/requirements-linux.lock.txt；[小型機器驗收 JSON](../evidence/wp2-linux.json) 保留 prefix、平台、後端版本與測試數字。

| 項目 | 實際結果 |
|---|---|
| 平台 | WSL2 Linux 5.15.167.4、x86-64、glibc 2.35，Ubuntu-22.04-Recovered |
| Python | 3.11.18（原系統 3.10.12 保留） |
| torch／torchvision／CUDA runtime | 2.15.0+cu132／0.29.2+cu132／13.2 |
| GPU／driver／cuDNN | RTX 5070 Ti sm_120／596.49／92600 |
| headless Ultralytics／OpenCV wheel | 8.4.214／5.0.0.93；cv2.__version__=5.0.0，沒有同時安裝 GUI distributions |
| Shapely／GEOS | 2.2.0／3.14.1 |
| check_env.py | FP32 與 autocast FP16 CUDA forward/backward PASS，有限且非零 weight gradients；exit 0 |
| check_nf4.py | bitsandbytes 0.50.2，64→32 Linear4bit、BF16、shape=(2,32)，CUDA forward/backward 及 input gradient PASS；exit 0 |
| pytest -q | **45 passed、1 deselected in 91.87s**；exit 0 |
| pip check | No broken requirements found.；exit 0 |
| Windows 相容性回歸 | 相同預設 pytest **45 passed、1 deselected in 14.84s**；GPU check 仍成功 |

第一輪已從零建立並安裝這個 venv；遇下述 capture 問題後，使用 marker＋AICUP_RESUME=1 重跑 setup，以 requirements/requirements-linux.lock.txt 確認所有固定版本、重新跑檢查，整條命令最終 exit 0。這是修復後續跑驗收，**沒有另建第二個乾淨 venv 重建一次**。Linux slow BERTScore 測試沒有執行，可用 `python -m pytest -q -m slow` 額外執行（會下載模型到 D 槽）。

本機完整 log：`.codex-logs/wp2-c-linux-setup.log`（首次）、`wp2-c-linux-final.log`（最終）、`wp2-c-fulltrace.log`（診斷）、`wp2-c-native.log`（NF4／平台）；大檔不進 git。SAM extension 為明確跳過（sam2._C 不存在），不是驗證通過。

## 本機 pytest FD capture 相容性修復

首次 Linux pytest：`1 failed, 36 passed, 1 deselected, 17 errors in 92.37s`。完整 traceback 定位到 `_pytest/capture.py:600` 的 `self.tmpfile.truncate()`，不是 ledger JSONL 寫入／鎖。只跑 env＋ledger 也重現；直接執行同一 ledger 測試（包含8筆並行 append）則通過。

獨立最小重現：在本機 /mnt/d 的 TemporaryFile 中寫入、seek/read、seek(0)、truncate，**不需要 ledger 或 Git** 就得到：

```text
truncate FAILURE native_writer False FileNotFoundError(2, 'No such file or directory')
truncate FAILURE native_writer True FileNotFoundError(2, 'No such file or directory')
```

這是此 WSL／DrvFS／Python 組合對未命名暫存檔操作的相容性限制。前面的無輸出測試沒觸發 capture truncate，ledger 的輸出首次觸發後再造成後續 setup／teardown 連鎖錯誤；不能把它解讀成每個後續模組都壞了。失敗原文與最小重現保留在本機 log。

採用 [pytest 官方 sys capture](https://docs.pytest.org/en/stable/how-to/capture-stdout-stderr.html) 作為 pyproject.toml（原 pytest.ini） 的跨平台預設：`--capture=sys`，不改第三方套件、不 monkeypatch tempfile、不刪測試、不忽略 assertion。Python stdout/stderr 仍捕獲；子程序的原生 FD 輸出直接留在 command log。這是支援的 capture backend 選擇，**沒有修好主機的 DrvFS 行為**；在原生 Linux/ext4 可額外用 `--capture=fd` 驗證後再決定是否調整預設。套用後完整 Linux／Windows suite 都通過。

## 安裝規格與邊界

純 pip＋venv、Linux x86-64、CPython 3.11，沒有 conda、sudo、apt 或系統 CUDA 安裝步驟。主要版本沿用 Windows：torch 2.15.0+cu132、torchvision 0.29.2+cu132、transformers 5.23.0、peft 0.21.3、bitsandbytes 0.50.2 等；`requirements/requirements-linux.txt` 是跨平台需求規格，安裝成功後另外保存 Linux 實際完整 freeze 為 requirements/requirements-linux.lock.txt。預設優先使用完整 lock。

[官方 CUDA wheel index](https://download.pytorch.org/whl/cu132/torch/) 提供 CPython 3.11 manylinux x86-64 wheel；[PyTorch 官方安裝頁](https://pytorch.org/get-started/locally/) 當次要求 Python 3.11 以上。選 cu132 與本機驅動能力對齊；NVIDIA runtime／cuDNN／cuda-toolkit **pip wheel** 只安裝到新 venv，不是系統 Toolkit，不更動 WSL／Windows 驅動。

Linux 使用 [Ultralytics 官方 headless 變體](https://github.com/ultralytics/ultralytics/blob/v8.4.214/docs/en/quickstart.md#install-ultralytics) `ultralytics-opencv-headless==8.4.214`，同一個 ultralytics API，搭配唯一的 opencv-python-headless==5.0.0.93，避免為 GUI 安裝 libGL，也避免 Windows 環境現有兩個 OpenCV wheel 的 namespace 重疊。`check_env.py` 接受官方 headless distribution 別名，仍檢查實際 dependency 位於本 venv，沒有容許 user-site 混入。

SAM 固定 Git commit，安裝前先裝 CUDA torch、setuptools／wheel，SAM2_BUILD_CUDA=0＋--no-build-isolation 明確跳過可選 extension；不要求更動系統編譯器或 CUDA Toolkit。這不等於 SAM 可選 CUDA 後處理通過。

## 若主機只有舊 Python

本機 WSL 系統只有 `/usr/bin/python3` 3.10.12。沒有升級系統 Python，也沒借用其他專案／conda env，而是在 D 槽放獨立 CPython 3.11.18（[Astral python-build-standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20261110)，也是 [uv 管理 CPython 的來源](https://docs.astral.sh/uv/concepts/python-versions/#managed-python-distributions)）。此步驟不需要安裝 uv；若主機已有 Python 3.11＋venv 可略過。

固定 artifact：`cpython-3.11.18+20261110-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz`，30,783,322 bytes，GitHub release digest／本地 SHA256 均為 `3288c54cea3db350052019b3f8b558dd8a3da8afa6fda573f5fd2bcb37635b4a`。bootstrap script 驗證 hash、拒絕覆蓋既有目錄，僅解壓到指定 data root；下載上限 3,000,000 bytes/s。

## 可重建命令（純 Linux shell）

在 repo 根目錄：

```bash
export AICUP_DATA_ROOT=/mnt/d/aicup-solar  # 本機 WSL；其他主機改成自己的資料盤
bash scripts/bootstrap_linux_python.sh  # 已有合適 Python 3.11 時略過
export PYTHON_BIN="$AICUP_DATA_ROOT/python/cpython-3.11.18-20261110/bin/python3.11"
export AICUP_VENV_DIR="$AICUP_DATA_ROOT/venvs/linux-wp2-20261116"
bash scripts/setup_linux.sh
source "$AICUP_VENV_DIR/activate-project.sh"
python scripts/check_env.py
python -m pytest -q
```

若用主機既有 Python 3.11，設定 `PYTHON_BIN=/path/to/python3.11`，仍建立**全新 venv**。bootstrap 與 setup 不會覆蓋既有 Python／venv。只有帶明確 `AICUP_RESUME=1` 且存在本次 `.aicup-solar-wp2-owned` marker 的 venv 才允許安裝續跑，避免碰到其他專案。重建驗證請用不同的新 venv 路徑；resume 不是第二次乾淨重建。

所有模型／venv／快取／暫存／freeze 在 data root。Linux 快取用 cache/linux 下的 pip、huggingface、torch、ultralytics、matplotlib、CUDA／Triton／kernel／Inductor，與 Windows 設定分開；TMPDIR 指向 tmp/linux，PYTHONNOUSERSITE=1、MPLBACKEND=Agg。啟用 venv 本身不會自動匯出這些變數，所以後續用 activate-project.sh（同時指定本 repo 的 src 路徑）。模型 smoke 額外傳 `--root "$AICUP_DATA_ROOT"`；不要在 Linux 使用 Windows 的 `D:/...` 預設路徑。Windows／Linux run JSON 中的絕對影像路徑不能互用，需在該 OS 重新生成或為每個 OS 設獨立 run root。

PowerShell 實際呼叫形式（把變數直接交給 Linux env，避免原生 Windows→bash 巢狀引號展開）：

```powershell
wsl -d Ubuntu-22.04-Recovered -- env AICUP_DATA_ROOT=/mnt/d/aicup-solar bash --noprofile --norc /mnt/c/Users/李尼克/Desktop/testapp/aicup-solar/scripts/bootstrap_linux_python.sh
wsl -d Ubuntu-22.04-Recovered -- env AICUP_DATA_ROOT=/mnt/d/aicup-solar AICUP_VENV_DIR=/mnt/d/aicup-solar/venvs/linux-wp2-20261116 PYTHON_BIN=/mnt/d/aicup-solar/python/cpython-3.11.18-20261110/bin/python3.11 bash --noprofile --norc /mnt/c/Users/李尼克/Desktop/testapp/aicup-solar/scripts/setup_linux.sh
```

首次試過內嵌 bash 變數的 native command，變數在跨 shell 引號處理中丟失，得到 `mkdir: cannot create directory ‘’: No such file or directory`，沒有建立目標 Python。改用版本控管 .sh＋env 直接參數後 bootstrap 成功。`.gitattributes` 固定 .sh 為 LF，避免 Windows checkout 把 Linux script 改成 CRLF。

## 跨 Windows／Linux 的差異與固定方式

| 因素 | 固定／記錄方式 |
|---|---|
| Python／wheel／編譯器 | 固定 Python 3.11 patch、需求檔與完整 OS lock；相同版本的 Windows／Linux wheel 仍是不同 binary，記錄 OS、GPU、driver、libc 與 lock |
| CUDA runtime／cuDNN／GPU | 明確 CUDA index 與 torch suffix，記錄 torch.version.cuda、cudnn.version、sm_120 真實 kernel 結果；nvidia-smi CUDA 只代表驅動能力 |
| 非決定性 kernel／精度 | 固定 BF16／FP16／FP32、TF32、SDPA backend、checkpoint／AMP 設定。若要求嚴格決定性，CUDA 初始化前設 CUBLAS_WORKSPACE_CONFIG=:4096:8，再用 torch.use_deterministic_algorithms(True)、cudnn.benchmark=False、cudnn.deterministic=True；不支援時讓它報錯，不能掩飾或自動切 CPU。嚴格模式可能改變耗時／顯存，需重測 |
| RNG | 同時固定 Python random、NumPy generator、torch.manual_seed／CUDA seed，固定 dataloader worker_init_fn／generator、shuffle、Ultralytics seed。PYTHONHASHSEED 在程序啟動前設定；僅設 torch seed 不涵蓋所有來源 |
| Windows spawn／Linux fork | Windows entrypoint 保留 main guard；固定 workers 與抽樣種子，不把不同 multiprocessing 預設當同一隨機流 |
| 檔案排序／大小寫 | 不依賴 glob／檔案系統順序，明確 sorted；Linux 大小寫敏感。資料 adapter 之後依官方 ID 建對應，不靠遍歷位置猜配對 |
| 路徑／文字／hash | pathlib、明確 data root、UTF-8／LF；演算法配置盡量與機器絕對路徑分開。ledger 雜湊的是實際 bytes，換行不同本來就會得到不同 SHA，不能背後正規化後冒稱同一檔 |
| 幾何／影像處理 | 固定 OpenCV／Shapely／GEOS 版本與像素中心定義；有洞／自交修復的測試在各 OS 跑。模型浮點結果用合理容差及相同本機評分流程比較，不保證跨 OS bitwise 相同 |
| 共用磁碟／紀錄 | Linux 與 Windows 可以讀同一份不可變權重，但 run report 使用 OS 各自路徑；不假設跨 OS 的 portalocker／DrvFS 鎖互通，同一 ledger 避免兩個 OS 同時寫，或分開紀錄再彙整 |

以上是重現策略，沒有宣稱已測跨 OS 模型輸出逐值等價。官方資料、evaluation kit、完整訓練／推論 entrypoint 還沒取得／建立，仍需在正式交付前以官方環境跑完整重建與產物檢查。

已修正 smoke_yolo.py 單圖選取：原先直接 next(glob) 依賴檔案系統列舉順序，改為 sorted 後選第一張，避免不同 OS 測到不同 smoke 影像。現有 coco8 val 排序後仍選 000000000036.jpg，與 WP1 實測影像相同；沒有改動競賽資料。

## Colab gate

這份 pip 安裝不依賴 conda，但**沒有啟動 Colab 帳號／runtime 實測**。在 Colab 要先確認 Linux x86-64、可用 GPU、Python 3.11 與驅動能承載 cu132；data root 可選 /content 下的新資料夾。若指定環境驅動較舊，必須依 PyTorch 官方 matrix 選相容 wheel、另建 lock 並重跑檢查，不可只把 index 換字串就稱重現成功，也不自行升級主機驅動。

本次獨立 Python、headless namespace、LF script、跨 shell 引號及跨平台數值／路徑教訓記於本文；沒有修改全域記憶。

## WP3：Colab 相容配置（2026-11-16 查詢；WSL 已實測，Colab 尚未實測）

不能把「Colab預設」當成固定環境。官方[backend-info README](https://github.com/googlecolab/backend-info)明示提交清單不一定等於即時production；[runtime版本FAQ](https://research.google.com/colaboratory/runtime-version-faq.html)提供固定過去版本、並說明過去版本通常保留一年。[GPU資源FAQ](https://research.google.com/colaboratory/faq.html)也說GPU型號/資源會變動。這次沒有登入或配置真實Colab VM，不能聲稱已觀察到其即時預設或實際driver。

查詢以API取得最新commit `55454a94001efbd73beefec3200bc493b5f5f6bb`（2026-11-12T19:42:29Z），固定網址避免搜尋cache舊表：

| 項目 | 最新官方GPU提交清單 | 可固定的2026.10 FAQ | 本專案替代配置 |
|---|---|---|---|
| OS | Ubuntu24.04.4 | Ubuntu24.04.5 | 本機WSL22.04，未模擬24.04 |
| Python | 3.13.16 | 3.13.18 | 3.13.18（同minor，非最新GPU清單的同patch） |
| torch | 2.14.1+cu130 | 2.11.0（FAQ未列CUDA suffix） | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 | FAQ未列 | 0.29.1+cu130 |
| CUDA toolkit | 13.0.3.0（pip），apt13.0.3 | FAQ未列 | pip cu130 runtime，不安裝系統toolkit |
| 主機GPU driver | 公開清單無即時主機driver | 未列 | WSL共用本機driver；與Colab不同 |

來源：[GPU OS/Python](https://github.com/googlecolab/backend-info/blob/55454a94001efbd73beefec3200bc493b5f5f6bb/os-info-gpu.txt)、[GPU pip清單](https://github.com/googlecolab/backend-info/blob/55454a94001efbd73beefec3200bc493b5f5f6bb/pip-freeze.gpu.txt)、[GPU apt清單](https://github.com/googlecolab/backend-info/blob/55454a94001efbd73beefec3200bc493b5f5f6bb/apt-list-gpu.txt)。精簡原始版本資料存於collaboration/evidence/wp3-colab-source.json。清單裡`cuda-compat-13-0=580.126.20`是container compatibility package，不是可用VM的實際主機driver；`nvidia-smi`顯示的CUDA版本也是driver能力上限，不能等同torch.version.cuda或nvcc。

依[NVIDIA官方相容性表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)，CUDA13.x minor compatibility需580以上driver，仍有新功能/PTX限制，因此最終需用真正CUDA kernel及NF4 smoke驗證，不能只比版本字串。本機596.49可測cu130；未取得Colab當下driver/型號，不保證任一分配VM都能執行BF16 NF4或正式8B配置。

原Python3.11/cu132鎖檔不直接拿來套Python3.13。`requirements/requirements-colab.txt`為相容種子：保留專案套件版本，改用官方GPU清單的torch2.14.1/vision0.29.1/cu130；完整替代鎖檔由新venv成功安裝後freeze。`setup_linux.sh`預設linux profile仍為3.11/cu132；明確指定AICUP_PROFILE=colab才用3.13/cu130與獨立ownership marker，拒絕借用原venv。兩個profile皆純pip、headless OpenCV、SAM optional extension關閉。

```bash
export AICUP_PROFILE=colab AICUP_DATA_ROOT=/mnt/d/aicup-solar
export PYTHON_BIN=/mnt/d/aicup-solar/python/cpython-3.13.18-20261110/bin/python3.13
export AICUP_VENV_DIR=/mnt/d/aicup-solar/venvs/your-new-colab-profile
bash scripts/setup_linux.sh
source "$AICUP_VENV_DIR/activate-project.sh"
python scripts/inspect_runtime.py --output "$AICUP_DATA_ROOT/logs/runtime.json"
python scripts/check_nf4.py
```

本機新增的standalone CPython來源：[Astral python-build-standalone 20261110](https://github.com/astral-sh/python-build-standalone/releases/tag/20261110)，檔名cpython-3.13.18+20261110-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz，35,596,130bytes，SHA256 `f2d2199eb25880e07863b391cf7124e7ffa1338b0d65600dfcec117c4223a7fb`（比對release asset digest）。只解壓至D對應的task-owned python前綴，未改WSL系統Python、原3.11venv、apt、driver或其他專案。

`notebooks/colab_setup.ipynb`為安裝與smoke草稿：先準備checkout並選Python3.13/GPU，列印kernel實際版本/driver，建立隔離venv，腳本做pip check/check_env/普通pytest，再記錄venv實際版本與小型BF16 NF4 forward/backward。沒有競賽資料、模型下載、正式訓練或提交。Colab雲端尚未實測；notebook的WSL執行紀錄會另列，不能冒稱Colab驗收。

WP3最終驗證結果：

| 環境 | 一般pytest | check_env | 額外GPU驗證 |
|---|---|---|---|
| Windows3.11/cu132 | 61 passed、3 deselected，14.46秒 | PASS（FP32/FP16真kernel） | C/D指定整合3 passed、44.11秒；官方2B/4B/8B成對LoRA均成功 |
| 原WSL3.11/cu132 | 61 passed、3 deselected，109.54秒 | PASS | 本輪未重跑此profile的完整VLM/seg整合 |
| 新WSL3.13.18/cu130 | 61 passed、3 deselected，最終94.10秒 | PASS（FP32/FP16真kernel） | BF16 NF4 forward/backward PASS；seg+官方2B文字整合3 passed、564.67秒 |

新venv首次安裝後的兩次一般pytest為91.14/89.28秒；精確執行notebook三個code cells（plain Python exec、非Jupyter kernel）時完整鎖檔安裝與pytest61項亦通過87.25秒，最後runtime inspector與NF4也成功。`requirements/requirements-colab.lock.txt`與notebook執行後的pip freeze逐字比較一致（除第一行index option）；pip check無破損需求。最新RGB PNG色序斷言加入後，再重跑Windows與新WSL的一般套件，結果如表。一般pytest依既有設定排除3個slow；本輪另實跑seg與VLM slow，既有BERTScore slow未重跑，不能把表中數字說成含所有slow標記。

新WSL中合成4ch分割訓練61.5757秒；成對crop2B文字流程470.3282秒（含隔離程序/載入/存檔），其中訓練3.3942秒、3個描述推論5.8827秒、兩次模型載入186.6386/131.7388秒。DrvFS上的import/載入耗時很高；這些是WSL數字，不是Colab效能，也不能與Windows暖機shape query混比。詳見collaboration/evidence/wp3-colab-pipeline.json及wp3-colab-wsl-runtime.json。實際新環境driver596.49、RTX5070Ti、native BF16=true；沒有測T4/A100/其他雲端driver，也未在新profile重跑4B/8B邊界或SAM2完整模型推論。

修復過的執行問題：早期WSL驗證helper末行CRLF讓pytest報`unrecognized arguments: -`（不是測試失敗）；改成LF後全部通過。最初seg測試把keyword-only seed作為位置參數，曾報`TypeError: grouped_folds() takes from 1 to 2 positional arguments but 3 were given`，已修正入口並實跑。安裝新profile沒有遇到相依衝突或kernel失敗。

尚未關閉的驗收範圍：真實Colab或主辦機器的Python patch/OS/glibc/driver/GPU/VRAM及BF16支援；正式長文/長寬比/實例數的顯存與耗時；正式資料與官方evaluation/submission adapter。不可由本機PASS宣稱主辦重跑一定成功。主辦環境可用時，以inspect_runtime保存實況，再跑notebook smoke與相同合成pipeline，最後才驗正式產物。這些差異與版本化、亂數、排序/路徑及非決定性限制沿用上文的固定策略；跨torch/driver/硬體不承諾bitwise一致。
