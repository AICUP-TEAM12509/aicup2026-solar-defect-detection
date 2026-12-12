# VLM 可行性（WP1／WP2／WP3）

**WP3 結論：預設使用官方 Qwen3-VL-4B-Instruct，載入時 NF4、雙圖每圖448、assistant-only稀疏loss；保留2B快速迭代，只有實際CV證明文字品質提升且顯存/時間容許時才換官方8B。** 官方4B與8B均完成224/448/896雙圖LoRA；本配方32px搜尋上限分別2304/1344，下一格2336/1376 OOM。448下官方版比社群預量化版主要多花載入時間，訓練顯存只多約23/16MiB。這些合成實驗不代表任何模型品質；邊界不是正式預設。下方WP1/WP2保留為歷史（舊full-sequence loss、社群量化），最新設定/比較見末尾WP3節。

## WP1 C 歷史驗收

**結論：在本機 Windows 原生可行（限本次 2B、單圖、小解析度 smoke 配置）。** Qwen3-VL-2B-Instruct 以 NF4 真正量化載入，完成圖片推論與 3 個 QLoRA step，exit 0；無 CPU offload、無 OOM。尚未驗證正式影像、根因品質、更大模型／解析度／batch、長時間訓練或 Colab 重建。

## 最終實測數字

2026-11-15，完整權重 4,255,140,312 bytes，核驗官方 SHA256 `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0`。本次載入前 GPU 可用 15,037 MiB；其他工作的占用會變動，沒有停止它們。以下是修正 processor／checkpoint 參數後完整重跑的最終結果。

| 階段／項目 | 數字 |
|---|---|
| 本地 processor＋模型量化載入 | 2.9211 秒，不含下載與前置 SHA256 核驗 |
| 載入 allocated／reserved peak | 1,527.8408／1,566 MiB |
| 量化驗證 | 300 個 Linear4bit；所有參數都在 cuda:0 |
| 輸入 | 自製 224×224 圖，處理後 image_grid_thw=[1,24,24]，144 visual tokens，含文字共 164 tokens |
| 推論（含處理、prefill、decode） | 0.7147 秒；生成 2 tokens，解碼回答 `Red` |
| 推論 allocated／reserved peak | 1,597.2329／1,626 MiB |
| LoRA 可訓練參數 | 802,816 |
| 3 steps loss（紅／藍／綠） | 1.8340832／2.0115001／0.8147678 |
| 3 steps 耗時 | 0.4737／0.3311／0.3032 秒 |
| 3 steps 梯度 L1 sum | 3,604.7727／4,279.8279／4,613.5386 |
| 訓練段總耗時 | 1.2370 秒，含 LoRA 建立／optimizer／資料處理，不含最後存 adapter |
| 訓練 allocated／reserved peak | 2,702.6909／2,770 MiB |
| 反向與更新驗證 | 每個 adapter parameter 都有 finite 梯度；總量非零；與訓練前相比 adapter 權重確實改變 |

第一輪也成功（載入 2.6673 秒、推論 0.7503 秒、訓練 1.2004 秒，顯存峰值及 losses 相同）。第一輪有 processor 舊參數與 reentrant checkpoint 警告；改用 size 與顯式 `use_reentrant=False`、訓練 forward `use_cache=False` 後重跑，這些警告消失。保留的上游 PEFT 呼叫 deprecation 見下方；不為了消除提示去修改第三方套件。

本機完整報告：`D:/aicup-solar/runs/wp1-vlm-nf4/report.json`，第一輪 `report-initial.json`；adapter 在同目錄 `adapter/adapter_model.safetensors`／`adapter_config.json`。權重與 tokenizer 位於 `D:/aicup-solar/weights/qwen3-vl-2b-instruct/`。log：`.codex-logs/wp1-c-vlm-final.log`。這些大檔與 log 都未進 git，關鍵配置／數字保存在本文與腳本。

## 模型與授權

選擇 **Qwen/Qwen3-VL-2B-Instruct**，固定 Hugging Face revision `89644892e4d85e24eaac8bacfd4f463576704203`。[官方模型卡](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/README.md) 的 metadata 明列 `license: apache-2.0`，官方 [Qwen3-VL 程式授權](https://github.com/QwenLM/Qwen3-VL/blob/main/LICENSE) 亦為 Apache-2.0。相較工單的 Qwen2.5-VL-7B，2B 較適合已有其他 GPU 工作的可行性測試；不是宣稱在太陽能板任務比較準。允許比賽使用的判斷依據是模型 Apache-2.0 允許使用／修改／散布，加上 COMPETITION.md 所載允許額外預訓練模型；最終交付仍需附來源與適用授權／通知。不選工單提到有研究用途限制的 3B 版本。

## 環境與精確命令

Windows 原生、RTX 5070 Ti（sm_120、16 GB）、Python 3.11.18、torch 2.15.0+cu132、transformers 5.23.0、accelerate 1.15.0、peft 0.21.3，新增 bitsandbytes 0.50.2。未改系統 CUDA、編譯器、全域 PATH、其他 conda env；未停止其他 GPU 工作。所有模型／快取／adapter／報告放 D 槽。

```powershell
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python -m pip install -c configs/cuda-constraints.txt bitsandbytes==0.50.2
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/smoke_vlm.py --mode nf4
```

採用 [Transformers bitsandbytes](https://huggingface.co/docs/transformers/v5.23.0/en/quantization/bitsandbytes) 的 4-bit NF4＋double quant，BF16 compute、SDPA；顯式 device_map 把整個模型放 cuda:0，不用 auto CPU offload。先在小型 `bitsandbytes.nn.Linear4bit(32,16,compute_dtype=torch.bfloat16,quant_type='nf4').cuda()` 上跑 CUDA forward/backward 成功。Wheel 含 `libbitsandbytes_cuda132.dll`；未設定 BNB_CUDA_VERSION 強制載入不同 runtime。安裝參考 [bitsandbytes 0.50.2 官方支援表](https://huggingface.co/docs/bitsandbytes/v0.50.2/en/installation)，以本機 kernel 實測為準。

## 測量定義與 LoRA 範圍

`smoke_vlm.py` 先建立白底紅方塊 224×224 的自製 PIL 圖，問顏色，greedy 最多輸出 24 token。processor 用 `size={shortest_edge:131072,longest_edge:131072}` 控制像素面積（此 Qwen processor 的 size 語意，不是邊長 131072）；實際 image_grid_thw 由 report 記錄。本地載入不含下載；若不傳 local-model 則 load_includes_network=True。推論 wall time 含 preprocess、prefill 與 decode，以 CUDA synchronize 收尾。各階段 reset allocator peak；allocated/reserved 是本程序 PyTorch allocator 峰值，**不是全卡使用量，也不包含所有 CUDA context 與外部 allocator**。單張首次呼叫不是穩態延遲。

LoRA 依 [PEFT 量化訓練文件](https://huggingface.co/docs/peft/main/en/developer_guides/quantization) 用 prepare_model_for_kbit_training、gradient checkpointing、r=4、alpha=8、dropout=0，只對語言 backbone 的 q_proj/v_proj 加 adapter、凍結視覺 backbone。AdamW lr=1e-4、batch=1，3 張自製紅／藍／綠方塊各 1 step，assistant-only labels，prompt／padding 設 -100。檢查 finite loss、非零 finite 梯度與 adapter 權重改變，最後保存 adapter。loss 在不同樣本間變化不代表收斂，不是正式訓練結果，也沒有做官方資料／評分／根因文字能力驗證。

## 已知警告

小層 probe：`triton not found; flop counting will not work for triton kernels`，以及 `inner dimension (32) is not aligned for fast kernel with blocksize=64, falling back to slower implementation.`；NF4 forward/backward 仍 exit 0。沒有為了 FLOP 統計安裝或修改 Triton。HF 未登入提示只影響下載速率／配額，未讀取任何帳號秘密。

最終模型呼叫仍有上游 PEFT 相容性提示：`gradient_checkpointing_enable is deprecated and will be removed in v6. Use activation_checkpointing_enable instead.` 與 `is_gradient_checkpointing is deprecated ...`。目前鎖定 transformers／peft 版本實測成功，未升級第三方套件去賭未測的組合。第一輪的 `None of the inputs have requires_grad=True. Gradients will be None` 出現在凍結支線的 reentrant checkpoint；當輪已有非零 LoRA 梯度／更新證據，最終改非 reentrant 並加強為每個 adapter 都必須有 finite 梯度後再次成功。

腳本提供 `--mode bf16` 作非量化診斷路徑，**不能當作量化通過證據**；若量化失敗，需另外記錄確切錯誤並實測替代方案，不能只因有程式就稱成功。Windows 量化若成功，工單要求的替代方案條件不成立，無需改動 WSL。

## 下載傳輸問題與替代路徑

原始 Hub 呼叫等候約 3 分鐘，抽樣觀察到 incomplete 檔案 0 bytes；後續看到其在 268,276,622 bytes 停住。沒有 Python traceback 或確定的根因。核對 executable／command line 後停止本次自己的 Python 程序，conda wrapper exit -1（操作中止，**不是模型／量化錯誤**）。單次設 `$env:HF_HUB_DISABLE_XET='1'` 重試，約 2 分鐘 incomplete 仍是 0 bytes，也停止了這次自己的程序；未終止其他 GPU 工作。

獨立 requests HTTPS 抽樣成功（8,388,608 bytes／5.552 秒），因此增加 `download_vlm.py`：從同一官方 revision 下載 metadata，模型 weights 對照官方 HTTP `X-Linked-Etag`（LFS SHA256）核驗，只有 hash 通過才將 `.part` 改名成最終權重。沒有修改已安裝的 Hub／Xet，也不改全域環境變數；這只能證明替代傳輸可用，不能確診原路徑卡住原因。

實際恢復命令：

```powershell
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/download_vlm.py
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/smoke_vlm.py --mode nf4 --local-model D:/aicup-solar/weights/qwen3-vl-2b-instruct
```

本地模型不會再透過 Hub 下載權重，載入時間因此**不含獨立下載時間**。來源 revision／權重 SHA256 記於 D 槽模型目錄的 download-provenance.json。

## 驗證與後續範圍

新增 wheel 已重新匯出 `requirements/environment.yml` 與 `requirements/requirements.lock.txt`，仍固定 torch CUDA 來源與 SAM Git commit。完整 pytest（含 slow）41 passed in 13.42s。最終 closeout 命令都以 exit 0 完成：

```powershell
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python -m pytest -q
# 40 passed, 1 deselected in 9.91s
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/check_env.py
# CUDA FP32／autocast FP16 forward/backward PASS；bitsandbytes 0.50.2 import PASS
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python -m pip check
# No broken requirements found.
```

slow 可用 `python -m pytest -q -m slow` 單獨執行，首次 1 passed in 39.87s；也實際跑過 `python -m pytest -q -m 'slow or not slow'` 全包含測試（上列 41 passed）。adapter_model.safetensors 實際大小 3,227,648 bytes，已確認檔案存在；未另外重載 adapter 做推論。

量化 GPU 小層與完整模型均成功，因此沒有執行 WSL／其他量化替代路徑；`--mode bf16` 沒有跑，不能宣稱已驗證。先前 Hub 下載中止不是量化後端失敗。本次只驗證執行可行性，未評估生成文字是否適用太陽能根因、正式解析度吞吐、長時間穩定性、adapter 重載、完整乾淨環境重建或官方評分。下載路徑恢復方式與 checkpoint／像素面積參數教訓記於本文，未修改全域記憶。

# WP2 B：模型放大與雙圖／解析度量測

以下與 WP1 區別：比較時統一凍結且不量化視覺 encoder；WP1 的 2B 曾把視覺 Linear 一併量化，不能直接把 WP1 顯存數字當本節的同配置比較。所有圖都是程式生成的矩形，第二張是模擬 IR 強度的 RGB 灰階圖；不是實際感測器資料，不代表定位／根因品質。

## 來源與可重建配置

- 官方基礎模型：[4B 模型卡](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)、[8B 模型卡](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)，均明列 Apache-2.0。模型系列選擇沒有加入研究用途限制。
- 實測較大模型採用 Unsloth 發布的 NF4 預量化**權重**：[4B 固定快照](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-bnb-4bit/tree/79cd853d0bc98bb0d67f865123eb49ef8985c2ec)、[8B 固定快照](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-bnb-4bit/tree/10d842936325905934ea24e64325d774693f166e)。兩個模型卡標示 Apache-2.0 並指向對應 Qwen base model。**沒有安裝／使用 Unsloth 訓練引擎**，仍以 Transformers＋PEFT＋bitsandbytes 執行，也不啟用 trust_remote_code。無法宣稱社群量化權重逐值等於自行從最新官方 BF16 revision 轉出的權重；本節比較是可行性，不是隔離所有變因的模型品質實驗。
- [預量化設定](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-bnb-4bit/blob/10d842936325905934ea24e64325d774693f166e/config.json)：NF4、double quant、BF16 compute，視覺 encoder／lm_head 等不量化。模型權重逐檔對照 Hub LFS SHA256 核驗，來源 manifest 在各 D 槽模型目錄 download-provenance.json；固定 revision 統一記於 scripts/vlm_models.py。

起先下載官方 BF16 4B／8B（固定 revision 同樣留在 vlm_models.py），後改為預量化來源以減少傳輸；那些 BF16 下載只取得部分檔案後主動停止，沒有拿來當成功載入證據。NF4 下載也曾同時以 exit -1 中止，沒有 Python traceback，原因無法確診；保留 partial，續傳後再做整檔 hash。下載器現有協作修改的預設限速為 **24 Mbps／程序**（兩個程序分別限制），沒有調高；原始與中止 log 均留在 .codex-logs。

查本機 Transformers 5.23 的 `quantizers/quantizers_utils.should_convert_module` 發現 skip-module 依 prefix／suffix／regex 比對，舊快照的 `visual` 字串不會跳過 `model.visual.*` 子層。benchmark 只在記憶體中補精確 `model.visual` prefix，沒有修改磁碟上的來源 config 或第三方套件；每次載入都 assert 視覺 Linear4bit 數為 0。2B 是官方 BF16 快照載入時量化文字層，確認文字 Linear4bit=196、視覺=0。早先視覺仍量化的探針結果已由最終配置重跑覆蓋，不列入比較表。

## 計時、顯存與邊界定義

`benchmark_vlm.py` 每次獨立程序：本地載入 NF4，全參數 cuda:0，SDPA，先測 1 張與 2 張合成圖各 3 次 greedy generation（max_new_tokens=24），再訓練。載入不含下載；計時含 processor 及 H2D，CUDA synchronize 收尾。每組保留首次時間；表中的 warm 是後兩次平均，不能把單圖第一次初始化和雙圖暖機後時間直接當成模態成本差異。實際 generated_tokens、input_tokens、image_grid_thw 與逐次時間都記於 JSON。PIL 圖已在記憶體中，未包含讀取正式檔案的 I/O。

每張邊長 224／448／896 對應視覺網格 14²／28²／56²，merge 後 49／196／784 visual tokens；雙圖翻倍。processor 設定 min/max 面積為 side²（透過 size 的 shortest_edge/longest_edge 參數），以實際 grid 驗證沒有被默默縮小。

訓練：batch=1，每個例子**同時含兩張圖**，accumulation=2，4 microsteps＝2 optimizer steps，非 reentrant gradient checkpointing，r=4、alpha=8、dropout=0，語言 q_proj/v_proj adapter，AdamW lr=1e-4，assistant-only labels；每個可訓練參數均檢查 finite gradient、總量非零，且 adapter 確實更新。固定 seed=0。假標籤只用 `rectangle`；loss 變化不等於正式任務品質。

載入／推論的未量化視覺權重是 BF16；PEFT prepare_model_for_kbit_training 會將非量化權重（包含凍結 vision、embedding、lm_head）上轉 FP32，adapter 亦以其預設精度訓練，NF4 Linear 的 compute dtype 仍 BF16。本次沒有把 vision 再降回 BF16。這個記憶體代價與 full-vocab loss 一同屬於本次訓練配方，之後可另做數值／品質驗證再最佳化。

為避免 Windows 超出實體 VRAM 借用 shared memory，PyTorch allocator budget 明定為 `min(0.9×total_VRAM, free_VRAM_before_load−512MiB)`，實際每輪數字隨報告保存。顯存是 allocated／reserved allocator peak，包含 resident 模型，不是整卡／CUDA context 完整用量。邊界是**當次可用預算下**的實測，不能稱通用的「16 GB 絕對上限」。

`run_vlm_scale.py` 先量三種解析度，再獨立程序增加雙圖訓練解析度直到 OOM，二分至相差 32px，保存最大成功與最小失敗的精確錯誤；若測到 4096 仍成功只會記已測下界。大解析度邊界搜尋用 --train-only，避免把推論的 KV cache 成本混入訓練。每次 OOM 後結束該程序釋放資源，不改／停止其他 GPU 工作。

命令：

```powershell
# size 可為 2B / 4B-NF4 / 8B-NF4；下載快照均由腳本固定
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/download_vlm.py --size 4B-NF4
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/download_vlm.py --size 8B-NF4
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/benchmark_vlm.py --size 2B --side 224
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/run_vlm_scale.py --size 4B-NF4
& C:/Anaconda/Scripts/conda.exe run --no-capture-output -n aicup-solar python scripts/run_vlm_scale.py --size 8B-NF4
```

2B 也依同樣程序量完三種大小，再用 `run_vlm_scale.py --size 2B --reuse-baselines` 接著搜尋；--reuse-baselines 只適用已知同一份目前 benchmark 程式的現成報告，不能拿來混入舊配置。

較大模型首次推論遇到 `ValueError: Cannot use apply_chat_template because this processor does not have a chat template.`：來源快照使用 chat_template.jinja，原下載器只選 json/txt/md，因此遺漏。下載器已包含 .jinja，補抓同 revision 原檔後重新量測，沒有手寫或猜測 chat template。歷史失敗保存在 `4B-NF4-224-missing-template.json` 和 `.codex-logs/wp2-b-4B-missing-template.log`。

邊界受目前標準 loss 實作影響：Qwen forward 預設對全序列做 lm_head，ForCausalLMLoss 又把 logits 轉 float32；即使 prompt labels=-100，仍會配置全 token×vocab logits。此處未引入 fused／稀疏 logits loss，未宣稱已把 16 GB 效率最佳化到極限；換訓練實作會改變可用解析度。Windows OOM 原文的部分 NVML per-process 數字出現不合理的 `17179869184.00 GiB`，未拿來當顯存測量；完整原文留存，採 allocator 與 mem_get_info 的數字報告。

## 模型比較表（2026-11-16）

單位：秒、MiB。推論是暖機後兩次平均，皆實際生成 2 tokens；train peak 包含 PEFT 準備及4個 microsteps，allocated 值列於下表，reserved／load peak／逐步 losses／完整錯誤見[小型原始證據 JSON](../evidence/wp2-vlm.json)。沒有把中止的下載當成模型失敗。

| 模型／來源 | 每圖邊長 | 載入 s | 單圖／雙圖 warm s | 推論 peak（單／雙）MiB | 雙圖 train peak MiB | microstep 平均 s |
|---|---:|---:|---:|---:|---:|---:|
| 2B 官方載入時 NF4 | 224 | 2.7697 | 0.1029／0.1014 | 2134.5／2145.2 | 4027.9 | 0.3337 |
| 2B 官方載入時 NF4 | 448 | 2.6390 | 0.1066／0.1140 | 2166.6／2208.4 | 4280.3 | 0.3970 |
| 2B 官方載入時 NF4 | 896 | 2.5915 | 0.1575／0.2600 | 2291.6／2460.5 | 6630.6 | 1.0311 |
| 4B Unsloth NF4 權重 | 224 | 2.6367 | 0.1236／0.1260 | 3422.6／3435.1 | 5599.7 | 0.4134 |
| 4B Unsloth NF4 權重 | 448 | 2.6109 | 0.1277／0.1560 | 3462.9／3517.2 | 5770.1 | 0.4785 |
| 4B Unsloth NF4 權重 | 896 | 2.8583 | 0.2348／0.3898 | 3640.5／3836.6 | 8282.2 | 2.2271 |
| 8B Unsloth NF4 權重 | 224 | 4.7184 | 0.1255／0.1352 | 6949.0／7059.4 | 11565.9 | 0.4361 |
| 8B Unsloth NF4 權重 | 448 | 4.2937 | 0.1620／0.2160 | 7093.3／7156.3 | 11567.5 | 0.6478 |
| 8B Unsloth NF4 權重 | 896 | 4.3349 | 0.3309／0.5813 | 7283.3／7525.8 | OOM microstep 1 | — |

8B 224／448 的 train peak 接近，是準備階段的 FP32 上轉占峰值，不是宣稱影像解析度沒有成本。4B／8B 權重在磁碟已預量化，2B 是載入時量化，因此載入時間也不是純模型參數數量比較。量測只有少量重複，受同機負載與 kernel 初啟影響，不能把小幅差距解讀成確定優劣。

## 已測雙圖訓練邊界

以下邊長**每張圖**相同，batch1／accum2／4 microsteps 設定不變；最大成功只證明這些 step，未跑長時間穩定性。邊界各輪載入前 free=15,037 MiB，allocator budget=14,525 MiB。

| 模型 | 最大成功邊長 | 最小失敗邊長 | 成功 allocated／reserved MiB | 失敗階段 |
|---|---:|---:|---:|---|
| 2B | 1600 | 1632 | 13485.7／14458 | microstep 1 |
| 4B | 1376 | 1408 | 12827.6／14378 | microstep 1 |
| 8B | 768 | 800 | 13178.0／13730 | microstep 3 |

確切 OOM 摘錄（完整原文與 traceback 在 evidence JSON，沒有將不合理 NVML process 數字當真）：

```text
2B 1632: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.96 GiB. GPU 0 has a total capacity of 15.92 GiB of which 2.59 GiB is free.
4B 1408: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.21 GiB. GPU 0 has a total capacity of 15.92 GiB of which 1.67 GiB is free.
8B 800: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 740.00 MiB. GPU 0 has a total capacity of 15.92 GiB of which 459.66 MiB is free.
8B 896: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 924.00 MiB. GPU 0 has a total capacity of 15.92 GiB of which 267.02 MiB is free.
```

8B 800 在第一個 optimizer step 後才 OOM，說明只跑一次 forward/backward 會高估可用上限。不可把邊界值當正式預設；建議 4B448、8B448 保留更多影像長寬比、較長答案、其他 GPU 使用者與 optimizer 暫存的餘裕。

## N 張影像的排程算式

令 L=上表載入時間，W=所選初始化暖機成本，I=讀檔／其他 pipeline 成本；則單圖 N 張 `T≈L+W+N×t_single+I`。若 N 是 RGB＋IR **影像對的數量**，`T≈L+W+N×t_dual+I`；若 N 指實際檔案數且兩張組一對，paired 項改 `ceil(N/2)×t_dual`（最後單張需另依真實資料處理）。

每圖448、一次處理一對時：2B 約 `2.6390+W+0.1140N+I` 秒；4B 約 `2.6109+W+0.1560N+I` 秒；8B 約 `4.2937+W+0.2160N+I` 秒。單圖448分別用 0.1066／0.1277／0.1620 秒乘 N。可用 JSON 的逐次 call_seconds 重現暖機流程；表內雙圖首次呼叫已在單圖組之後，不能冒稱是完全冷啟動。

這些都是短短2個輸出 token，正式根因文字通常需另測輸出長度，不能依此直接承諾官方測試集工時；這裡也沒有假設官方文字語言或測試影像數。拿到資料後先以實際輸入／答案長度重新量 t，再帶入 N。

原始結果在 D:/aicup-solar/runs/wp2-vlm；小 JSON 已由 summarize_vlm_scale.py 保存進 git。未使用 Unsloth 引擎、未下載官方競賽資料、未改第三方套件；量化來源、template 遺漏與 loss 記憶體代價等教訓已記於本文。

## WP3 更新（2026-11-16 本機實測）

正式文字入口改用官方BF16權重於載入時做NF4 double quant/BF16 compute，固定來源/版本記在src/aicup_solar/model_registry.py；vision encoder不量化，lm_head不量化。官方模型授權為Apache-2.0：[4B固定版本](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/ebb281ec70b05090aa6165b016eac8ec08e71b17/README.md)、[8B固定版本](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/README.md)。量化設定依[Transformers bitsandbytes官方文件](https://huggingface.co/docs/transformers/quantization/bitsandbytes)。查詢日期2026-11-16。社群NF4只留作同設定比較，正式train_text/predict_text拒絕其預量化config。

新增稀疏loss：只選有標註的下一token預測位置再做lm_head與FP32 cross entropy，仍用全batch有效token平均；跳過prompt/影像token的全詞表logits。CPU float32/float64測試的loss與hidden/head梯度都與標準CE一致（loss atol/rtol 1e-6、梯度rtol1e-5/atol1e-7）。真實官方2B、雙圖224的標準與稀疏loss亦通過1e-5容差比較，原始結果在runs/wp3-vlm/2B-224-full.json。這個改動不減少backbone/vision/activation或optimizer的成本。

已實跑內部格式文字分支：訓練折描述代表句基線，以及官方2B的成對裁切LoRA（batch1、累積2、2個optimizer step、r4/alpha8、文字q/v、非reentrant checkpoint）。2B訓練1.70399秒、峰值3563.83MiB，adapter確實改變；3個驗證裁切推論6.15508秒，max_new_tokens48。基線placeholder文字分數1、VLM為0；定位使用GT裁切所以placeholder定位1，這不是分割/根因品質。另已將分割實際預測接代表句→評分，4張驗證的placeholder分數為0。

4B/8B官方權重已在24Mbps上限下續傳完成、逐shard核驗官方LFS SHA256。測量入口：`python scripts/run_vlm_scale.py --size 4B --sparse-loss`（8B同理）；同設定社群對照以4B-NF4/8B-NF4指定。新結果獨立存在runs/wp3-vlm，不覆寫WP2。官方與社群均測224/448/896，之後依32px搜尋；每配置獨立程序、相同4microsteps/2optimizer steps與physical allocator budget。完整原始JSON見collaboration/evidence/wp3-vlm.json，可用`python scripts/summarize_vlm_scale.py --experiment wp3`重建表格。

| Model | Side/image | Load s | Warm 1img / 2img s | Inference peaks MiB (1/2img) | Training peak MiB | Mean microstep s |
|---|---:|---:|---:|---:|---:|---:|
| 4B-Instruct | 224 | 6.7326 | 0.1213/0.1198 | 3447.1/3459.8 | 5623.1 | 0.4440 |
| 4B-Instruct | 448 | 4.8372 | 0.1249/0.1572 | 3487.4/3541.6 | 5623.1 | 0.4550 |
| 4B-Instruct | 896 | 4.8145 | 0.2259/0.3843 | 3667.1/3858.9 | 6015.2 | 1.5746 |
| 4B-Instruct-bnb-4bit | 224 | 4.1074 | 0.1311/0.1497 | 3422.6/3435.1 | 5599.7 | 0.4564 |
| 4B-Instruct-bnb-4bit | 448 | 2.7508 | 0.1319/0.1602 | 3462.9/3517.2 | 5599.7 | 0.4748 |
| 4B-Instruct-bnb-4bit | 896 | 2.8077 | 0.2347/0.3905 | 3640.5/3836.6 | 5991.6 | 1.5789 |
| 8B-Instruct | 224 | 14.0711 | 0.1274/0.1388 | 6963.4/7073.7 | 11579.9 | 0.4743 |
| 8B-Instruct | 448 | 8.6075 | 0.1627/0.2186 | 7108.8/7171.3 | 11579.9 | 0.6221 |
| 8B-Instruct | 896 | 10.5068 | 0.3325/0.5856 | 7298.0/7540.4 | 11998.0 | 2.2799 |
| 8B-Instruct-bnb-4bit | 224 | 5.7733 | 0.1472/0.1455 | 6949.0/7059.4 | 11563.3 | 0.5174 |
| 8B-Instruct-bnb-4bit | 448 | 5.0912 | 0.1730/0.2164 | 7093.3/7156.3 | 11564.3 | 0.6151 |
| 8B-Instruct-bnb-4bit | 896 | 4.3314 | 0.3346/0.5787 | 7283.3/7525.8 | 11983.2 | 2.2750 |


表中load不含下載/SHA核驗；inference是3次呼叫後兩次平均（含processor/prefill/decode），本題只生成2 tokens、max_new_tokens24。train peak是allocated，不是整機顯存，也不等於reserved；microstep均值含資料處理、梯度檢查及每兩步一次AdamW。詳見JSON的load_peak/training_peak allocated/reserved、call_seconds、image_grid_thw。未用CPU offload，vision Linear4bit=0；量測時allocator budget為14525MiB（14.18GiB），保留物理顯存餘裕，沒有宣稱最佳化後整張16GB的數學上限。

| 來源 | 舊標準loss雙圖PASS/OOM | 新稀疏loss雙圖PASS/OOM（每張side） |
|---|---:|---:|
| 官方4B載入時NF4 | 未測 | 2304 / 2336 |
| 社群4B預量化NF4 | 1376 / 1408 | 2240 / 2272 |
| 官方8B載入時NF4 | 未測 | 1344 / 1376 |
| 社群8B預量化NF4 | 768 / 800 | 1312 / 1344 |

所有PASS都跑完4microsteps/2optimizer steps並檢查finite梯度與adapter改變；不能只用第一個forward估上限。新社群4B的2272是在microstep4失敗。官方4B2336在microstep1失敗：`torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 398.00 MiB. GPU 0 has a total capacity of 15.92 GiB of which 0 bytes is free.`；官方8B1376在microstep2失敗：`torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 176.00 MiB. GPU 0 has a total capacity of 15.92 GiB of which 0 bytes is free.`。完整traceback保存在evidence，包含Windows NVML已知不合理的process數字，沒有將它當真。稀疏loss已移除prompt全詞表logits成本，邊界會轉由backbone/vision/activation、optimizer與碎片化決定。

448時官方對社群：4B載入+2.0864秒（1.76倍），load peak+24.36MiB、train peak+23.36MiB；8B載入+3.5163秒（1.69倍），load peak+14.34MiB、train peak+15.56MiB。暖機後推論差異很小；這是單次順序實驗，含磁碟cache/初始化波動，不能解讀成社群版一定較快或品質相同。官方與社群量化的初始loss也略異，沒有假設其量化數值完全一致。

短答案排程（N=影像對數）：官方4B448 `T≈4.8372+W+0.1572N+I`秒，官方8B448 `T≈8.6075+W+0.2186N+I`秒；單圖分別0.1249/0.1627秒乘N。實際文字分支是**逐實例裁切**，若第i張有K_i個實例，需估`T≈L+Σ_i Σ_j t(crop_ij, answer_length)+I`。不可把2-token的t_dual當根因長文每張成本；長文/不同框長寬比/較多實例與其他GPU占用需要重測。成對crop smoke的實際耗時與source另保存在collaboration/evidence/wp3-pipeline.json。

內部配對crop的完整分支smoke（12張合成→切分→LoRA四microsteps→3個val實例描述→placeholder評分；max_new_tokens48）：

| 官方來源 | LoRA訓練秒 | train allocated MiB | 3個實例描述秒 | 全流程秒（含隔離程序/載入/存檔） |
|---|---:|---:|---:|---:|
| 2B | 1.7590 | 3563.8 | 6.0338 | 31.2997 |
| 4B | 1.9609 | 5074.9 | 7.9045 | 36.9669 |
| 8B | 2.1374 | 10683.6 | 8.1407 | 44.9263 |

這裡用真實合成描述與不同長寬比crop，與上方正方形shape-query benchmark不是同一輸入。三個模型adapter均改變、所有描述非空；placeholder文字分數均0（定位用GT實例所以1），只證明格式/裁切/訓練/生成/計分接線。2B本次三段輸出為48/48/39 tokens，已顯示長文成本遠高於2-token基準。8B的逐次tokens與秒數也在pipeline evidence；4B較早一次沒有保存逐次token統計，只有整段描述耗時，不補猜。
