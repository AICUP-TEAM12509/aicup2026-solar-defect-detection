# WP3：內部流程骨架

WP6更新：框架契約與變異測試見`AUDIT.md`；規模與資源數字見`REHEARSAL.md`。`npy:<本機路徑>`是我們明訂的延遲來源（不是官方格式），所有主要入口共用resolver；其他URI仍需adapter。可用`python scripts/rehearse.py --root D:/aicup-solar/runs/<new-dir>`跑合成300張完整演練。官方RGB/IR不保證對齊，現有4ch及成對crop只保留為已配準資料的工具，不是正式主線；後續待官方資料/kit再改adapter。

Native train/infer現在共用固定square/fill，native `rect/multi_scale/cache/bgr`與train_seg optimizer resume明確拒絕（CV仍可跳過完成折）；adapter重載套相同FP32非量化參數政策，顯存與舊BF16推論比較須重新量。OOF/nested狀態指紋包含npy:實際檔案SHA，改同路徑內容也拒絕舊快取。

這是我們自己的版本化格式與流程，不是官方資料／類別／評分格式。所有 synthetic 資料、假類別與數字只用來驗證接線。

## 內部格式

`schema.Sample`：sample_id、可空 group_id、具名 images、size=(height,width)、instances、synthetic、JSON-compatible metadata。影像可以是 HxW／HxWxC boolean／實數陣列，或 `ImageSource(uri,shape,dtype)`；URI 是 opaque 字串，不在 schema 裡猜副檔名、官方目錄或載入方式。呼叫端提供 resolver，`resolve_image` 核對宣告與實際 dtype／shape。

`Instance`：Shapely Polygon／MultiPolygon（含洞）、可空 label／text／confidence。類別沒有列舉或官方假設。座標使用 geometry.py 的2D像素邊界慣例。confidence 只要求有限，不假定官方閾值／分數定義。`validate_sample(repair=True)` 回傳修復副本，不改原資料；退化為空、非有限、影像尺寸不一致等錯誤附 sample ID，實例錯誤另附 index。驗證不會默默裁切邊界。

`samples_to_json`／`samples_from_json` 是 schema_version=1 的內部交換格式。陣列以 C-order bytes/base64＋shape＋dtype.str 保存（含16-bit與端序），幾何用 WKB 保留座標／洞／多部件，lazy descriptor 僅保存來源描述。往返保留值與 dtype／形狀，不承諾原陣列的 strides 或記憶體 alias。metadata 限標準 JSON tree。序列化要求幾何已有效，避免「無損」過程偷偷改成修復結果；要修復先明確 validate。

`synthetic.generate_samples(count,size,seed)` 回傳配對 RGB uint8＋IR uint16。3種 synthetic_* 假類別包含實心、洞與不連通幾何，各有明示合成用途的假描述；每2筆共用假 group。沒有讀取競賽資料，也沒有預設其類別。

```python
from aicup_solar.synthetic import generate_samples
from aicup_solar.schema import samples_to_json, samples_from_json
samples = generate_samples(12, size=(128,128), seed=0)
restored = samples_from_json(samples_to_json(samples))
```

A 驗證：3個整合測試涵蓋 endian/noncontiguous arrays、洞與多部件、lazy resolver、修復副本、錯誤 context、毀損 bytes、重複 ID與合成重現。各入口與設定見下方C–E；官方資料/評分/主辦環境的未驗證範圍另列。

## 切分與評分框架

`split.grouped_folds(samples,n_splits,seed)` 回傳 train_indices／val_indices。先聚合完整 group 的「每影像類別出現」直方圖，再以 seeded、稀有類優先的 greedy 方式平衡各折類別與樣本數。是 multilabel 最佳努力啟發式，不宣稱求得全域最佳分層；永不為了分層拆 group。獨立 groups 少於 folds 直接報錯；某類支援 group 少於 folds 發警告。未知 group 的樣本各自獨立並警告，混合已知／未知時仍保護已知 group。每個 validation sample 恰出現一次。

`scoring.evaluate` 依 sample_id 對齊，拒絕缺／多 ID、重複、尺寸不一致及無效一對一 Match。呼叫端提供 matcher、localization、text、combine、aggregate，並指定 scoring_name／is_placeholder。定位／文字／合成結果須有限。結果含 overall、每筆 sample 的 matches／unmatched／cross_label_matches，與逐類別 counts／metrics／逐樣本明細。

類別明細是將全域配對投影到同 label 的子集合，不再另配對；跨類配對保留在 sample 明細。這個分析定義及 aggregation 都不是官方規則。套件提供的 `placeholder_greedy_iou`、`placeholder_detection_f1`、`placeholder_exact_text`、`placeholder_macro_mean` **只供接線**；不稱為 TIoU／官方 F1_TEXT。組合權重需呼叫端指定，未硬編比賽比例。官方 kit 到手後連同 aggregation policy 一起接替。

```python
from aicup_solar.split import grouped_folds
from aicup_solar.scoring import *
folds = grouped_folds(samples,3,seed=0)
demo = evaluate(samples,samples,matcher=placeholder_greedy_iou,
    localization=placeholder_detection_f1,text=placeholder_exact_text,
    combine=weighted_total(1,1),aggregate=placeholder_macro_mean,
    scoring_name="placeholder_demo",is_placeholder=True)
```

B 驗證：4個整合測試驗證 group 隔離／重現／平衡、缺群組／稀有類／不可能的切分、ID對齊、注入元件、自訂合成、錯誤配對、跨類投影及空實例。

## 官方資料到手後仍需處理

- 依官方實際內容寫讀檔 adapter，保留 sample／group ID、通道單位／對齊、實例拓撲及描述。
- 核對 group 定義是否足以防止同場域／同板件洩漏；不從檔名自行猜群組。
- 取得官方 evaluation kit 並接替 placeholder；核對配對、空實例／缺文字的計分、文字模型／語言／rescale 等。
- 寫官方提交 adapter 並驗證欄位、座標、類別、文字／ID 對應；目前不產生官方提交檔。
- 實際資料上的 CV、品質、長期訓練、正式解析度／答案長度、指定環境重現與使用者提交仍是後續 gate。

內部編碼、修復的明確邊界與合成用途等可延續的決策記在本文；沒有更新全域記憶。

## C：分割入口與設定

資料流：官方 adapter（待資料）→ Sample JSON → grouped_folds → 我們的 YOLO TIFF/label 輸出 → train_seg → predict_seg → geometry 修復/簡化/裁切 → 預測 Sample JSON → 注入評分元件。

```powershell
python scripts/synthetic_pipeline.py --config configs/seg_smoke.yaml
python scripts/train_seg.py --data D:/aicup-solar/runs/wp3-seg/samples.json --config configs/seg_smoke.yaml
python scripts/predict_seg.py --data D:/aicup-solar/runs/wp3-seg/samples.json --config configs/seg_smoke.yaml --weights D:/aicup-solar/runs/wp3-seg/train/weights/best.pt --output D:/aicup-solar/runs/wp3-seg/predictions.json
python -m pytest tests/test_segmentation.py -m 'slow or not slow'
```

`configs/seg_smoke.yaml`：`inputs` 依序指定具名影像、零起算通道與 scaling；只留 RGB 項為3ch，加IR為4ch。`identity_uint8` 拒絕其他dtype；`fixed_range` 使用明定的上下界、clip、round到uint8（不從驗證資料估範圍）。RGB3ch以PNG儲存並做BGR介面轉換；4ch逐頁TIFF保留R,G,B,IR順序。`conversion.json` 保存逐樣本縮放、類別映射及拓撲轉換。內部記憶體API可注入lazy resolver；CLI目前吃內嵌陣列JSON，官方adapter應先resolve或直接呼叫API。

`model` 是Ultralytics模型路徑/大小（例如yolo11n-seg.pt）；`training` 透傳epochs/imgsz/batch/device/seed/增強開關，4ch強制HSV為0；`prediction` 透傳conf/iou(NMS)/max_det/imgsz/device，另有simplify_tolerance及min_area。`split` 指定折數/seed/折號；`output`、`ledger` 指定產物及append-only紀錄位置。每次train/predict記錄設定SHA、git狀態、成功/失敗與權重路徑。資料匯出拒絕非空dataset目錄，重跑應使用新的output，避免舊影像/標註混入新切分；不覆寫既有資料。

**拓撲限制**：YOLO的單條外環label不能無損表示洞與任意多部件。預設topology_policy=reject；smoke明確選convex_hull，逐實例記錄原/輸出面積，這是有損接線示範。正式資料若含此類拓撲，需要可保留mask的自訂dataset/trainer或經驗證的編碼策略，不能只交讀檔adapter就宣稱完全支援。預測使用retina_masks原尺寸mask，透過geometry.mask_to_polygons的像素cell union保留洞/多部件，再修復、簡化與裁切。類別映射只從訓練折建立；驗證有未見類別會明確報錯。

實跑：12張128×128合成配對影像、3折取1折、1epoch/batch2/CUDA、4ch；測試端到端訓練11.0459秒，2項測試共13.45秒。另實跑synthetic_pipeline CLI訓練7.7169秒，產生預測與逐樣本/逐類placeholder評分、train/predict兩筆ledger。placeholder定位/文字/總分均0（不是比賽模型品質）。所有資料與權重在D:/aicup-solar/runs/wp3-seg*；未用官方資料。

## D：文字入口與記憶體策略

資料流：訓練折描述 → text_select代表句 / 具標註實例的RGB與IR裁切 → 官方Qwen3-VL載入時NF4 → assistant-only標註 → 稀疏LM-head CE → LoRA adapter；推論接預測實例 → 同框成對裁切 → 可設定解碼 → Sample.instances.text → 可注入文字計分。

```powershell
python scripts/train_text.py --data D:/aicup-solar/runs/wp3-seg/text-train.json --config configs/text_baseline.yaml
python scripts/predict_text.py --data D:/aicup-solar/runs/wp3-seg/text-val.json --config configs/text_baseline.yaml --checkpoint D:/aicup-solar/runs/wp3-text-baseline --output D:/aicup-solar/runs/wp3-text-baseline/predictions.json
python scripts/train_text.py --data D:/aicup-solar/runs/wp3-seg/text-train.json --config configs/text_vlm.yaml
python scripts/predict_text.py --data D:/aicup-solar/runs/wp3-seg/text-val.json --config configs/text_vlm.yaml --checkpoint D:/aicup-solar/runs/wp3-text-vlm --checkpoint-choice last --output D:/aicup-solar/runs/wp3-text-vlm/predictions.json
python scripts/score_pipeline.py --truth D:/aicup-solar/runs/wp3-seg/text-val.json --predictions D:/aicup-solar/runs/wp3-text-vlm/predictions.json --config configs/scoring_placeholder.yaml --output D:/aicup-solar/runs/wp3-text-vlm/placeholder-score.json
python scripts/smoke_text_pipeline.py --size 2B
python -m pytest tests/test_vlm_smoke.py -m slow
```

`text-train.json`/`text-val.json` 是分組切分後的內部JSON；train入口不會自行推測哪些樣本屬於訓練。`smoke_text_pipeline.py`自行產生12張合成配對影像、3折取1折，訓練只用train fold，驗證取val第一張，建立時間戳目錄並逐段隔離GPU程序。train_text拒絕已存在checkpoint目錄。

基線設定：`mode=baseline`、`group_key=label`或`metadata:FIELD`（API可傳任意可hash分組key函式），`scorer.kind=bert_f1`配`options`指定model_type/lang/num_layers/device/rescale；`placeholder_exact`只是測試。每群集透過text_select的leave-one-out medoid選代表句；`missing=error`預設不為未見類別捏造文字，可明確設empty。代表句只來自訓練描述。

VLM設定：`mode=vlm`；`vlm.size=2B/4B/8B`固定官方snapshot、`weights_root`指向download_vlm.py已驗SHA的本機權重；不允許community預量化權重混入正式入口。`side`是processor每圖目標pixel budget的平方根（32倍數）；保留長寬比、實際grid可能依裁切比例取整，不能宣稱非正方形剛好side×side。`inputs`沿用明示縮放與通道，單通道重複成3ch供VLM介面使用；`crop_expansion`為bbox每側外擴比例，floor/ceil後裁切邊界；多部件以共同bbox裁切。尺寸相同不代表已配準，配準仍由官方adapter核對。

`prompt`不預設官方根因或語言；`seed/lora_r/lora_alpha/learning_rate/gradient_accumulation/optimizer_steps`控制訓練。batch固定1、q_proj/v_proj文字LoRA、非reentrant gradient checkpoint、NF4 double quant/BF16 compute、vision不量化且凍結。prepare_model_for_kbit_training仍會將非量化權重轉FP32，與WP2策略相同。`generation`透傳max_new_tokens/do_sample/num_beams及需要的temperature/top_p等（只在相容解碼模式使用）；批次檔案逐實例處理，沒有宣稱GPU向量化batch推論。

`sparse_loss.labeled_causal_loss`：label位置j只選hidden位置j-1，將有效位置聚合後才做lm_head/FP32 mean CE。既保留assistant-only causal shift，也省掉prompt/影像位置的全詞表logits。全ignored batch明確拒絕，避免標準mean CE的NaN。沒有實作label smoothing或其他loss；若官方訓練政策另有要求需擴充。CPU float32/float64測試比較loss與hidden/head權重/bias梯度（rtol=1e-5/atol=1e-7），含不同遮罩及全padding列；真實Qwen的標準/稀疏loss另用benchmark --verify-loss檢查。每次文字train/predict亦寫ledger。

`configs/scoring_placeholder.yaml`明示placeholder配對、組合權重與文字scorer，沒有假冒官方的70/30或文字政策；取得官方kit仍需改用注入元件。量測、來源與解析度邊界詳見VLM_FEASIBILITY.md。

切分檔案入口（與seg設定使用相同seed/fold）：
```powershell
python scripts/split_data.py --data D:/aicup-solar/runs/wp3-seg/samples.json --output D:/aicup-solar/runs/new-fold0 --n-splits 3 --fold 0 --seed 42
```
輸出train.json/val.json與split.json（原始JSON SHA、seed、sample IDs）。文字訓練請用train.json，推論可用val.json的GT實例做分支smoke，完整流程則用predict_seg產生的預測實例JSON。分割train入口吃完整樣本並依設定內部切分；不要再把已切分train.json餵入而二次切分。已實跑split_data CLI，以及seg預測→基線描述→placeholder評分四筆驗證樣本。

基線select_medoid是每群O(n²)比較；正式訓練描述池過大時需先量測/設計有記錄的抽樣或去重加權，不承諾任意規模。所有範例設定的D:/路徑供Windows；Linux/Colab必須改成其明確資料root（例如/mnt/d/aicup-solar），不能把Windows字串當相對路徑。smoke_text_pipeline的--root與slow測試的AICUP_DATA_ROOT可指定Linux位置。

D驗證：loss/梯度及基線/裁切的3項一般測試通過；Windows全體一般回歸61 passed，WSL同為61 passed（最新109.54秒）；兩邊check_env均PASS。指定segmentation與VLM真模型整合共3 passed（44.11秒），皆為合成資料。一般pytest依pyproject.toml（原 pytest.ini）排除3個slow，本輪另跑C/D真模型整合，既有BERTScore slow未因未改動而重跑。權重來源、loss/記憶體結果與限制記於VLM_FEASIBILITY及collaboration/evidence/wp3-{vlm,pipeline}.json。Windows環境鎖檔已重新匯出、無新增依賴故內容不變。

## E：Linux／Colab 安裝與最後驗證

新增requirements-colab.txt及完整requirements-colab.lock.txt、configs/colab-constraints.txt，透過`AICUP_PROFILE=colab bash scripts/setup_linux.sh`選用Python3.13／torch2.14.1+cu130／torchvision0.29.1；預設linux仍是3.11/cu132。具體環境參數、日期與官方來源、notebook使用方式及不能模擬的範圍見REPRODUCIBILITY.md。notebooks/colab_setup.ipynb只含安裝與smoke；三個code cells已用WSL Python精確exec，沒有在Jupyter kernel或真實Colab VM執行。

最終一般測試：Windows61 passed/3 deselected（14.46秒），新WSL3.13環境61 passed/3 deselected（94.10秒）；原WSL3.11環境也已61 passed。兩個平台check_env通過；新WSL BF16 NF4真CUDA forward/backward通過，並另實跑合成seg與官方2B成對VLM整合3 passed（564.67秒）。新profile的pip check通過，完整鎖檔與notebook安裝後freeze一致。Windows requirements/environment.yml/requirements.lock.txt重新匯出無差異（未新增套件）。

RGB-only也已實跑相同12張/3折/1epoch流程：訓練9.8715秒，驗證4張產生20個預測；12張PNG逐一讀回與原RGB逐值一致，模型stem確認3ch。一般測試新增RGB PNG色序斷言；4ch TIFF色序原測試保留。placeholder定位/文字/總分均0，不代表模型品質。Windows與新WSL的原始runtime、GPU整合及來源證據見collaboration/evidence/wp3-{windows-runtime,colab-wsl-runtime,colab-source,colab-pipeline}.json。

拿到官方資料後，除了讀檔adapter，還必須核對實際位深／IR縮放標定／影像配準、群組防洩漏與類別支援、拓撲能否用所選模型表示（洞/多部件若需無損訓練仍需mask dataset/trainer）、官方evaluation元件/語言/計分模型、官方提交adapter與完整性檢查；再以真實資料做CV與長答案/多實例工時及顯存量測。主辦Colab/其他環境的實際GPU/driver/OS仍需當場inspect與完整流程驗證。本骨架不宣稱僅有檔案格式一個風險，也沒有以合成分數替代官方驗收。

## WP4 A：全域類別與原生實例遮罩（取代上方WP3限制）

export_dataset的class_names可明確列在設定檔（順序即ID），未指定則由全部樣本排序建立；conversion.json保存來源與映射，所有折一致。驗證有訓練沒有的類別會警告並照常匯出；設定清單漏類別則報錯，不默默刪標註。

`configs/seg_native.yaml`選topology_policy=native_masks：每個原實例一張bool遮罩，保存為masks/{train,val}/index.npz，附classes；conversion.json記錄sample/instance來源。遮罩依geometry的像素中心取樣，保留洞、多部件、重疊實例及單像素；NPZ與原多邊形柵格化逐值相等、IoU=1。NativeMaskDataset實際loss target也與原遮罩逐值相等。YOLO txt凸包僅供Ultralytics發現資料/統計，不用於loss；自訂NativeMaskTrainer直接讀NPZ，overlap_mask=false/mask_ratio=1。推論端每個decoder instance mask直接做pixel-cell union，所有部件/洞仍屬同一Instance，不需要猜合併來源。這不保證模型會學到正確拓撲。

原生匯出無損不等於訓練resize無損：letterbox影像linear、遮罩nearest，降解析度會有取樣損失；尺寸相同時loader IoU=1。支援共同水平/垂直flip，RGB可HSV、4ch不做HSV；mosaic/mixup/cutmix/copy_paste/affine目前明確拒絕，需關成0，沒有偷偷丟掉額外通道/洞。全實例遮罩記憶體為O(NHW)，多實例大影像需量測。舊reject/convex_hull路徑仍可明確選用。

介面依[官方自訂Trainer](https://docs.ultralytics.com/usage/engine/)及本機鎖定8.4.214的SegmentationTrainer/YOLODataset/validator原始碼核對，沒有改第三方套件。實跑兩項（含CUDA一epoch）9.48秒；稀有類跨折、明確反序class_names、洞/多部件/邊界單像素與loss-loader遮罩另外做一般測試。數字只代表合成接線。

## WP4 B：OOF、機率TTA／整合與留出搜尋

```powershell
python scripts/cv_seg.py --data D:/aicup-solar/runs/wp3-seg/samples.json --config configs/seg_cv.yaml --mode oof
python scripts/cv_seg.py --data D:/aicup-solar/runs/wp3-seg/samples.json --config configs/seg_cv.yaml --mode search
```

output請分開（例如搜尋另用wp4-search），重跑相同oof命令會續跑；oof-manifest記錄資料/設定/程式fingerprint、每折訓練與驗證IDs、權重SHA、cache SHA。訓練完成即checkpoint階段狀態，之後預測中斷可跳過已訓練模型；完成折的cache直接讀取不重訓。原子replace寫manifest/cache，半途訓練失敗保留attempt目錄並另開attempt；資料/設定/程式或artifact改變直接拒絕續接，避免混合舊產物。目前單一協調程序寫manifest，沒有宣稱同output可由多程序並行寫入。

tta指定identity/h/v/hv（不可重複）；ensemble_match_iou控制跨視角同類別框貪婪配對，先高confidence，固定第一個anchor框，每視角每anchor最多一筆。未配對的偵測建立新anchor；每個模型×視角等權平均機率與confidence，漏檢視角以0投票，可能壓低新視角才發現的小物件。不同模型可用predict_probabilities的models列表（path或{weights,config}以覆寫各自輸入通道/尺寸/前處理）；predict的設定ensemble_models也接受此列表。不可把不同類別名字當成同類硬合併。

自訂SegmentationPredictor在prototype×coeff logits後做與鎖定Ultralytics原始碼一致的letterbox還原，再sigmoid與框裁切；沒有先取binary mask假冒機率。翻轉只作用空間軸，RGB/4ch均可，框與機率共同翻回原影像。平均後才依prediction.mask_threshold二值化及geometry實例化，保留同一實例的洞/部件。置信度、mask_threshold、min_area、simplify_tolerance皆可在CPU從probabilities.npz重算；pixel×實例×視角×模型的float記憶體/磁碟成本很大，正式影像須量測，現版不是稀疏ROI cache。

search模式先分外層group holdout，所有inner OOF模型只看outer train；inner_folds控制內層折數，用內層OOF調search_grid的四種參數；另訓練outer train模型預測outer report，選完後只算一次heldout分數，沒有用report逐組挑參數。不能把「全資料一般OOF隨機拆兩半」冒稱此嚴格留出。底層search_holdout要求ID/group隔離；若自行提供cache，訓練來源不含report的責任仍由呼叫端保證。API注入score_fn，CLI只是用scoring.evaluate的明示placeholder定位分數；不是官方規則。候選抽取conf不可高於搜尋conf最低值，NMS/最大候選數已刪的物件無法用事後門檻找回。

驗證4 passed/24.17秒：翻轉還原/漏視角/多實例、預測中斷後不重訓/再次完整續跑/拒絕設定變更、留出只評一次、真GPU三折4ch原生遮罩+三視角OOF、多模型整合及外層留出16組搜尋。所有資料合成、分數不代表品質。

## WP4 C：可續訓的文字epoch迴圈

```powershell
python scripts/train_text.py --data D:/aicup-solar/runs/new-fold0/train.json --validation D:/aicup-solar/runs/new-fold0/val.json --config configs/text_train.yaml
python scripts/train_text.py --data D:/aicup-solar/runs/new-fold0/train.json --validation D:/aicup-solar/runs/new-fold0/val.json --config configs/text_train.yaml --resume D:/aicup-solar/runs/wp4-text-train/last/checkpoint.pt
```

正式設定用epochs；每epoch各自permutation，最後不足gradient_accumulation的microbatch除以實際筆數。max_steps可截短總計畫；舊optimizer_steps只在沒有epochs時當接線兼容上限。warmup_steps或warmup_ratio、lr_schedule=linear/cosine、max_grad_norm、learning_rate、lora_target_modules（文字模型內完整模組名的suffix）及lora_dropout可設定。save_every/validate_every以optimizer更新次數計，selection_metric=loss（小者佳）或text_score（大者佳）；validation_examples/validation_generation/validation_scorer指定少量文字與可配置scorer。未傳validation則明確沒有驗證/最佳存檔，不冒稱已做CV；提供時拒絕sample/group與train重疊。

last/、step-xxxxxx/、best/皆有adapter/processor/config；checkpoint.pt另有trainable參數、AdamW、LambdaLR、Python/NumPy/torch/各CUDA RNG、sampler state、epoch/order/position、已完成steps、history及best。只在optimizer邊界保存，沒有假裝恢復半個梯度累積；失敗時可回上一個完整checkpoint。先寫暫存再replace；adapter目錄內容不是跨檔案交易，續訓以原子checkpoint.pt為準。只能讀本專案自己產生且可信的pickle checkpoint，不能拿不可信外部檔案來load。資料/設定identity不符拒絕續訓；lazy來源亦解碼逐影像hash確保實際像素不變。固定同一來源權重/套件/硬體才談數值重現，不保證跨版本bitwise。

crop_jitter.translation為bbox寬/高的位移比例、scale為等比例縮放範圍；先擾動再外擴/裁切，RGB與IR用同框；prompt/full answer共享同一次擾動，驗證/推論無擾動。全域RNG隨checkpoint保存；驗證暫存並還原RNG與train mode，避免驗證頻率改變dropout/擾動序列。

inference_batch_size控制多實例一起generate，left padding+attention_mask、依整個padded prompt width切生成段，支持不同長寬比/不同文字長度的成對影像；report.calls按batch記錄實際token長度與padded寬度。CPU玩具模型含dropout、Python/NumPy/torch亂數、3epoch、部分梯度累積，續訓/一次跑完的參數及history一致。官方2B真GPU測試含crop jitter/dropout、2epoch、warmup/clip、驗證文字與best存檔，續訓參數最大差0；異長度122/136 tokens兩實例batch與逐筆8-token greedy文字逐字相同。3 passed/33.83秒；F段會再跑新增整合測試。這是所測合成樣本的一致性，不是所有硬體/極近logit argmax都能保證bitwise一致。

## WP4 D：候選句共識解碼

predict_text沿用入口，改選configs/text_consensus.yaml。vlm.consensus.enabled=true啟用；count=N，mode=sample（do_sample=true、單beam）或beam（do_sample=false、num_beams至少N）。consensus.generation覆寫temperature/top_p等，scorer沿用configured_scorer的placeholder_exact或bert_f1/options（正式指標待官方）；只有enabled=false且num_return_sequences=1才直接取單句，避免多候選被錯配到其他實例。

對每實例N句保留重複頻率，以既有text_select的方向性leave-one-out medoid選句，最早位置破同分。include_representative=true時讀representatives_path（train_text baseline產物key/text），依預測label加入該類代表句；缺少時預設error，可明確missing_representative=skip。代表句應只來自訓練，不能用驗證/測試描述回填。report.consensus保存全部候選、選中index、平均相似度、生成/選句耗時；不替換幾何/類別/信心。

`python scripts/smoke_consensus.py --root D:/aicup-solar`用官方2B、兩個合成實例、每句最多16tokens，batch2，先暖機再交替量三次。第一次實測單句平均0.25621秒/實例，N=3加一個假類代表句共4候選為0.26946秒/實例，增加0.01325秒/實例（placeholder exact的CPU選句很便宜；不能套用到BERTScore/正式長文）。2項測試14.57秒；F整合另檢查beam接線。這些候選不代表根因正確或文字品質改善。BERTScore初次載入、N²相似度與其GPU/CPU成本另需以正式選定模型量測，未以placeholder時間冒充相似度模型工時。

## WP4 E：提交前檢查與匯出（格式無關；官方格式尚未實作）

Codex 在這段額度用完，程式已寫好但未測試、未接上推論端；由 Claude 接手完成並驗證。

```powershell
python scripts/predict_seg.py --data <samples.json> --config configs/seg_smoke.yaml --weights <best.pt> --output <seg.json>
python scripts/predict_text.py --data <seg.json> --config configs/text_baseline.yaml --checkpoint <dir> --output <text.json>
python scripts/export_submission.py --expected <samples.json> --predictions <text.json> --config configs/export_demo.yaml --output <new-dir>/demo.json
```

- `submission.validate_predictions`：ID 不重複、不遺漏、不多出；影像尺寸一致；多邊形有效且在影像內（`coordinate_tolerance`）；文字非空且不超過 `max_text_length`（Unicode 碼位數，**我們自訂的上限，不是官方規定**）；信心分數存在且有限。單一樣本沒有任何預測是允許的。
- `SubmissionExporter` 介面只有 `export(predictions, path)` 與 `read(path, references)`。`InternalJSONExporter` 只是內部格式示範，名稱帶 `not-official`。官方格式到手後實作這個介面即可，匯出流程會自動做「寫出 → 讀回 → 與原預測逐實例比對」。
- 匯出不覆寫既有檔案；先寫暫存檔，通過往返比對才改名成正式檔。失敗時不留檔案，並寫一筆 `status=failed` 的 ledger。匯出**不會上傳任何東西**（`uploaded=false`）。
- 模型來源：`predict_seg.py` 與 `predict_text.py` 在推論**前**對實際載入的檔案算 SHA-256，寫進每個樣本的 `metadata.aicup_solar_provenance`（`segmentation`／`text` 兩個分支會累積）。文字分支只雜湊推論真正載入的檔案（基線為 `representatives.json`；VLM 為 `adapter_config.json`、`adapter_model.safetensors`、`training-config.json`，另記錄基底模型來源），因為輸出常寫在同一個資料夾，整個資料夾雜湊會讓自己失效。
- 匯出時重新計算這些檔案的雜湊：沒有來源紀錄、或權重在推論後被覆寫，一律拒絕匯出。ledger 的 `model_lineage` 是去重後的來源組合與各自的樣本數，不隨測試集大小成長。
- WP4 E 當時的限制：OOF／整合尚無來源而不能匯出；**已由下方 WP5 E 補齊**，現在正式入口可直接接文字分支與匯出。

實跑（合成資料）：`wp3-seg` 的權重 → 4 張驗證樣本分割 → 文字基線 → 匯出，輸出在 `D:/aicup-solar/runs/wp4e-claude-1794783188/`，ledger 記到分割權重與代表句檔的雜湊。`tests/test_submission.py` 16 項；Windows 一般 pytest 84 passed、7 deselected。WSL 與慢速測試在這段尚未重跑。

## WP5 A：補齊WP4回歸（起點1dd501e，含3195b3b）

已審3195b3b：同意以實際載入檔案取代整個目錄雜湊、去重來源組合、preflight/roundtrip/ledger串接。仍需把多模型/TTA與共識代表句檔的來源涵蓋，WP5 E處理；不是反對這個提交。

在未修改程式的1dd501e上重跑：WSL3.11為84 passed/7 deselected（193.81秒），WSL3.13為84 passed/7 deselected（146.28秒）。Windows指定test_native_masks/test_cross_validation/test_training/test_consensus的slow，4 passed/7 deselected、108.99秒。涵蓋原生遮罩真訓練、三折OOF+TTA+多模型+巢狀16組搜尋、官方2B續訓/批次greedy、sampling+hybrid/beam共識。只用合成資料。初始兩個WSL與Windows同時執行，這些時間不是隔離效能基準。

WP4當時已跑的歷史（各段commit前工作樹，訓練邏輯隨後納入該commit，不冒稱測試在事後commit hash上重跑）：A兩項9.48秒→f942c66；B四項24.17秒→2f3c022；C三項33.83秒、真2B續訓最大參數差0且batch與逐筆文字相同→92b2623；D兩項14.57秒（sampling/hybrid，beam測試後補）→027e734。WP5 A現已在明確起點重新實跑全部四個slow，補掉歷史未驗證的beam。

這次共識單句/三句+代表句平均0.39971/0.39837秒每實例，差-0.00134秒；短合成題、placeholder exact、小樣本/暖機波動，不能解讀成共識加速或品質改善。上游checkpoint API與processor_kwargs有deprecation warning，沒有改第三方套件。

## WP5 B：機率與標準retina mask一致性

ProbabilityPredictor移至獨立module、native_probabilities保留標準process_mask_native的gcd倍率/letterbox lattice；唯一數學差別是logits>0改為sigmoid機率供事後門檻。對極小正logit，float32 sigmoid可能捨入成剛好0.5，額外向上調一個ULP來保留嚴格>0.5與logits>0的決策；不是改變幾何。四組隨機prototype/係數/浮點框的CPU測試與標準native binary逐值相等。

真GPU同權重同輸入，3ch/4ch各測128×128、129×257、255×129；先排除0.5後為空的候選（標準路徑本來就會刪空mask），其餘逐實例框以atol1e-5比較、label一致、mask IoU要求≥0.99999。實際數字見collaboration/evidence/wp5-probability-equivalence.json；5 passed/7.03秒，真模型部分3.93秒。這只驗目前鎖定的Ultralytics8.4.214、Float32模型預設，不宣稱任意新head/新版本都相容。

欄位核對本機8.4.214的non_max_suppression：先split(box,classes,mask)，最後cat(box,confidence,class_index,mask)，故construct_result拿到的是post-NMS Nx(6+nm)，不是含objectness的raw head。SegmentationPredictor標準construct_result也取pred[:,:4]、pred[:,6:]。新路徑檢查columns==6+proto.channels；升版需重跑本測試。來源對照[官方predictor原始碼](https://docs.ultralytics.com/reference/models/yolo/segment/predict/)、[官方ops原始碼](https://docs.ultralytics.com/reference/utils/ops/)與鎖定安裝檔；官方線上main可能已變，實測以鎖定套件為準。

## WP5 C：ROI機率快取與融合

ProbabilityInstance現在保存probability裁切陣列、origin=(x,y)、image_shape與原anchor bbox；dense()只供測試/相容性，生產融合與實例化不呼叫。單視角只保留框floor/ceil加2px邊界，翻轉同時反轉crop並以全圖尺寸還原origin/box。跨視角融合在union ROI內累加，不裁回anchor bbox（否則會丟掉其他視角延伸部分）；漏視角仍以0投票。局部binary轉polygon後平移回全域，保留洞/部件。

cache格式2每個偵測獨立NPZ array及座標，支援讀取舊格式1並依所有非零support裁切（不是只依原anchor框）；舊格式讀取仍會先解壓原dense stack，建議重算/遷移。融合float32累加順序不變；測試與dense oracle逐位元相等，包含移位框延伸、空mask、邊界、h/v/hv還原、legacy與新cache往返及實例化幾何等價。B的3/4ch六種實際輸入對照仍最小IoU=1、差異像素0。11 passed/33.43秒，含OOF/TTA/巢狀搜尋25.84秒與標準mask對照3.82秒。

GPU先一次算全部候選的低解析度prototype logits（維持同一GEMM數值），再逐實例做原生上採樣，只把ROI送CPU；避免NxHxW常駐，但仍有**單張原生尺寸plane**的暫存（4000×3000 float32一張48MB，實際多個op暫存/allocator另計），沒有宣稱完全不需全圖workspace。若物件幾乎佔滿全圖或union跨很大範圍，壓縮效益會下降。

估算4000×3000、50個偵測：原始float32陣列2,400,000,000bytes（2288.82MiB）；每框256×256加2px邊界改為13,520,000bytes（12.89MiB），約177.5倍；四視角raw儲存9.6GB→54.08MB，另有融合暫存。這不是假定官方框大小。`python scripts/benchmark_probability_cache.py --root D:/aicup-solar`以同一組合成ROI實測compressed磁碟大小，數字在collaboration/evidence/wp5-roi-memory.json；舊dense全0背景原本就能壓縮得很好，因此磁碟改善不能拿raw倍率套用。benchmark逐frame串流舊2.4GB資料，沒有為測試真的配置2.4GB stack。

## WP5 D：原生遮罩仿射與mosaic（更新WP4增強限制）

configs/seg_augmented.yaml可直接交train_seg。沿用training.scale（uniform[1-scale,1+scale]，0≤scale<1）、translate（相對輸出寬/高，≤1）、degrees（±角度，≤180）、mosaic機率與flip。先共同letterbox；mosaic抽train dataset四張（第一張為本index，可重複），各自letterbox至S，鋪2S×2S後隨機裁S×S，再對整組做同一仿射；每個原實例一直保留自己的mask。影像linear、mask nearest，洞/部件可能因重採樣改變但不會換成凸包。平移/旋轉/縮放/裁切後從實際剩下mask重算bbox，原類別同步保留，空/面積小於native_mask_min_area的實例移除。

native_fill為scalar或選定網路通道順序的list，預設114每通道；範例4ch為[114,114,114,0]，明確不把IR當RGB做HSV。3ch讀檔BGR的fill也會按RGB設定反轉。這些是scaled uint8填值，不是猜官方紅外物理溫度。驗證集完全不抽亂數、不mosaic/affine/flip/HSV，也不以訓練min_area丟小GT；只有固定letterbox與不得不有的resize取樣。mixup/cutmix/copy_paste/shear/perspective仍明確拒絕；native cache與classes/single_cls重映射不支援時亦拒絕，避免只套用到hull metadata而未作用到真正mask。

選擇依據：所有實例均為單外環Polygon、無洞/多部件時用topology_policy=reject（簡單形狀仍可正常匯出）走Ultralytics原生dataset，保有其所有內建增強；有洞/多部件、要保留同一實例的mask時用native_masks。convex_hull只是明示有損選項，不能當無損方案。原生polygon rasterizer與我們像素中心慣例有離散化差異，正式資料要量化後再決定，不宣稱native polygon也能保洞。

測試3/4ch的明亮前景與mask對齊（排除linear/nearest邊界插值的一像素帶）、所有通道一致、seed可重現、過小/消失刪除與bbox重算、驗證RNG/GT不受影響。6 passed/15.69秒；其中4ch mosaic+仿射真GPU訓練/推論10.00秒，舊原生遮罩整合3.18秒。合成資料，無品質聲明。

## WP5 E：OOF與整合的可匯出來源

```powershell
python scripts/ensemble_seg.py --data D:/aicup-solar/runs/new-fold0/val.json --config configs/ensemble_seg.yaml --output D:/aicup-solar/runs/ensemble-predictions.json
# 再將此輸出交predict_text與export_submission（不需要自行補來源）
```

ensemble_models可列路徑或{weights,config}；prediction覆寫採dict merge，其餘欄位替換，例如第二個模型只改imgsz仍繼承conf/NMS。TTA全成員共用，拒絕偷偷以member.config.tta改成另一套。每個成員記實際檔案SHA、其有效設定SHA，以及整體canonical設定SHA/全部TTA；相同權重不同設定仍保留兩個member，artifact清單去重。機率擷取開始前取hash，結束後重驗沒有被訓練程序覆寫。標準predict API與CLI也走同一來源；predict_seg CLI不再以單個--weights覆蓋API的全成員紀錄。

OOF manifest逐折保存真正預測時的source；cache續跑沿用，沒有來源的legacy cache拒絕靜默補猜。每樣本記使用哪個fold及run fingerprint，artifacts包含本折權重與完成manifest SHA。manifest含所有折權重/訓練驗證IDs/TTA設定來源；lineage在全OOF上可得到所有成員，但不把「本樣本只由自己的驗證折模型產生」錯寫成全模型平均。提交ledger仍按來源組合去重，不塞每張完整重複紀錄。

文字CLI在consensus實際啟用代表句時，也把該檔列入來源；推論後檢查所有真正載入檔案hash不變。沒有hash輸出檔或整個checkpoint目錄，保留3195b3b的設計。source hash是檔案內容，設定hash是排序JSON（匯出config原始bytes SHA則由ledger另外記錄）。來源檔需保存且不可被後續訓練覆寫；另存immutable checkpoint再交付。

22 passed/30.80秒，含真OOF/TTA/巢狀23.99秒、多模型(128/160輸入)+TTA兩個驗證樣本→文字基線→demo匯出5.84秒，以及原16個提交測試。首次新增碼曾把source metadata與image source共用變數，報`IndexError: only integers, slices (...) and integer or boolean arrays are valid indices`；已分開名稱並重跑全部通過。輸出仍是內部demo格式，未有官方格式或上傳動作。

## WP5 F：best／last明示選擇與驗證範圍

```powershell
python scripts/predict_text.py --data D:/aicup-solar/runs/ensemble-predictions.json --config configs/text_train.yaml --checkpoint D:/aicup-solar/runs/wp4-text-train --checkpoint-choice best --output D:/aicup-solar/runs/described.json
# 或明確傳 .../best、.../last、.../step-xxxxxx 具體adapter資料夾
```

finetune每次正常結束/受控stop後以原子replace寫checkpoint_index.json：best的step/metric/正向score/min|max/path，last的step/完成epochs/path、status及驗證選模範圍。輸出根目錄為相容舊程式仍存last adapter，但predict_text與describe API遇到run root必須明確選best/last，不能默默讀root。無validation時best=null，要求best會錯；舊WP3只有root adapter的歷史run也必須明講last，不能捏造best。CLI只hash所選資料夾的實際三個adapter/config檔案；經index解析root時也記入真正讀過的index檔，輸出其他檔案不會自我使來源失效。

預設selection_metric=loss已明確對全部validation tokens加權計算；預覽generation最多4筆且以隔離seed抽取，text_score只是監看。改selection_metric=text_score時，預設對**全部validation描述**生成並計分；validation_examples現在只限制存入report的preview數。若成本需要，可明定validation_text_limit（正整數）以固定seed選子集，index/report會記population/count/seed/scope=seeded_subset，不再偷偷只拿前2筆選模。明傳空validation會拒絕，沒有validation則不做best。placeholder exact僅供接線，正式文字選模須換正確的相似度元件，這裡沒有猜官方模型/規則。

成本：每次loss驗證需全val teacher-forced forward；若以文字選模再加N_val×實際生成時間與scorer成本，長文/共識候選/BERTScore初載會更貴。loss預設只生成4筆監看，便於先建立大資料基線；最終文字選模建議全量並降低validate_every頻率，不能拿小子集冒稱完整validation。不同硬體/精度的greedy細小logit差仍可能改句，合成一致性不保證任意資料逐字相同。

續訓需保留完整原run（含歷史best），拒絕只把單一checkpoint搬去空目錄或用比index last更早的狀態覆蓋同run，以免原best指標指向不存在/未來權重。training identity新增實作檔案hash，因此舊WP4 optimizer checkpoint不直接續接新驗證語意；舊adapter仍可明確選路徑推論，遷移optimizer未實作。checkpoint_index是本次finetune結束/受控停止的快照，不保證訓練被強殺時更新到最後periodic checkpoint；強殺後可用同run最新已存狀態，但index不一致時會拒絕並需人工核對，不默默改步數。

F初步7 passed/68.09秒，含官方2B續訓+異長度batch33.74秒、舊paired-crop CLI30.84秒；真實讀取best路徑、root不選擇報錯、best6/last12的指標測試、缺best與舊root顯式last、全量/seeded subset範圍均已驗。processor padding改成鎖定Transformers5.23的processor_kwargs介面，去掉該警告；PEFT內部checkpoint API deprecation仍為上游提示。最終全平台/受影響慢測另列後方。

## WP5 最終回歸與剩餘邊界

完整數字保存在 `collaboration/evidence/wp5-validation.json`。第一次整批九項慢測為6 passed、3 failed（124.11秒）：E新增來源檢查時，標準單模型分支也把provenance的source變數覆蓋成影像ndarray，最後`check_artifacts(source['artifacts'])`報`IndexError: only integers, slices (...) and integer or boolean arrays are valid indices`。先前E測試只覆蓋ensemble分支，未抓到標準分支；這是實際缺陷，不能把那次當全過。

修正後最終一般pytest：Windows Python3.11為101 passed／10 deselected（15.82秒）；WSL linux-wp2 Python3.11為101／10（129.06秒）；WSL colab-wp3 Python3.13為101／10（122.16秒）。三者均取得exit code 0；WSL兩環境並行、非隔離效能基準。

已將標準分支來源獨立命名，先完成hash複驗及attach才寫success ledger；補3/4ch × 正常/推論中權重被改寫四種一般回歸，確認不會先寫success再failed。三個失敗的GPU案例連同一般案例重跑12 passed／15.21秒，其餘六個已通過案例不受這個標準分支修正影響，沒有無意義重跑。

| Windows 真實慢測（全為合成資料） | 最後通過的 call 秒數 |
| --- | ---: |
| 原生遮罩訓練／標準推論（修正後） | 2.24 |
| OOF＋TTA＋多模型＋16組巢狀搜尋 | 17.55 |
| 官方2B續訓／異長度batch greedy／best選擇 | 35.27 |
| sampling/hybrid＋beam共識 | 15.38 |
| 3/4ch、方／非方 soft/native mask對照 | 1.74 |
| 原生4ch mosaic＋affine訓練（修正後） | 2.33 |
| ensemble CLI→文字基線→匯出 | 5.77 |
| paired-crop VLM CLI→文字計分 | 32.27 |
| polygon 分割切分→訓練→標準推論→placeholder評分（修正後） | 8.20 |

VLM不中斷／續訓最大adapter參數差仍為0，greedy batch與逐筆逐字一致。Windows `check_env.py`完成FP32與autocast FP16 CUDA forward/backward PASS；重新匯出環境，`requirements/environment.yml`／`requirements/requirements.lock.txt`無內容差異。本輪未新增依賴，也沒改既有WSL環境。未受影響的舊BERTScore慢測沒有重跑，不能稱所有slow均重驗。上游`is_gradient_checkpointing` FutureWarning仍存在；類別缺席警告為刻意測試的預期行為。

最新共識量測：基線0.25033秒／實例，三候選加代表句0.27964秒／實例，額外0.02931秒；這是短合成描述、placeholder exact scorer與暖機後三次平均，非正式影像/長答案或相似度模型的成本預測。

拿到官方資料後仍須：實作讀檔adapter並核對ID/群組、位深與IR縮放/配準；以真實拓撲及尺寸選擇polygon/native_masks並測增強與ROI記憶體；接官方evaluation/文字相似度元件與提交exporter；保留獨立選參/報分資料，量真實多實例/長文字總工時與顯存；在主辦實際Colab GPU/driver/runtime跑安裝和完整流程。本輪沒有官方資料、官方分數、實際Colab或大規模真實影像品質驗證。

## WP9：官方資料主線的候選設定與機率重組

上方「拿到官方資料後」是WP5歷史紀錄；現已使用官方adapter、精確定位評分與checker。現行兩模態各自切分／分類，不需要像素對齊；WP9驗證見 WP9_VALIDATION.md、WP9_EXPERIMENTS.md。官方資料、kit與句子不進git。

`scripts/pipeline.py test --config <yaml>`可選候選設定，不改動主線configs/pipeline.yaml。`classifier.<EO|IR>`新增可選的`anomaly_checkpoint`／`cause_checkpoint`、`arch`／`cause_arch`、`margin`／`cause_margin`、`relative`／`cause_relative`、`cause_size`。checkpoint可為絕對路徑或相對--root；未指定仍走舊權重命名。兩個分支的裁切可獨立設定。新checkpoint的尺寸、margin、差分模式、骨幹、任務及成因類別順序會驗證，不符即失敗；舊raw state_dict沒有這些metadata，沿用既有相容路徑。final權重override不能用在oof，防止不小心洩漏。

test的`--thr-eo`、`--thr-ir`各接受一個全域門檻，省略時使用所選yaml的anomaly_threshold。設定內容在啟動時固定一次，實際生效的門檻寫進設定hash、機率快取與ledger。每片模組的原始二元及成因機率、凍結的代表句與模型來源寫入輸出資料夾`raw-probabilities.json`。

```powershell
conda run -n aicup-solar python -I scripts/pipeline.py reassemble --cache D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json --thr-eo .5 --thr-ir .2 --name unique-new-name
```

重組只需CPU，先複驗來源模型hash，再統一套用門檻，使用快取內原代表句；不載入模型、不重新選句、不覆蓋同名提交。每份輸出仍通過官方--check才寫成功ledger。WP9b三份probe與SHA見LB_FEEDBACK.md，均未上傳。

WP9的來源／匿名代理、所有單項實驗、門檻與跨模態否決結果，依序見WP9_VALIDATION.md、WP9_EXPERIMENTS.md、WP9_CALIBRATION.md、WP9_CROSS_MODAL.md、WP9_CAUSES.md。`scripts/anomaly_validate.py run --source-groups G02 G03`可明確排除正常來源，以供跨模態無洩漏驗證；未指定時仍只留出異常來源。不要把匿名排序稱為時間切分。

`scripts/optimize_anomaly_geometry.py`只需CPU，對已存機率的所有斷點搜尋精確官方定位分數，與原evaluate的grid逐欄比對。模型／資料／程式雜湊與兩種偏好都會保留，不能用選參資料的分數冒充獨立測試。

```powershell
conda run -n aicup-solar python -I scripts/pipeline.py test --config configs/pipeline.wp9.yaml --name unique-wp9-candidate
```

這個獨立候選配置採C的最差情境偏好：EO swap、IR relative及相應全資料模型，仍有代理退步，非全面勝出；成因代表句維持原池，跨模態先驗不啟用。此命令會做完整測試推論及官方格式檢查，沒有上傳功能。`--limit 1`僅接線smoke，其餘影像輸出空清單，不能把那份smoke檔當正式候選。主線pipeline.yaml保持原樣。驗收數字見WP9_CLOSEOUT.md。

## WP10：生成驗證與固定幾何重用

訓練專用合成入口、參數代理的限制與預覽見 [WP10_GENERATION.md](../collaboration/reports/WP10_GENERATION.md)；來源留出／匿名代理的比例篩選與完整預算見 [WP10_VALIDATION.md](../collaboration/reports/WP10_VALIDATION.md)、[WP10_RESULTS.md](../collaboration/reports/WP10_RESULTS.md)。相對熱度三特徵與探索性局部熱差見 [WP10_THERMAL.md](../collaboration/reports/WP10_THERMAL.md)。沒有通過採用判準的設定，因此未建立 pipeline.wp10.yaml，也未改動主線預設或代表句。

`pipeline.py test --geometry-cache <raw-probabilities.json>`可從經來源 SHA 複驗的快取讀取原四邊形與凍結代表句。必須具有相同樣本 ID、尺寸、影像來源、split 與 reason_selection 設定。四邊形直接用原頂點，不重新擬合。相同 classifier 設定且 tag=final 時，沿用原機率，只做 CPU 重組；改過的模態重新推論。`--force-reclassify`則強制重跑兩個模態分類器，可驗證與舊路徑的等價性。完整測試的官方 JSON 已逐位元等於 sub03，詳見 WP10_CLOSEOUT.md。

```powershell
conda run -n aicup-solar python -I scripts/pipeline.py test --geometry-cache D:/aicup-solar/runs/wp9b/sub03-raw-probabilities-exact.json --force-reclassify --name unique-baseline-control
conda run -n aicup-solar python -I scripts/compare_wp10_submissions.py --names unique-baseline-control
```

實驗設定可用 `classifier.IR.thermal_weight`（0–1、預設0）啟用原三特徵 logit 融合；未知／非單調色盤或沒有可見同圖參考模組時旁路至 CNN。非final模型拒絕擬合混合權重，外層驗證必須走 validate_relative_thermal.py，避免把同一權重套到未校準的折。啟用時額外保存 thermal-components.json 與實作檔 SHA；這是保留的實驗介面，**不是採用建議**，不含 contrast 探索變體的部署。換門檻仍優先使用原 reassemble，不需要重跑分類器。所有輸出與逐影像診斷在資料碟，沒有上傳操作。
