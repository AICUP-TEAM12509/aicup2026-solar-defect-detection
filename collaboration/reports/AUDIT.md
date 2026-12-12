# WP6 框架契約審查

查核日期2026-11-16；起點839cc6b（含832718e）。僅合成資料，不代表品質。核對的是已安裝Ultralytics8.4.214、Transformers5.23、PEFT0.21.3原始碼，不以線上main替代鎖定實作。來源快照在`.codex-logs/wp6-framework.log`、`wp6-validator-api.log`、`wp6-peft.log`。

提交歸屬：協調者以git add -A誤將本段進行中的核心修改帶入99a1b19，內容未被改動；包含mutation_audit.py、native_preprocess.py、mask_dataset/mask_geometry/probability_predictor/seg_ensemble/segmentation/vlm.py及當時framework_contracts與probability_predictor測試。0733e9c補上本文件、變異證據與剩餘回歸。保留既有歷史，沒有重寫或重複提交核心碼；詳collaboration/archive/orders/NOTE-2026-11-16-approval.md。

## 發現與修正

1. **原生遮罩 train/infer 不同前處理**：訓練固定square與native_fill，推論原用rect letterbox/114。新增NativeInputMixin，在標準及機率predictor共用mask_geometry.letterbox，native推論固定square，保留3ch BGR→RGB／4ch通道順序。129×257與256×131、3/4ch、非預設每通道fill，網路前float tensor逐位元一致（含TIFF轉存）。ratio_pad統一記錄框架使用的理論scalar gain及實際left/top，避免原本把不同取整後x/y倍率傳給只用第一個倍率的scale_boxes。
2. **LoRA重載精度不同**：prepare_model_for_kbit_training會將未量化BF16參數轉FP32。原describe未做，真正2B單步訓練後重載相同輸入最大logit差0.695066；推論先套相同precision preparation後差0。NF4基座不重複量化，vision依然非4bit；adapter推論顯存可能高於之前BF16量測，須重新排程，不宣稱4B/8B舊數字仍適用。
3. **不支援設定不再靜默覆蓋**：native rect/multi_scale/cache/bgr拒絕；train_seg optimizer resume尚未串接既有dataset/模型，直接拒絕，不能把CV完成折跳過當optimizer resume。overlap_mask=False/mask_ratio=1是本路徑必要契約而非可任意選項。
4. 832718e的close_mosaic副本問題已核對；保留其回歸，本輪真2epoch、workers2、AMP訓練也驗證最後mosaic=0、EMA有更新。

標準polygon路徑仍保留上游兩階段縮圖／LetterBox，與predictor一次縮圖在非方形圖不逐位元相同；新增官方dataset-vs-predictor比較測試明確暴露這項上游差異，不偽稱全路徑一致。需要固定前處理時選native_masks；選polygon是為完整內建增強付出的明示取捨，目前沒有改寫該框架路徑。

## 覆寫／繞過清單與保留證據

| 行為／原本框架責任 | 本路徑保留／拒絕及證據 |
| --- | --- |
| YOLODataset.__init__／labels cache／類別核對 | 沿用掃描與hull discovery；真targets另讀NPZ。test_native_masks逐像素核對洞/部件與全域類別；classes/single_cls拒絕，避免metadata重映射未作用到NPZ。 |
| load_image／預設resize與uint8讀檔 | Native __getitem__繞過兩階段resize，IMREAD_UNCHANGED；轉換先明訂16bit scaling。test_segmentation及network_tensor_exact驗3/4ch、色序、TIFF、填色、取整。 |
| transforms／Format | 手工CHW uint8，保留網路前/255，由標準trainer preprocess_batch執行；mask uint8、cls float、normalized xywh、batch_idx可collate。perfect validator及真loss整合測試。 |
| collate_fn／batch_idx偏移 | 繼承YOLODataset.collate_fn，不重寫；真batch2訓練與val、OOF整合驗證。 |
| random mosaic／affine／flip | 影像linear、mask nearest同矩陣；空/小mask刪除並從實際mask重算框。test_mask_geometry對齊、seed、邊界；不是原生RandomPerspective的所有功能。 |
| close_mosaic／loader.reset | 保留父類build_transforms，另改真正被__getitem__讀的self.hyp副本；832718e回歸及本輪真2epoch/worker訓練。 |
| HSV／BGR機率／額外通道 | HSV僅3ch，4ch全關；bgr≠0拒絕。沒有把熱通道當色相。色序與通道identity測試。 |
| mixup/cutmix/copy_paste/shear/perspective | native非0拒絕；polygon路徑仍交原框架。非本路徑適用的分類auto_augment/erasing不宣稱支持。 |
| overlap_mask／mask_ratio | 強制False/1，保留逐實例身份/洞；loss及validator沿用框架處理，不把重疊instance編號誤當獨立mask。test_native_masks、perfect validator。 |
| rect／multi_scale | native拒絕，因目前side×side masks不能跟隨trainer只resize image的多尺度行為；polygon留原框架。明確拒絕測試。 |
| cache／fraction | native cache拒絕；fraction傳入父Dataset並只作用train；val不抽樣。父cache僅labels discovery仍可生成，不等於啟用image cache。 |
| workers／seed_worker | 不自行建立固定rng；augmentation使用每worker np.random，沿用torch.initial_seed→numpy/random的官方seed_worker。spawn2workers兩次完整loader相等、worker seed與增強序列不同；真訓練workers2。不是不同worker數也逐值相等的保證。 |
| AMP／GradScaler／optimizer／EMA | 繼承SegmentationTrainer/BaseTrainer，不重寫optimizer step、preprocess_batch或EMA。新增train report amp_enabled/ema_updates；真2epoch AMP=True、EMA updates>0。 |
| resume | train_seg optimizer resume拒絕；CV對完成fold/cache有SHA續跑檢查；VLM有自己的完整optimizer/scheduler/RNG checkpoint，test_training驗不中斷等價。 |
| validation ori_shape/ratio_pad/masks | ori_shape真native H/W，resized_shape方形，mask是網路畫布；標準validator在網路座標配對，保存JSON時才用原圖metadata。兩種非方形、fast quarter-mask與native處理的perfect predictions，box/mask十個IoU門檻TP全true、AP>0.99。不是以訓練後模型預測冒充oracle。 |
| retina_masks／mask polygon轉換 | 標準推論強制True，保留native尺寸mask再按pixel-cell轉多邊形；minarea/simplify/clip設定化。test_segmentation、topology tests。 |
| ProbabilityPredictor.construct_result | 繞過binary閾值以保留機率；postNMS Nx(6+proto.channels)明確檢查，xyxy/conf/class/coeff欄位。test_probability_predictor對官方native處理及3/4ch真模型比較。 |
| 上採樣／ROI／TTA／ensemble | 保留官方gcd/scale_masks lattice；每次一張native plane。獨立dense oracle核對ROI、位移/空值、漏視角0投票、cache往返；新增非對稱翻轉oracle，避免只測翻兩次的錯誤對稱。 |
| NF4／device_map／vision | load_official核對官方revision、未預量化config、4bit模組數、全部CUDA、vision非量化；既有VLM smoke檢查，無CPU offload默默降級。 |
| PEFT wrapper／LoRA scope | 只注入language_model配置的suffix；qwen_sparse_loss用get_base_model().model保留已注入層，繞過大詞表全序列logits。sparse loss數值/gradient與標準CE對照、adapter確實改變。 |
| 手動causal loss／ignore labels | labels向右對齊，僅有標籤位置建logits；無標籤拒絕、loss FP32、use_cache=False。test_text_pipeline同時驗loss及gradient；變異shift被殺。 |
| checkpointing／dropout／eval／RNG | non-reentrant GC；train/eval切換與validation RNG隔離、裁切擾動只train。test_training含dropout、部分累積、洗牌、optimizer/scheduler/RNG續訓。 |
| prompt／processor／裁切 | messages/paired_crops為共用入口；新真2B測prompt token prefix、兩張pixel_values/image_grid_thw逐值相等，僅assistant答案追加；刻意crop_jitter另有seed測試。 |
| generate／padding／attention_mask | decoder left padding，完整processor batch傳generate，僅decode新增tokens。異長度batch與逐筆greedy一致；consensus sampling/beam與representative池測試。 |
| adapter保存／重載／best | precision對齊修正+真logit reload；checkpoint_index與明確best/last選擇、全量/seeded validation scope有回歸。多GPU/DDP/FSDP與跨版本optimizer遷移沒有實測，不能由單GPU測試推論支持。 |

## 單行變異：12個不同函式

`python scripts/mutation_audit.py --root D:/aicup-solar/runs/<new-name>`。每項複製production package到獨立目錄，pytest覆寫pythonpath指向副本；正式碼不被變異，所有變異副本留資料碟作證。只將pytest exit1且有failed算殺死，collection/import錯誤不算。

| 函式 | 單行改壞 | 首次／補測後 |
| --- | --- | --- |
| repair_polygon | 移除make_valid | 殺死／殺死 |
| clip_polygon | 寬高對調 | 殺死／殺死 |
| polygon_iou | intersection改union | 殺死／殺死 |
| polygons_to_mask | 中心x+0.5改+1.5 | 殺死／殺死 |
| placeholder_greedy_iou | ≥改> | 存活／殺死；新增IoU=1邊界 |
| placeholder_detection_f1 | 移除乘2 | 殺死／殺死 |
| weighted_total | 移除權重和正規化 | 存活／殺死；新增不等權手算 |
| grouped_folds | group_id改sample_id | 殺死／殺死 |
| undo_flip | 水平改垂直軸 | 存活／殺死；非對稱手算oracle |
| add_rois | 累加改覆寫 | 殺死／殺死 |
| labeled_causal_loss | hidden前一位置改後一位置 | 殺死／殺死 |
| validate_predictions | 長度>上限改≥ | 存活／殺死；恰好上限應通過 |

初次8/12，補測後12/12；完整replacement/exit/time在collaboration/evidence/wp6-mutations-{initial,final}.json。中間一次重跑weighted_total測試尚未補到，仍失敗；最終complete版本全部exit1且有斷言失敗。這不是廣義mutation coverage：只驗這12個選定變異。

## 實跑

Windows新增與受影響慢測12 passed、32 deselected、165.08秒（`.codex-logs/wp6-a-slow.log/xml`），包含spawn7.65秒、真2B重載13.43秒、AMP/EMA/workers/close_mosaic15.05秒、OOF26.61秒、VLM續訓32.50秒、原生mask/新增強/標準polygon/機率對照/整合匯出及共識。其後只增加fast-validator與polygon比較的一般測試，沒有變更這些慢測的實作。新增framework契約一般測試14 passed、3 deselected。舊BERTScore慢測本段未重跑；兩個WSL一般回歸在WP6收尾時再跑最終版本。

## 操作紀錄與限制

初次validator oracle漏傳上游新必要欄位im_name，測試報KeyError；補齊後測AP。一次原始碼查讀未透過conda activation，Ultralytics回報更新使用者AppData的settings schema（既有值保留）；這超出工單範圍，沒有臆測舊內容回寫。後續全部框架執行透過既有conda環境，其YOLO_CONFIG_DIR在資料碟，避免重犯。未下載資料集或新增框架依賴。
