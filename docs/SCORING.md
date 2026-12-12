# WP7 評分契約與測試

競賽規則與繳交階段見 [COMPETITION.md](COMPETITION.md)，實際 JSON 格式與上傳前檢查見 [SUBMISSION.md](SUBMISSION.md)。排行榜提交方式與 kit FAQ 存在來源差異，請依 COMPETITION.md 的衝突紀錄追蹤最新公告。

程式為本專案重新實作的official_scoring.py，沒有複製或提交kit程式／原文。依本機README第5–8節及FAQ核對；定位程序可完整重現公布規則。正式成因類別、參考描述、Public/Private清單不公開，**本地文字分數不是排行榜精確值**。

## 定位

同圖同類別分開計算。GT先以交集面積最大者（相同取較前預測）給recall：IoU乘GT被覆蓋比例；不是用IoU最大者。預測以最大交集GT（同分較前GT）給precision：IoU再扣預測覆蓋其他同類GT但不在所選GT內的聯集面積比例。同一GT的多預測只保留最高precision，同分最前者；recall不受這次去重影響。

全subset先加總再除GT／預測總數，無效框仍計分母；各類F1再對有GT或預測的類別平均。兩邊都無該類才略過。幾何使用Shapely2.x、2點對角矩形、invalid→buffer(0)、零面積不得分；不裁切越界範圍。未使用原geometry.make_valid來替代官方政策。

文字配對獨立於上述precision去重：同圖同異常類，IoU≥0.5，按IoU降序、GT順序、預測順序貪婪一對一；solar_panel不配對。

## 文字

None／缺漏／str.strip後空白的候選分數為0，不呼叫BERT。零寬字元不是strip空白，不另清洗。非空候選對成因群全部參考句取rescale F1最大值；非有限結果改0，負值保留。每群只平均配對成功GT，漏配GT不記0；但subset中出現的任一群完全無配對、或群均值≤0，raw即0。其他情況取群均值的調和平均；最後才clip((raw−0.30)/0.40,0,1)。沒有異常GT則文字0。

總分用未四捨五入值算0.7定位+0.3文字；另輸出F1_TIoU、F1_TEXT及三個TIoU類別欄位，明細round到6位，保留unrounded與逐圖/逐類別結果。

## README算例對照

測試只含獨立構造的比例幾何／數字，不含訓練標註或reason原句；座標按比例縮放仍保持算例數值。

| 算例／邊界 | 測試／結果 |
| --- | --- |
| 定位主算例 | test_readme_localization_worked_example；recall .64/.4，precision .8/0/.32，F1_crack≈.4346 |
| 再加無效預測 | test_readme_localization_invalid_prediction_example；.364 |
| 交集平手、非IoU選擇、去重不影響recall | test_intersection_tie_not_iou_and_precision_dedup |
| 其他GT聯集不能重複扣、IoU平手順序 | test_other_gt_penalty_uses_union_and_matching_tie_order |
| 單邊類別／無效唯一預測／空subset | test_missing_class_invalid_only_and_subset_rules |
| 文字一般算例 | test_readme_text_general_example；raw .525、F1_TEXT .5625 |
| 某群全漏配 | test_readme_text_missing_category_example；0 |
| 某群均值非正 | test_readme_text_nonpositive_category_example；0 |
| 調和平均低於下限 | test_readme_text_below_floor_example；raw .28、F1_TEXT 0 |
| 文字換算表七個點 | test_readme_text_rescaling_table |
| strip、零寬保留負數、非有限改0 | test_blank_and_zero_width_keep_negative_and_nonfinite_to_zero |
| 漏配GT不記0、未round算總分 | test_total_uses_unrounded_components_and_unmatched_gt_not_zero |

19項一般測試通過，另實測公開模型的中文合成句identity=1.0、零寬字元−1.2102272511；僅合成句，未把私有reason顯示或寫入git。

## 公開BERT權重與版本

configs/official_scorer.yaml列模型revision及參數；原始權重只在D:/aicup-solar/weights/bert-base-chinese，逐檔SHA在其provenance.json，公開來源／版本摘要見evidence/wp7-scorer.json。套件bert-score0.3.13、transformers5.23.0、torch2.15.0+cu132已在既有Windows鎖檔。官方文件驗過的套件版本不同，跨版本/硬體不能保證小數第6位後完全一致；模型、層數、IDF及baseline設定相同。

離線模型路徑不等於BERTScore內建baseline名稱，故程式明訂套件內zh/bert-base-chinese.tsv作baseline_path，避免搜尋錯檔。不載入下載的pickle，僅safetensors。C–F用本地matrix避免相同候選重複跑BERT；原句／129×129 matrix均只保留資料碟。

## 代理成因群與限制

ReasonProxy對每個訓練折的reason做平均連結凝聚分群，距離為1−雙向平均BERTScore、負距離歸0；全異常合計3–8群（不是官方類別）。參考句只取該折訓練句，代表句按訓練出現頻率加權的leave-one-out BERTScore medoid。驗證GT未見句依與各訓練群的加權平均相似度歸類，這只用於定義本地評分代理，**不會在推論時讀測試reason或答案**。數字矩陣可預先計算全部已知訓練句相似度，但各折分群、參考與候選池不取驗證句。

代理群數會做3–8敏感度分析；具體分數在BASELINE.md及資料碟報告。與官方隱藏成因／參考不同，不能拿代理F1_TEXT宣稱精確官方總分。保留原placeholder模組供舊合成測試，正式入口只使用此評分，不把舊placeholder當正式TIoU。
