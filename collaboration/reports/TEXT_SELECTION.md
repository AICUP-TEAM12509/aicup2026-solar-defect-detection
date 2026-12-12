# WP8 C：真實BERTScore選句驗證

**只證明本地代理目標，不知道官方參考句／成因，也不能證明官方最佳句。** 舊加權平均pairwise medoid不一定最大化max-over-references期望。以明示的4句抽樣代理驗證後，7類有4類嚴格次佳，已更新選句；其他3類保留。沒有啟用低信心minimax fallback。

本輪重算全部129×129=16641對：bert-base-chinese、第8層、lang=zh、rescale=True、IDF=False。實跑載入約6秒、配對約2.7秒（單次確切耗時在evidence/wp8-text.json）；與原矩陣最大差5.36e-7。pipeline仍讀原本釘定的矩陣，並記其SHA256及訓練manifest SHA；真實模型重算用來驗證其效用值，沒有悄悄改掉快取。句子、選句對照與minimax句僅在資料碟audit-wp8/text-selection-private.json；git只有統計和程式。

## 明確定義「期望」

官方參考集未公開，不能估出官方真正的候選期望。這裡定義一個**本地假設**：對同成因其他訓練句，按實例頻率IID抽k句、有放回；移除候選句的**全部副本**，防止連續影格重複原句造成自我命中。對抽到的參考句取最高BERTScore。不是假設官方就是4句，也不把訓練句頻率說成官方參考分布。

排序分數s_j、累積機率F_j後，精確計算 `U_k(c)=sum s_j*(F_j^k-F_(j-1)^k)`，不用Monte Carlo。每成因枚舉所有候選，選最大U；1e-6內同分保留舊medoid，否則以平均相似度破同分再固定字典序。僅一種句子無法leave-self-out，函式會回退唯一句並不宣稱有留出證據。

`configs/pipeline.yaml: reason_selection.reference_count=4` 是可見的本地策略參數；官方參考未知，因此同時報k=1/2/4/8敏感度。完整其他句全池取max也有測量，但它只會偏好一對近義句，在少量參考情境反而可能較差，沒有用它作最終策略。

| 成因 | 舊U4 | 選後U4 | 是否換句 |
| --- | ---: | ---: | --- |
| crack/conductive | .625924 | .652547 | 是 |
| crack/surface | .662720 | .662720 | 否 |
| crack/impact | .661997 | .708457 | 是 |
| hotspot/panel_break | .685502 | .685502 | 否 |
| hotspot/internal | .671378 | .671378 | 否 |
| hotspot/diode | .621536 | .645952 | 是 |
| hotspot/cell_crack | .708521 | .731475 | 是 |

七個成因U_k的調和平均（假設每類皆配對成功）：

| k | 舊句 | 固定U4所選句 | 各k各自最佳 |
| ---: | ---: | ---: | ---: |
| 1 | .587302 | .597859 | .601228 |
| 2 | .626867 | .640735 | .641477 |
| 4 | .661268 | .678533 | .678533 |
| 8 | .688639 | .708283 | .711732 |

k4代理按官方線性換算約.903170→.946333，但這**不是OOF文字實得分**，也不是對隱藏參考的保證。若直接以包含候選自身的全部訓練句作參考，所有候選都有幾乎1的自我命中，根本無法辨識哪句較好。

## 猜錯成因的代價

以下表格為真實BERTScore，列是真實代理成因，欄為輸出該成因代表句。參考為該類所有其他不同句，排除候選原句；這是**已知完整參考池**的診斷，與上方抽4句的期望目標不同。新舊完整表、包含自我命中的對照表與敏感度在evidence/wp8-text.json。

crack：

| 真實／輸出 | conductive | surface | impact |
| --- | ---: | ---: | ---: |
| conductive | .812671 | .529867 | .377549 |
| surface | .528430 | .712023 | .419392 |
| impact | .418246 | .536496 | .716544 |

hotspot：

| 真實／輸出 | panel_break | internal | diode | cell_crack |
| --- | ---: | ---: | ---: | ---: |
| panel_break | .719867 | .678138 | .445780 | .600932 |
| internal | .703670 | .746613 | .461183 | .534552 |
| diode | .443311 | .433899 | .766046 | .461380 |
| cell_crack | .801736 | .611179 | .419266 | .778083 |

錯分並非統一扣分，方向也不對稱。例：panel_break句對cell_crack仍可達.801736，diode句對cell_crack僅.419266。不能把分類accuracy直接視為文字分數。

## Minimax的條件建議

在每種異常的所有訓練候選中，枚舉最大化「各成因完整其他句池max分數的最小值」。crack選到surface來源句，三類分數[.529867,.712023,.536496]，worst=.529867，raw=.581885；hotspot選到internal來源句，四類[.596278,.736031,.542762,.507425]，worst=.507425，raw=.584038。兩者共同7類調和raw=.583113，換算F1_TEXT=.707782，**前提是每類GT都有配對**。

僅作說明：假設各成因分類正確率相同、猜錯均分其他類，使用上表估算固定句與分類器的交叉點約crack40.84%、hotspot19.18%。這不是softmax信心門檻，也不是測量到的分類器校準；不能直接把.4084/.1918填入pipeline。

**建議暫不預設fallback。** 先改善異常定位／分類的跨組召回，並在訓練折內校準cause信心，再比較可靠性區間的實際文字效用。既有OOF最佳表（定位門檻EO.1/IR.3）的匹配數：crack conductive18、surface0、impact8；hotspot panel_break1、internal162、diode0、cell_crack0。三種代理成因完全沒有配對成功，任何選句／fallback都無法單獨把這份輸出的F1_TEXT從0救回來。

## 重現

```powershell
conda run --no-capture-output -n aicup-solar python -I scripts/validate_reason_selection.py --verify-live --reference-count 4
conda run -n aicup-solar python -m pytest -q tests/test_max_reference_selection.py
```

7項合成測試包含平均medoid與max-reference不同的反例、k1/2/4完整枚舉核對CDF期望、移除重複候選、同分保留舊句、pipeline實際呼叫新策略。另以真實矩陣檢查各選句在live效用下均距最佳≤1e-6。A版本完整雙次提交SHA相等的結論屬A版本；C更新代表句後不主張提交內容仍是同一hash。

C更新後私有模型／官方匯出慢測以-I重跑：1passed，12.31秒（兩張實際推論，其餘1390張空key，僅接線測試）。未重跑C版本全1392張雙次；C的文字選擇由固定矩陣、固定資料與穩定排序計算，對調輸入順序的測試通過。
