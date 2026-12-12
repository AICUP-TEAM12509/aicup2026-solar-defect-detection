# WP6：外部資料與預訓練調查

查詢日期：**2026-11-16（Asia/Taipei）**。僅讀作者資料頁、官方模型卡、README、授權頁及論文，**本段未下載資料集或新權重**。數量及標註依發布者敘述，未逐檔核實。本文取代WP1的歷史調查；硬體量測另見本專案文件。

結論：優先供協調者評估PVMD、MSPS、PV_EL_HDR_BW_Test_DB，分別提供熱影像分類、EL像素mask及損傷文字。沒有一個可直接當作本比賽完整實例／根因真值。官方RGB/IR不保證對齊，先各自建立基線；4ch只保留為已配準資料的研究選項。

## 比賽規則及待確認問題

已讀COMPETITION.md第4節：可用額外影像、公開資料集、預訓練模型、自製資料，報告須列名稱、來源、授權及用途；禁止人工標註／修改測試資料及結果。第8節的官方資料NDA另須遵守，第三方模型開源不代表可以公開比賽影像。

尚未明寫的問題，請協調者向主辦確認；本輪沒有寄信或自行認定允許：

1. 外部文字、教師VLM合成描述、翻譯／生成增強是否可用？有何來源、揭露或生成模型限制？
2. 有獎金及程式／權重交付時，NC／SA資料可否參賽？主辦同意不能取代原權利人授權，衍生物交付也須向權利人確認。
3. 外部資料／權重有無發布時間截止、近重複／競賽測試集重疊排除及外部benchmark test split使用限制？
4. 能否用官方測試影像做自監督、pseudo-label或transductive訓練？禁止人工修改不等於已允許自動訓練，未確認前只使用官方訓練資料。
5. 程式及權重交付是私下審查還是須公開？如何兼顧資料NDA、Ultralytics AGPL及第三方NC/SA？發布管道問主辦，再散布／授權相容性問權利人，不能互相代替。

## 有明確資料授權的PV資料

以下五項均在2026-11-16查核作者／資料發布頁的**資料授權**。明確不等於已核准參賽。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)要求署名、連結條款及標示修改；[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)另有非商業及相同方式分享限制。

| 名稱與一手來源 | 數量／模態 | 標註 | 授權與用途判斷 |
| --- | --- | --- | --- |
| **PVMD**：[Mendeley 10.17632/5ssmfpgrpc.1](https://data.mendeley.com/datasets/5ssmfpgrpc/1) | 1000張thermal，三資料夾350/350/300 | 分類Hotspots/Cracks/Shadings；未宣稱有框、mask或文字 | 資料頁Licence明示**CC BY 4.0**。可研究熱模態分類預訓練；包含增強影像，須追查原圖群組防近重複跨折。不能把分類標籤當定位真值。 |
| **MSPS**：[作者README](https://github.com/wch313/MSPS-Dataset)、[Zenodo 10.5281/zenodo.21549573](https://zenodo.org/records/21549573) | 1500張640×590 EL；發布split1000/500 | 二元語意分割像素mask，非逐實例根因文字 | 作者README明示**CC BY 4.0**及引用要求。可研究細裂紋／少前景mask預訓練；EL與戶外RGB/thermal有域差，連通區不必等於官方實例。 |
| **PV_EL_HDR_BW_Test_DB**：[Mendeley 10.17632/pxyzzkbs4b.1](https://data.mendeley.com/datasets/pxyzzkbs4b/1) | 84種逐步損傷狀態×3＝252張：可見HDR、近紅外EL、近紅外黑白 | CSV電性量測、類別／定性損傷文字；未宣稱實例框／mask | 正文及Licence明示**CC BY 4.0**。有文字研究價值，但同cell逐步破壞須整組切分，不能視為252個獨立樣本；近紅外／EL不是熱紅外。 |
| **ELPV**：[作者README](https://github.com/zae-bayern/elpv-dataset) | 2624個300×300灰階EL crops，44模組 | 瑕疵機率0–1、mono/poly類型；無缺陷實例mask／根因文字 | 影像**CC BY-NC-SA 4.0**，配套程式才是Apache-2.0。暫緩用於獎金競賽／衍生交付，先取得用途確認。 |
| **DeepSolarEye／Solar Panel Soiling Image Dataset**：[作者專案頁](https://deep-solar-eye.github.io/) | 45754張RGB面板影像 | 功率損失連續值、日照／時間；弱監督定位，無逐實例定位真值 | 作者頁CC連結實際指向[**CC BY-NC-SA 2.0**](https://creativecommons.org/licenses/by-nc-sa/2.0/)。NC/SA待確認；五秒連拍、設備少，近重複與背景洩漏風險高。 |

未列入可用清單：[InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules) repo雖有MIT LICENSE，但Software條款與影像單獨許可尚未釐清；[PVEL-AD](https://github.com/binyisu/PVEL-AD)未查到足以確認競賽／再散布的完整資料條款；[Zenodo 14644158熱影像彙整](https://zenodo.org/records/14644158)來自五來源，License欄未解析出條款，上游授權鏈未確認。只見轉載者Roboflow/Kaggle license而無原始權利鏈者亦不推薦。論文Open Access不自動等於所有附帶影像同授權。

## 預訓練權重

逐一核對指定模型，不把家族名稱當全部衍生版授權。未在C下載或比較品質；採用時保存revision、SHA256、模型卡／條款、訓練來源及用途。

| 選項／一手來源 | 查得授權 | 適用與限制 |
| --- | --- | --- |
| [YOLO11-seg n/s等官方權重](https://docs.ultralytics.com/models/yolo11/) | 官方明示模型**AGPL-3.0／Enterprise**，非Apache/MIT | 現有接線最快；先RGB/IR各自訓練。學生競賽不代表可忽略AGPL，須釐清交付要求。 |
| [SAM2／SAM2.1 Hiera tiny/small](https://github.com/facebookresearch/sam2#license) | README明示checkpoint及training code **Apache-2.0**；可選cc_torch另有條款 | 可研究自動框提示後修邊或mask teacher；不是完整類別偵測器，不可人工點測試圖。 |
| [DINOv2原始ViT-S/14、B/14等backbone](https://github.com/facebookresearch/dinov2#license) | 原始DINOv2 code／weights **Apache-2.0** | 可接分割head或作凍結特徵基線。**同repo後加Cell-DINO的權重有不同NC授權**，不能一併視為Apache。 |
| 官方[Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)、[4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)、[8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) Instruct | 三張官方模型卡逐一列**Apache-2.0** | 保留官方原始權重載入時NF4為預設，社群預量化版僅作比較。先代表句/2B，再依validation改善試4B；8B看顯存與總工時。A已修adapter精度重載，舊BF16推論數字不可直接沿用。 |
| 紅外小目標：[官方ADGNet checkpoint卡](https://huggingface.co/iLearn-Lab/MM26-ADGNet)、[官方程式LICENSE](https://github.com/iLearn-Lab/MM26-ADGNet/blob/main/LICENSE) | 模型卡列**Apache-2.0**；提供IRSTD-1K／NUDT-SIRST／SIRST checkpoint | 熱背景抑制研究選項，非PV預訓練或直接可插拔YOLO backbone；需CLIP文字encoder與prompt，上游資料／依賴另查。優先級低於同模態PV資料。 |

[InfMAE官方](https://github.com/liufangcen/InfMAE#license)有紅外預訓練checkpoint，但README只明示程式供非商業研究，完整checkpoint競賽許可未確認，**不列入授權乾淨推薦**。thermal專用不等於一定比RGB預訓練更好。

## 多通道初始化：來源與建議分開

只適用已配準並明訂尺度／順序的頻帶；不修復RGB/IR座標差。本輪只調查，未改現有初始化策略。

1. **保留RGB、額外通道隨機**：[Perez等2017 Stanford報告§5](https://cs231n.stanford.edu/reports/2017/pdfs/319.pdf)比較按RGB統計取截斷常態與mean-init。這是學生研究報告、衛星貧困指標任務，不是PV證據。鎖定Ultralytics實際是移植RGB、其餘保留建構隨機值（DUAL_MODAL.md），不等同該報告的取樣分布。
2. **額外通道取RGB kernel逐位置平均**：同報告的same-init，可令W_IR=(W_R+W_G+W_B)/3，再微調；其結果不能解讀成額外頻帶必然較佳。
3. **重複並縮放**：[Corley等論文§2註3](https://arxiv.org/pdf/2305.13456)明述RGB filter重複給多光譜；[timm官方adapt_input_conv](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/_manipulate.py)再乘base_chans/C。3→4時重複／截到4通道並乘3/4，原RGB權重也會改，與只新增IR取均值不同。
4. **新增通道置零**：本專案提出的保守工程對照，非冒稱上述文獻建議。保留RGB、W_IR=0，第一個forward保持原RGB響應；再學IR，是否需warmup或不同LR由group CV決定。

Corley等亦強調resize及normalization影響遷移，先固定模態尺度與物理意義。單一IR複製成三通道時，等價單通道filter是RGB filter求和而非直接平均；偽彩色只改色盤，並非新增物理測量或配準。上述方法要消融，不能預定最優。

## 書面建議與查詢限制

先取得官方原圖／標註／evaluation kit，建RGB及IR各自分組CV。若要外部資料，PVMD貼近thermal但只有分類；MSPS有mask但EL域差大；PV_EL_HDR_BW有文字但樣本高度相關。只用來源允許的訓練部分、記錄用途，不直接映射官方類別。ELPV／DeepSolarEye等NC/SA用途先等確認。以上是實驗建議，沒有品質提升或參賽許可保證，下載決策交協調者。

未查壓縮檔內部、實際下載可用性或影像去重。Zenodo 21549573 API本工具無法讀取，MSPS授權由作者README明文確認；CVF PDF曾403，改讀作者arXiv2305.13456；Qwen4B獨立LICENSE路徑404，授權依官方卡metadata記錄。未接受NDA、未取得官方資料、未寄信給主辦或作者。
