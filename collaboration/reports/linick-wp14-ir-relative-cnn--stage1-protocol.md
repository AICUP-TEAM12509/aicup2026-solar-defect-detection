# WP14 第一階段固定協議

owner linick；任務 `linick-wp14-ir-relative-cnn`。本文件記錄執行前的規格，不是實驗結果。設定以 `configs/experiments/linick-wp14-stage1.json` 為準。

協調者已確認：內層校準只用1 seed；外層完整階段用3 seed；固定三折上色結果為主判準，配對差的sample SD採ddof=1，平均差需大於2SD；來源留出只需平均差≥0；灰階不退步超過.02。第一階段先單seed固定三折，有正向上色訊號才開第二階段，總GPU上限8小時。

本階段只做主變體relative_palette及WP7設定ResNet34對照。兩者均12epoch×300iterations、batch64、AdamW lr5e-4、OneCycle、AMP、96×160 margin.25、四翻轉平均logit。原始GT的所有module標註均保留，二元標籤不改。baseline使用既有mc.augment，主變體重算後的五通道只再做共同翻轉／透視擾動，避免相對通道未隨RGB gamma變化而失真。這是整個主變體的比較，不能當成只改一項的因果消融。

外層為既有三個固定group折。每次只用外層剩下的兩個group折互相當內層訓練／驗證，內層seed42，三個「只用一個固定fold群組訓練」的模型可跨外層共用。每個variant共3個內層模型＋3個外層模型，兩者合計12模型。外層seed沿既有seed+fold慣例為42/43/44，整組稱base seed42。所有正常group都參與內層門檻分母。inner prediction、outer model、門檻表各自存本地，禁止用外層標籤選門檻。

每個variant的CNN與CNN∪blob8分別在內層選單一機率門檻，目標是gray／INFERNO／MAGMA／HOT的官方hotspot F1等權平均。色盤或外層不單獨調閾值；平手用較高閾值。soft-IoU在既有OOF幾何計算，不重算或微調幾何。第一階段完整列出兩個主變體輸出（單CNN、CNN∪blob8）及三對照（blob8、baseline、baseline∪blob8）；任一事前列出的主變體上色平均高於最強對照才進第二階段，第二階段需對同一固定方法通過正式條件。

色盤以每圖每epoch一次固定seed抽樣：p=.5，五色盤等機率，JPEG整數q60–95均勻；從完整訓練影像重新上色／編解碼，再算classifier_view與相對訊號。不是僅將灰階相對通道跟著RGB上色。CPU離線預算每個epoch的bank，與按圖按epoch線上抽樣等價，不能稱每次crop都獨立抽色盤。所有fold共用不依標籤的影像變換；bank不含跨影像或跨group的特徵統計，因此沒有由此引入留出group訓練。模型只取自己的訓練索引。

top-hat在48×32 canonical網格扣重複結構，除以同圖peak MAD再除8，clip到[0,4]；第二通道是相對同圖、包含180度對稱模組的對應位置亮度中位數與MAD，除8，clip[-4,4]。MAD最低3，不用GT挑正常參考；context填0，對齊margin裁切內框。額外conv通道權重0，mean0/std1，初始logit與RGB網路相等有測試。blob8對照的少模組fallback保持既有固定值；不把此歷史常數的全訓練擬合宣稱為新無偏估計。

驗證上色為INFERNO/MAGMA/HOT，JPEG q90。現有OOF幾何的舊訓練commit／權重來源不完整，且內層校準重用這些外部固定幾何，不聲稱分割器在每個內層重新隔離訓練。相對變體與對照使用完全相同的幾何，這是分類分支的隔離比較，非端到端內層重訓證明。

compute只有mock與HTTP契約，未部署本機gateway。依協調者明確授權，直接本機序列GPU執行，驗證compute spec、保存實際process job與每模型秒數，不把mock當證據。每模型開跑前查GPU外部compute PID，遇到佔用就停止，不殺別人程序。8GPU小時以含推論的整個模型程序wall time保守計費，逐iteration／inference batch檢查；中斷的active預算需先核帳才允許重啟。主線、權重、WP11原檔與測試集均不改。
