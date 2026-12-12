# WP10 B：合成比例驗證

沿用WP9 source與匿名排序70/30代理，絕不稱時間切分。每折校準與生成只使用該折train group，完整留出整個group；代理則只使用各group前70%匿名影格的圖與統計。輸入EO192×320、IR96×160，margin.25、ResNet34官方torchvision預訓練、AdamW lr5e-4、OneCycle、batch64、workers4，與WP9基準相同。全部新tag，GPU每次檢查至少12000MiB空閒，不終止其他程序。

0/25/50/75%是每次抽樣來自生成池的機率，保留30%正例抽樣率；生成池為每訓練group隨機64個正常模組，各生成一正一負，所有比例共用相同池。其餘實例來自該折真實資料。seed42+case序號。小預算3epochs×100iter；完整12×300。

synthetic-only的正例全合成；負例一半為程序硬負例、一半為乾淨原正常。訓練圖只允許整張沒有任何真實異常的影格，參數只看其正常統計，不用真實異常像素、周邊或全圖CDF。排除的group會記在excluded_unclean_groups；程式不偷補異常影格。這仍有工單提供的瑕疵形態先驗，不是無先驗的異常概念發現。

每case模型記錄manifest、train/validation indices SHA、生成器SHA、生成池SHA、實際train group與比例；統計檔與權重不進git。Windows worker從固定原始碼快照載入，修改repo不改動正在跑的實驗。完成權重身份不符即拒絕，不覆蓋；未完成case可重跑，沒有epoch optimizer續訓。

0%抽樣與弱增強逐位元對照舊Crops通過。synthetic-only測試用255像素模擬真實異常、只允許正常與生成值，確認不會讀該正例。其他生成／快照測試見A。

篩選政策：同小預算0%對照，來源macro AP至少+.05、代理AP下降不超過.01，挑來源AP最高者完整確認。完整採用判準照工單：對WP9完整baseline，來源macro AP至少+.10（EO>=.601586；IR>=.789876），代理AP下降<=.01。R90/AUC同時回報，不把AP當官方TIoU。選參報分共用這些驗證，屬探索性結果，沒有多seed或獨立新場景估計。

IR 25%與50%皆過篩選；原則上先確認AP最高的25%，另追加AP僅低.0086、R90較高的50%作有取捨的次佳確認。這是額外探索，所有結果都保留，不只報勝者。EO沒有方法過小預算篩選，不做沒有支持的完整預算擴張。

開發檢查發現v1兩項型態規格缺口：IR string固定中段且只有一向；EO fragment與radial是相同畫法。v2改為IR兩向／三段位置與EO局部不規則碎裂塊，新增測試。v1不中途終止、不覆蓋，保留為歷史結果；IR/EO所有受影響的非零比例以新v2 tag重跑，0%不涉及生成器可共用。最終候選只從v2選。這些修正依程序規格與正常訓練預覽，不使用測試圖。

```powershell
conda run -n aicup-solar python -I scripts/run_generated_screen.py
conda run -n aicup-solar python -I scripts/run_generated_screen.py --revision v2 --recipes r25 r50 r75 only
conda run -n aicup-solar python -I scripts/run_generated_confirm.py --modality IR --recipe r25 --revision v2
```

第三行只是確認入口示例，實際recipe必須依完整screen結果決定，不把示例當成已確認勝出。所有GPU指令串行執行。

## 結果與採用結論

完整表在WP10_RESULTS.md，含每來源AP/AUC/R90及macro；evidence/wp10-screen-v1.json、wp10-screen-v2.json與wp10-confirm.json保留模型SHA、生成池來源與校準資訊。v2與不受影響的0%為主表，v1僅歷史。

EO 0%來源macroAP .625853；25% .629980只有+.004127，不過篩選；50/75%及synthetic-only更差。EO沒有進完整預算，不更換模型。

IR小預算0%為.613692；25% .769919、代理.995259；50% .761307、代理.986934，均進完整確認。完整25%來源macroAP .658794、代理.994573，來源相對WP9基準-.031083；完整50%的結果見主表，也沒有達到+.10。**沒有採用的合成模型，不產生全資料refit。** 小預算結果不能當完整改善。

synthetic-only v2小預算EO來源AP .281079／代理.155013，IR .262673／.136872；它包含正常來源校準與程序先驗，不能從此推論所有合成策略無效。它與混合版不只少了真實正例，參數也改由正常統計，這是「完全不看真實異常」的保守定義，不能把落差全歸因於真實正例本身。

生成池按group等量、真實池按模組抽樣，所以比例也改變群組曝光；尚未拆解重採樣與畫法的獨立貢獻。參數是整模組代理，局部渲染與真實缺陷仍有差距；完整預算退步的原因未經消融證明，不武斷稱為某一種過擬合。

v1十組、v2八組小預算共81個模型，IR完整兩組10個模型，全部最後命令exit0；v2所有生成池涵蓋允許的訓練group，無偷偷補留出影像。synthetic-only缺口由各case明列，沒有隱藏。權重、生成圖片與逐實例資料皆留D碟。v2預覽已更新同一previews資料夾，並再次載入檢視EO G04。模型訓練時間與生成時間不同，report.seconds不包含池生成，不當完整實驗工時。
