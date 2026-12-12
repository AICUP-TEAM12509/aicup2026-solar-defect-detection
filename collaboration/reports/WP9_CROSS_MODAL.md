# WP9 D：跨模態線索

只讀訓練標註，以全部模組外接範圍正規化質心、雙向最近鄰配對，不使用類別決定配對，也不假設像素對齊。1046影格；EO crack352、IR panel_break199（全部在G04）。

| 最大相對距離 | 配到panel_break | 其中EO crack | 同時滿足全局配置品質的panel_break |
| --- | ---: | ---: | ---: |
| .03 | 159 | 158 | 1 |
| .05 | 162 | 161 | 10 |
| .10 | 162 | 161 | 131 |

.05時配到panel_break的99.38%對應crack，佔全部panel_break的80.90%；同影格隨機位置期望僅29.89個。反向270個配到的crack只有161個panel_break（59.63%），不能把crack直接標成hotspot。全局品質要求至少3模組、數量比>=.8且配對覆蓋>=.8；.05時僅覆蓋10/199。局部關聯強，但不是可靠的整圖配準；而且G04連續影格重複同一物體，199不是199個獨立來源。

因此仍按工單做探索性先驗驗證，而不宣稱映射已可信。EO→IR採target+(1-target)×alpha×EO概率，未配對先驗0；三個距離×六個alpha（0/.001/.01/.1/.5/1）×基準及relative兩個IR模型，共36組，每組完整跑A兩種驗證。只用GT模組幾何，是分類隔離驗證，不含預測模組配對誤差。沒有部署融合。

兩模態都排除驗證group：EO原本沒有G02/G03異常來源模型，額外訓練兩個EO swap、12×300、batch64、新tag wp9-cross-swap-v1，不能用全資料EO模型洩漏。每個權重與npz核對manifest、train_groups、驗證rows及標籤，公開數值與hash在evidence/wp9-cross-validation.json。匿名代理仍不是真實時間切分。

| IR基底／方法 | 來源macro AP/AUC/R90 | 代理AP/AUC/R90 |
| --- | --- | --- |
| baseline無先驗 | .689876/.953740/.491947 | .996017/.999946/1 |
| baseline最高來源AP（d=.03,a=.1） | .725233/.956100/.453631 | .994515/.999914/.985401 |
| relative無先驗 | .661437/.902261/.345783 | .997597/.999964/1 |
| relative最高來源AP（d=.03,a=.1） | .670626/.894352/.351923 | .996742/.999947/.992701 |

沒有alpha>0同時不降低來源AP、來源R90及代理AP，故不採用。不能只看最高AP。全部36組明細在evidence，沒有用測試集決定強度。反向IR→EO未做，因IR其他成因不代表可見裂痕，且目前單來源關聯不足以支持部署。

修正新先驗helper的浮點消去：原1-(1-target)*(1-alpha*prior)會讓極小float32概率在alpha0時變0；改float64穩定形式，上述alpha0逐組確認完全重現原指標。8項合成測試通過，涵蓋正常來源排除、幾何配對及極小概率。

執行中斷後發現G03程序不存在，原log停在epoch7；保留G02完成品，G03從頭重跑，沒有冒稱epoch續訓。最後兩個模型及CPU驗證均exit0，沒有終止其他專案程序。

```powershell
conda run -n aicup-solar python -I scripts/analyze_cross_modal.py
conda run -n aicup-solar python -I scripts/train_cross_modal_sources.py
conda run -n aicup-solar python -I scripts/validate_cross_modal.py
```
