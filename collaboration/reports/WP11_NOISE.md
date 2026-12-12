# WP11 A：三 seed 完整預算雜訊底線

seed為42/142/242，實際每來源沿用seed+來源序號；標準差為sample SD（ddof=1）。macro先在各seed內等權平均來源，再跨seed計算SD。

|模態|來源|AP mean±SD|R90 mean±SD|
|---|---|---|---|
|EO|G01|0.033269±0.006354|0.000000±0.000000|
|EO|G04|0.392683±0.320249|0.174194±0.253097|
|EO|G07|1.000000±0.000000|1.000000±0.000000|
|EO|macro|0.475317±0.105177|0.391398±0.084366|
|IR|G01|0.994048±0.010310|0.952381±0.082479|
|IR|G02|0.987444±0.011321|0.973684±0.022942|
|IR|G03|0.258638±0.041758|0.000000±0.000000|
|IR|G04|0.373897±0.192768|0.004630±0.000000|
|IR|macro|0.653507±0.039269|0.482674±0.024475|

完整預算12 epochs×300 iter、batch64，EO192×320／IR96×160、margin.25，原ResNet34與增強。詳細契約見WP11_PROTOCOL.md。
cuDNN benchmark沿用既有True，故SD是三個seed/run的變異，亦包含可能的GPU非決定性；不是純seed效應消融，也不是新場景泛化的信賴區間。
各seed全部來源等權平均；不依結果重挑seed。權重與逐實例機率在D:/aicup-solar/runs/wp11，標籤與影像不進git。

```powershell
conda run -n aicup-solar python -I scripts/wp11_baseline.py
conda run -n aicup-solar python -I scripts/wp11_report_baseline.py
```
