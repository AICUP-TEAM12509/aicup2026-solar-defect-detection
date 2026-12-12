# WP9／WP9b 收尾

WP9b四段已完成，三份probe完整1392張、官方check通過，沒有上傳；數量及SHA在LB_FEEDBACK.md與evidence/wp9b-probes.json，最後再次讀檔核對hash未變。WP9 A–E實驗、失敗、限制分別在WP9_VALIDATION、WP9_EXPERIMENTS、WP9_CALIBRATION、WP9_CROSS_MODAL、WP9_CAUSES。

## 實際驗證

- Windows一般pytest：225 passed、16 deselected、4 warnings，24.79秒，exit0。
- 受影響的主線私有資料慢測：python -I -m pytest -q -m slow tests/test_module_pipeline_integration.py，1 passed／10.79秒，exit0。
- 新候選實際載入三個新權重、每模態一張test smoke：官方checker exit0，1392 keys、1390空影像、193物件（normal183、crack5、hotspot5）。這只是接線，不是完整候選提交；未人工看圖／改個別結果。
- check_env：FP32與autocast FP16真實CUDA forward/backward PASS，exit0。
- 主線pipeline.yaml沒有diff；split及代表句設定與候選逐欄比較相等。沒有新增依賴，環境鎖檔無需變更。本輪未重跑WSL或實際Colab。
- 各段commit前執行python -I scripts/check_private_assets.py；原始資料、reason句子及kit沒有進git。

完整數字、模型SHA與smoke hash在evidence/wp9-closeout.json；私有log及輸出保留D:/aicup-solar/runs/wp9與wp7/submissions。

## 供審查的設定

configs/pipeline.wp9.yaml可直接給pipeline.py test --config。EO為wp9-final-swap-v1、IR為wp9-final-relative-v1，成因為wp9-cause-corrected-relative-v1；檔名在配置中明列D碟完整路徑。二元模型各自用全部29905／26701模組重訓，final沒有留驗證資料，AP/AUC為null，沒有把訓練集分數冒充驗證。

這是C的最差驗證情境偏好：EO門檻.000845112488605082、IR .0003416283580008894，跨模態先驗關閉，代表句不改。候選犧牲匿名代理，沒有全面勝出；不能承諾Public提升或維持文字滿分。主線預設由協調者驗收後決定，沒有被改動。

## 還不知道／沒有做

真正時間順序不存在，依使用者同意只跑匿名排序代理；沒有補猜。沒有多seed顯著性估計，沒有獨立的新場景測試集，選參報分不是巢狀獨立估計。IR跨場景問題尚未解決，候選只是有量測支持的取捨。成因relative相對同預算baseline的獨立消融未做，來源缺成因仍明顯失敗。跨模態只驗證訓練GT幾何上的EO→IR先驗，沒有部署或反向融合。

新WP9候選沒有跑完1392張完整test推論，也沒有新的Public成績；三份WP9b probe則完整產生且check通過。沒有上傳任何檔案或push。長指令都已取得完成exit code；D的G03中途程序消失後從頭重跑，沒有冒稱epoch續訓。
