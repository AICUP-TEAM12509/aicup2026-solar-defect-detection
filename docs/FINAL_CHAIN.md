# 最終候選 gdl 的來源鏈

最終名次看「截止前最後一次有效上傳」的 private 分數，並審查程式碼與技術文件。這份文件記錄目前最佳檔 `submissions/gdl.json` 是怎麼一步步做出來的，以及怎麼驗證。

## 驗證最後一步（已在 2026-11-27 驗過，逐位元相同）

```bash
cd research/scratch_1127
python -I -X utf8 final_build.py gdl_re --eo gcl --ir gsw --add gdp --dry   # 印出 sha 8188e11a
```

`final_build.py` 只做確定性的組合，並檢查：模組數對齊、IR 幾何完全不變、同一模組不被兩個來源重複加入、原本有熱斑的 IR 幀仍有熱斑（TEXT 保護）、原有的成因字串都還在，最後跑官方格式檢查。

## 每一步

| 檔 | 由什麼做成 | 腳本（research/scratch_1127/） | 量測 | sha256 前 16 碼 | 熱斑／裂痕 |
|---|---|---|---|---|---|
| gdl | gcl（EO）＋ gsw（IR 底）＋ gdp 的 171 片新增 | final_build.py `gdl --eo gcl --ir gsw --add gdp` | LB 0.8548557（目前最佳） | `8188e11a9590ed0c` | 1784／63 |
| gcl | gcb，但 EO ≥250 px 的 2137 框改回固定偏差 | mk_gcl.py、big_alt.py | 未單獨上傳（OOF 判優） | `59f6a9c6a5daa586` | 1613／63 |
| gcb | gsw 的 EO 幾何混合修正（<25 px 不動、80–160 px 固定偏差、其餘 CNN），IR 不動 | mk_gcb.py、hyb_sim.py、edge_prof.py、dom_chk.py | LB 0.8496293 | `93c41593a72e9d58` | 1613／63 |
| gdp | gsw ＋ 171 片：達整幀最熱 98%、未標、不在 gxt、熱核心外圍急降 ≥30 | a2grad.py、a2add.py、mk_gdp.py、mk_edit.py | 經 gdc 量測：171 片精確率約 44.5% | `2068c2ca5e37a269` | 1784／63 |
| gsw | g8pw 補回 74 片達 98% 門檻的原熱斑 | swp.py、mk_edit.py | LB 0.8481391 | `44465870607a5826` | 1613／63 |
| g8pw | g8p 刪掉 215 片未達整幀最熱 98% 的彩色熱斑（保留 2 片保護 TEXT） | topx.py、mk_g8pw.py | LB 0.8477667（被刪的約 0% 精確率） | `431050251a4cf250` | 1539／63 |
| g8p | g8 補 97 片多視角一致的彩色熱斑（修正 a7f9b77 後的 IR 視角連結） | 見 SUBMISSION_LOG.md | LB 0.83937 | `630437cf34655bf8` | 1754／63 |
| g8 | gq，六個偵測器放大到 800 推論取平均，換掉 128 片 | 見 SUBMISSION_LOG.md | LB 0.8391 | `19a305dd01bb508c` | 1657／63 |
| gq | gw ＋ 四偵測器替換 − hw 內部 | 見 SUBMISSION_LOG.md | 預估 .838 | `d55d620986812221` | 1657／63 |

更早的檔（gs、gw、a15、vt 等）的做法和每次上傳的判讀在 `docs/SUBMISSION_LOG.md`（`submissions/檔名對照.md` 的副本）。

## 檔案放在哪

- 腳本：`research/scratch_1127/`（研究過程的原始腳本，2026-11-27 從 Claude scratchpad 收進來；多數互相 `exec()` 前一支腳本的前半段，要在同一個資料夾執行）。
- 中間資料（特徵 JSON、編輯清單 `ed_*.json`、npz）：`D:icup-solarrchive\scratch_833bfa02_20261127\`，不進 git（由測試影像算出，且部分很大）。執行腳本前把它們放回腳本同一個資料夾。
- 提交檔：`submissions/`（git 排除）；模型權重與推論快取：`D:/aicup-solar/runs/`。
- 規則：不手動標註、不用測試集調參或偽標籤、不做逐模組的 LB 解碼；門檻只來自外部資料或事先登記的池層級測試。
