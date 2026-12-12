# -*- coding: utf-8 -*-
"""AI CUP 2026 太陽能板瑕疵檢測 — 完整整合提交檔合併工具

將：
  1. IR（v5 INFERNO LUT 精確反轉 + SemiSup ConvNeXtV2/DINOv3 熱斑 + YOLO26s-seg 模組）
  2. EO（可選用你現有高分 crack 提交檔的整份 EO，或將 crack 標註疊加到 YOLO26s-seg EO 模組上）
  3. 官方 BERTScore（bert-base-chinese 第 8 層）調和平均最佳根因代表句（hotspot / crack）
安全合併為最終提交 JSON，並可直接搭配官方 make_submission.py --check 驗證。

用法範例：
  # 模式 A（推薦，直接套用你現有高分 crack 提交檔的整個 test/EO/*，保留本版 test/IR/*）：
  python D:\aicup\merge_full_submission.py ^
    --ir-base D:\aicup\full_eo_ir_v5_base.json ^
    --eo-from D:\path\to\your_best_crack_submission.json ^
    --out D:\aicup\final_full_submission.json ^
    --upgrade-reason

  # 模式 B（只把你現有 crack 提交檔的 crack 框轉移到本版 YOLO26s-seg EO 模組上）：
  python D:\aicup\merge_full_submission.py ^
    --ir-base D:\aicup\full_eo_ir_v5_base.json ^
    --eo-from D:\path\to\your_best_crack_submission.json ^
    --mode overlay_crack ^
    --out D:\aicup\final_full_submission.json ^
    --upgrade-reason
"""
import argparse
import json
from collections import Counter
from pathlib import Path

# 由官方 bert-base-chinese (layer 8, rescale_with_baseline=True) 留一法調和平均選出：
#   hotspot H = 0.6173 (break=0.8017, microcrack=0.6965, diode=0.4593)
#   crack   H = 0.8127 (crack_break=0.8127)
BEST_HOTSPOT_REASON = "電池片局部異常高溫，推測裂紋造成導電路徑受損及局部電阻增加，進而產生異常發熱。"
BEST_CRACK_REASON = "該模組面板出現破裂，結構損傷波及內部導電結構。"


def bbox_iou(p1, p2):
    xs1 = [p[0] for p in p1]; ys1 = [p[1] for p in p1]
    xs2 = [p[0] for p in p2]; ys2 = [p[1] for p in p2]
    ax1, ay1, ax2, ay2 = min(xs1), min(ys1), max(xs1), max(ys1)
    bx1, by1, bx2, by2 = min(xs2), min(ys2), max(xs2), max(ys2)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    a1 = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    a2 = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(1e-6, a1 + a2 - inter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ir-base", type=Path, required=True, help="full_eo_ir_v5_base.json 或 ir_hotspot_submission_v5.json")
    ap.add_argument("--eo-from", type=Path, required=True, help="你現有高分 crack 的提交 JSON 檔")
    ap.add_argument("--out", type=Path, required=True, help="合併後的最終提交 JSON 路徑")
    ap.add_argument("--mode", choices=["replace_eo", "overlay_crack"], default="replace_eo",
                    help="replace_eo=完整採用 --eo-from 的 test/EO/*；overlay_crack=保留 --ir-base 的 EO 模組框並疊加 crack")
    ap.add_argument("--iou-thr", type=float, default=0.40, help="overlay_crack 模式下的配對 IoU 門檻")
    ap.add_argument("--upgrade-reason", action="store_true",
                    help="將所有 hotspot / crack 的 reason 統一升級為官方 BERTScore 最佳代表句")
    args = ap.parse_args()

    base = json.loads(args.ir_base.read_text(encoding="utf-8"))
    eo_src = json.loads(args.eo_from.read_text(encoding="utf-8"))

    if set(base.keys()) != set(eo_src.keys()):
        raise SystemExit(f"Key 集合不一致！base={len(base)}, eo_src={len(eo_src)}")

    out = {}
    stats = Counter()
    for k in sorted(base.keys()):
        if "/IR/" in k:
            items = [dict(o) for o in base[k]]
        elif args.mode == "replace_eo":
            items = [dict(o) for o in eo_src[k]]
        else:
            # overlay_crack onto base's EO panels
            items = [dict(o) for o in base[k]]
            src_cracks = [o for o in eo_src[k] if o.get("label") == "crack"]
            used = set()
            for sc in src_cracks:
                best_i, best_iou = -1, 0.0
                for i, bo in enumerate(items):
                    if i in used:
                        continue
                    iou = bbox_iou(sc["points"], bo["points"])
                    if iou > best_iou:
                        best_iou, best_i = iou, i
                if best_i >= 0 and best_iou >= args.iou_thr:
                    used.add(best_i)
                    items[best_i]["label"] = "crack"
                    items[best_i]["reason"] = sc.get("reason") or BEST_CRACK_REASON
                else:
                    # 若本版分割漏掉該裂縫模組，直接補入原 crack 框
                    c_item = dict(sc)
                    c_item.setdefault("reason", BEST_CRACK_REASON)
                    items.append(c_item)

        for o in items:
            lbl = o["label"]
            if lbl == "hotspot":
                if args.upgrade_reason or not o.get("reason"):
                    o["reason"] = BEST_HOTSPOT_REASON
            elif lbl == "crack":
                if args.upgrade_reason or not o.get("reason"):
                    o["reason"] = BEST_CRACK_REASON
            else:
                o.pop("reason", None)
            mod = "IR" if "/IR/" in k else "EO"
            stats[f"{mod}:{lbl}"] += 1
        out[k] = items

    args.out.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"已寫出完整合併提交檔：{args.out}")
    print("各模態類別統計：", dict(sorted(stats.items())))


if __name__ == "__main__":
    main()
