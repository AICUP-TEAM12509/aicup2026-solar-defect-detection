"""Root-cause groups of the training reason sentences.

The organisers' hidden categories are not published. These keyword rules encode
the groups visible in the training sentences; they are only used to train the
cause classifier and to pick which training sentence to output.
"""

CAUSES = {"crack": ["conductive", "surface", "impact"], "hotspot": ["panel_break", "internal", "diode", "cell_crack"]}


def cause(label, text):
    if label == "crack":
        if any(k in text for k in ("衝擊", "撞擊", "外力", "外物")):
            return "impact"
        if any(k in text for k in ("表面", "表層", "外層", "局部", "小面積", "小範圍", "缺損", "缺口")) and "並非" not in text and "不僅" not in text:
            return "surface"
        return "conductive"
    if label == "hotspot":
        if "二極體" in text or "該串" in text or "整串" in text or ("電池串" in text and "破裂" not in text):
            return "diode"
        if "裂紋" in text:
            return "cell_crack"
        # "導電性" contains "電性" but does not establish an internal fault.
        # An explicit broken panel takes precedence over that substring.
        if "模組板" in text and any(k in text for k in ("破裂", "破損", "碎裂", "裂損", "龜裂")):
            return "panel_break"
        if any(k in text for k in ("隱裂", "內部", "微裂", "電性")):
            return "internal"
        return "panel_break"
    raise ValueError(label)
