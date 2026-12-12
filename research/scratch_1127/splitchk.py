import os
def names(p):
    return {os.path.basename(l.strip().replace(chr(92), "/")).rsplit(".", 1)[0] for l in open(p) if l.strip()}
S = {}
for d in ("wp25", "wp28", "wp34"):
    S[d] = names(f"D:/aicup-solar/runs/{d}/val.txt"); S[d + "t"] = names(f"D:/aicup-solar/runs/{d}/train.txt")
seq = lambda n: n.split("_")[0]
print("wp28 val == wp34 val", S["wp28"] == S["wp34"], "| wp28 val in wp25 train", len(S["wp28"] & S["wp25t"]), "in wp34 train", len(S["wp28"] & S["wp34t"]))
print("seq overlap wp28 val vs wp25 train", len({seq(x) for x in S["wp28"]} & {seq(x) for x in S["wp25t"]}), "| wp25 val vs wp28 val images", len(S["wp25"] & S["wp28"]))
