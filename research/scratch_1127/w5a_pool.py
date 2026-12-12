exec(open("cam_pool.py", encoding="utf-8").read().split('print("gated pool')[0])
t5 = {(k, i) for k, i, _ in json.load(open("ed_w5t.json", encoding="utf-8"))["add"]}
assert {key[j] for j in np.nonzero(P["agc"])[0]} == {(k, int(i)) for k, i in t5}, "agc pool != w5t"
Ab = P["agc"] & P["cam"]; Ao = P["agc"] & ~P["cam"]
print("w5a (agree) adds", Ab.sum(), "frames", len({key[j][0] for j in np.nonzero(Ab)[0]}), "drop>=30", np.mean(drop[Ab] >= 30).round(2),
      "| agc-only", Ao.sum(), "frames", len({key[j][0] for j in np.nonzero(Ao)[0]}), "drop>=30", np.mean(drop[Ao] >= 30).round(2))
for n, m in (("agree", Ab), ("agc-only", Ao)):
    print(n, "median agc", np.median(SC["agc"][m]).round(3), "cam", np.median(SC["cam"][m]).round(3), "| overlaps", {p: int((m & pm).sum()) for p, (pm, _) in pools.items() if (m & pm).sum()})
json.dump({"add": [[key[j][0], int(key[j][1]), None] for j in np.nonzero(Ab)[0]]}, open("ed_w5a.json", "w", encoding="utf-8"))
