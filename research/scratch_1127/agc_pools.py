exec(open("a2pool2.py", encoding="utf-8").read().split('print(f"{\'pool\'')[0])
from scipy.stats import spearmanr
pools["g2s"] = (np.array([kk in ld("ed_g2s.json") for kk in key]), 0.0)
D = {t: json.load(open(f"det_span_{t}.json")) for t in ("old", "agc")}
miss = 0
def arr(t, sz="640"):
    out = []
    for k, i in key:
        v = D[t].get(k, {}).get(sz)
        out.append(v[i] if v is not None and i < len(v) else np.nan)
    return np.array(out)
so, sa = arr("old"), arr("agc"); print("aligned nan", np.isnan(so).sum(), np.isnan(sa).sum(), "corr", np.corrcoef(np.nan_to_num(so), np.nan_to_num(sa))[0, 1].round(3))
gdc = L("gdc"); ishot = np.array([gdc[k][i]["label"] == "hotspot" for k, i in key])
print(f"gdc hot {ishot.sum()}: old>=.15 {np.mean(so[ishot] >= .15):.2f} agc>=.15 {np.mean(sa[ishot] >= .15):.2f} | non-hot: old {np.mean(so[~ishot] >= .15):.3f} agc {np.mean(sa[~ishot] >= .15):.3f}")
rows = []
for n, (m, p) in sorted(pools.items(), key=lambda x: x[1][1]):
    if m.sum() < 15: continue
    rows.append((n, p, m.sum(), np.mean(so[m] >= .15), np.mean(sa[m] >= .15), np.nanmean(sa[m] - so[m]), np.mean((sa[m] >= .15) & (so[m] < .15))))
    print(f"  {n:8s} {p:5.1f} n {m.sum():4d} old>=.15 {rows[-1][3]:.2f} agc>=.15 {rows[-1][4]:.2f} mean(agc-old) {rows[-1][5]:+.3f} new-only {rows[-1][6]:.2f}")
R = np.array([r[1:] for r in rows], float)
print("Spearman pool precision vs: old>=.15", round(spearmanr(R[:, 0], R[:, 2])[0], 2), "| agc>=.15", round(spearmanr(R[:, 0], R[:, 3])[0], 2), "| agc-old", round(spearmanr(R[:, 0], R[:, 4])[0], 2), "| new-only", round(spearmanr(R[:, 0], R[:, 5])[0], 2))
for tau in (.15, .25, .4):
    add = top & ~ishot & (so < .15) & (sa >= tau); print(f"candidate adds (top, not gdc hot, old<.15, agc>={tau}): {add.sum()} frames {len({key[j][0] for j in np.nonzero(add)[0]})} | drop>=30 share {np.mean(drop[add] >= 30) if add.sum() else 0:.2f}")
np.save("agc_scores.npy", np.stack([so, sa]))
print("\nB-definition on test (not gdc hot, old<.15, agc>=.15, any top status), 640:")
B = ~ishot & (so < .15) & (sa >= .15)
print("n", B.sum(), "frames", len({key[j][0] for j in np.nonzero(B)[0]}), "top share", np.mean(top[B]).round(2), "drop>=30", np.mean(drop[B] >= 30).round(2))
for n, (m, p) in pools.items():
    o = (B & m).sum()
    if o: print(f"   overlap {n:8s} ({p:4.1f}%): {o}")
s8a = np.array([D['agc'][k]['800'][i] for k, i in key]); s8o = np.array([D['old'][k]['800'][i] for k, i in key])
print("at 800:", (~ishot & (s8o < .15) & (s8a >= .15)).sum(), "| both scales:", (B & (s8a >= .15)).sum(), "| B & s8 (6-det 800) <.15:", (B & (s8 < .15)).sum())
gdl = L("gdl"); assert all(gdl[k][i]["label"] == gdc[k][i]["label"] for k, i in key)
add = [[key[j][0], int(key[j][1]), None] for j in np.nonzero(B)[0]]
json.dump({"add": add}, open("ed_w55.json", "w", encoding="utf-8")); print("ed_w55 adds", len(add))
Bt = B & top
addt = [[key[j][0], int(key[j][1]), None] for j in np.nonzero(Bt)[0]]
json.dump({"add": addt}, open("ed_w5t.json", "w", encoding="utf-8"))
print("ed_w5t adds", len(addt), "frames", len({a[0] for a in addt}), "drop>=30", np.mean(drop[Bt] >= 30).round(2), "| overlaps", {n: int((Bt & m).sum()) for n, (m, p) in pools.items() if (Bt & m).sum()})
