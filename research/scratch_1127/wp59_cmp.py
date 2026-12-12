exec(open("wp59_loo.py", encoding="utf-8").read().split('hi = s8 >= .15')[0])
hi = s8 >= .15
Bz = json.load(open("D:/aicup-solar/runs/wp12/test-blob-scores.json", encoding="utf-8"))
zz = np.array([Bz[k]["z"][i] if i < len(Bz[k]["z"]) else np.nan for k, i in key], float)
cand = dict(n_p95=V["n_p95"], n_pk=V["n_pk"], drop=drop, blobz=zz, amp=feat["amp"], core=-feat["core"], dbic=feat["dbic"], sig=feat["sig"], s8=s8,
            agc=SC["agc"], cam=SC["cam"], rel=rel)
for f, v0 in cand.items():
    v = np.nan_to_num(np.asarray(v0, float), nan=np.nanmedian(v0)); q = np.percentile(v[top & gl], 50)
    loo([~top, top & hi & (v >= q), top & hi & (v < q), top & ~hi & (v >= q), top & ~hi & (v < q)], f"{f} median split")
print("spearman n_p95 vs", {f: round(float(np.corrcoef(rk(np.nan_to_num(V['n_p95'][top])), rk(np.nan_to_num(np.asarray(v, float)[top])))[0, 1]), 2) for f, v in cand.items()})
