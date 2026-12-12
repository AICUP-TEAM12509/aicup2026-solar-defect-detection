exec(open("cam_pool.py", encoding="utf-8").read().split('print("gated pool')[0])
rule = top & (np.nan_to_num(drop, nan=-99) >= 30)
print("test colour modules", len(key), "gdc hot", ishot.sum(), "of which rule (top&drop>=30)", (ishot & rule).sum(), "top", (ishot & top).sum(), "old>=.15", (ishot & (SC['old'] >= .15)).sum())
for tau in (.01, .03, .05, .10, .15):
    D = ishot & ~rule & (SC["agc"] < tau) & (SC["cam"] < tau)
    print(f"tau {tau:.2f}: del {D.sum()} frames {len({key[j][0] for j in np.nonzero(D)[0]})} | old>=.15 {(D & (SC['old'] >= .15)).sum()} | top {(D & top).sum()} | overlaps",
          {p: int((D & pm).sum()) for p, (pm, pr) in pools.items() if (D & pm).sum()})
print({p: round(pr, 1) for p, (pm, pr) in pools.items()})
