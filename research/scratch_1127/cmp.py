import json,sys
def cracks(p):
    d=json.load(open(p,encoding='utf-8'))
    out=set()
    for k,v in d.items():
        for o in v:
            if o['label']=='crack':
                out.add((k,tuple(round(x,0) for pt in o['points'] for x in pt)))
    return out
names=sys.argv[1:]
S={n:cracks(n) for n in names}
for a in names:
    print(a,len(S[a]),[len(S[a]&S[b]) for b in names])
