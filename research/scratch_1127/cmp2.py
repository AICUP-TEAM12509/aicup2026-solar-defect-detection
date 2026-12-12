import json,sys
def objs(p,label):
    d=json.load(open(p,encoding='utf-8'))
    return {(k,tuple(round(x,0) for pt in o['points'] for x in pt)) for k,v in d.items() for o in v if o['label']==label}
a,b=sys.argv[1:3]
for l in ('solar_panel','hotspot','crack'):
    A,B=objs(a,l),objs(b,l); print(l,len(A),len(B),len(A&B))
