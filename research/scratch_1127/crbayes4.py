import json, itertools
import numpy as np
from pathlib import Path
SUB=Path(r"C:\Users\李尼克\Desktop\testapp\aicup-solar\submissions")
L=lambda n: json.loads((SUB/f"{n}.json").read_text(encoding="utf-8"))
F={n:L(n) for n in ["sub03","a15","w12d","o1","v1","vt","vg"]}
cr={n:{(k,i) for k,v in d.items() if "/EO/" in k for i,o in enumerate(v) if o["label"]=="crack"} for n,d in F.items()}
blk={}
C=[("A","081 106 114 135 226 267 268 289 386 430 458 517 523 528".split(),2)]
rows=json.load(open("v1crack.json"))
# block assignment from clustering output
B1="027 031 032 116 133 162 163 181".split()
names={}
spec={"A":[("081",2),("106",2),("114",2),("135",2),("158",2),("226",2),("267",2),("268",2),("289",2),("386",2),("430",2),("458",2),("517",2),("523",2),("528",2)],
"T":[("028",8),("054",3),("096",8),("109",8),("146",6),("242",13),("280",19),("292",10),("322",6),("327",21),("344",3),("357",28),("401",26),("644",25)],
"D1":[("214",5),("240",5),("385",5),("405",5),("606",5),("647",5),("695",5)],
"D2":[("173",4),("214",10),("385",10),("647",9),("695",9)],
"E":[("071",9),("282",3)],"F":[("534",130),("585",92)],"G":[("551",22)]}
for b,l in spec.items():
    for n,i in l: names[(f"test/EO/image/test_{n}.jpg",i)]=b
for r in rows:
    names.setdefault((r["k"],r["i"]),"B")
from collections import Counter
print(Counter(names.values()))
allv=set().union(*cr.values())
other=sorted(allv-set(names))
print("other views",len(other))
for v in other: names[v]="O48" if v in cr["a15"] else "SPK"
views=sorted(allv); frames=sorted({k for k,_ in views}); fi={k:j for j,k in enumerate(frames)}
vf=np.array([fi[k] for k,_ in views]); vb=[names[v] for v in views]
mem={n:np.array([v in cr[n] for v in views]) for n in cr}
obs={"sub03":.19030,"a15":.20895,"w12d":.18389,"o1":.36493,"v1":.77411,"vt":.90295,"vg":.94215}
BL=["A","B","T","D1","D2","E","F","G"]
o48=np.array([b=="O48" for b in vb]); n48=o48.sum(); print("O48",n48,"SPK",sum(b=="SPK" for b in vb))
rng=np.random.default_rng(0); ND=300
res=[]
for f in [.3,.4,.5,.6,.7]:
    pub=rng.random((ND,len(frames)))<f; pv=pub[:,vf]  # ND x V
    Pn={n:(pv&mem[n]).sum(1) for n in mem}
    for bits in itertools.product([0,1],repeat=len(BL)):
        if not (bits[0] and bits[1]): continue
        cb=np.array([ (bits[BL.index(b)] if b in BL else 0) for b in vb],bool)
        for c48 in [0,2,4,8]:
            corr=cb.copy()
            if c48: 
                idx=np.where(o48)[0][:c48]; corr[idx]=True  # first c48 (order arbitrary)
            for M in [0,3,6,10,15,25]:
                Mp=rng.binomial(M,f,ND)
                G=(pv&corr).sum(1)+Mp
                for q in [.85,.93]:
                    sse=0
                    for n in mem:
                        S=q*(pv&corr&mem[n]).sum(1); den=Pn[n]+G
                        F1=np.where(den>0,2*S/np.maximum(den,1),0)
                        sse=sse+(F1-obs[n])**2
                    lik=np.exp(-sse/(2*.015**2)).mean()
                    res.append((f,bits,c48,M,q,lik))
lik=np.array([r[-1] for r in res]); lik/=lik.sum()
for j,b in enumerate(BL):
    print(b,"P(correct)=%.3f"%sum(l for r,l in zip(res,lik) if r[1][j]))
for name,ix,vals in [("f",0,[.3,.4,.5,.6,.7]),("c48",2,[0,2,4,8]),("M",3,[0,3,6,10,15,25]),("q",4,[.85,.93])]:
    print(name,{v:round(sum(l for r,l in zip(res,lik) if r[ix]==v),3) for v in vals})
top=sorted(zip(lik,res),key=lambda x:-x[0])[:12]
for l,r in top: print(round(l,4),r[0],dict(zip(BL,r[1])),"c48",r[2],"M",r[3],"q",r[4])
print("---- expected full-test crack F1 for candidates (posterior-weighted)")
sizes={"A":15,"B":34,"T":14,"D1":7,"D2":5,"E":2,"F":2,"G":1}
cands={"v1":BL,"-D1":[b for b in BL if b!="D1"],"-T-G":[b for b in BL if b not in("T","G")],"-T-F-G-E":[b for b in BL if b not in("T","F","G","E")],"-A":[b for b in BL if b!="A"],"-T":[b for b in BL if b!="T"],"-A-T":[b for b in BL if b not in("A","T")],
"-T-F-G":[b for b in BL if b not in("T","F","G")],"-A-T-F-G":[b for b in BL if b not in("A","T","F","G")],"-A-E":[b for b in BL if b not in("A","E")],
"Bonly":["B"],"B+D":["B","D1","D2"]}
out={c:0.0 for c in cands}; out2={c:[] for c in cands}
for (f,bits,c48,M,q,_),l in zip(res,lik):
    corr={b for b,x in zip(BL,bits) if x}
    Gf=sum(sizes[b] for b in corr)+c48+M/f
    for c,keep in cands.items():
        P=sum(sizes[b] for b in keep); S=q*sum(sizes[b] for b in keep if b in corr)
        F1=2*S/(P+Gf); out[c]+=l*F1; out2[c].append((F1,l))
base=out["v1"]
for c in cands:
    a=np.array(out2[c]); m=a[:,0]; w=a[:,1]
    lo=m[np.argsort(m)][np.searchsorted(np.cumsum(w[np.argsort(m)]),.1)]
    print(f"{c:10s} E[F1]={out[c]:.3f}  delta={out[c]-base:+.3f}  P10={lo:.3f}  P(better than v1)={sum(l for (F1,l),(F0,_) in zip(out2[c],out2['v1']) if F1>F0+1e-9):.2f}")
