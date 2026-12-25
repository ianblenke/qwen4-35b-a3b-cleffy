"""compare.py: single teachers and averaged combinations on the same items, then paired exact sign tests (canonical variant only)."""
import json,math,itertools
import os
B=os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); R=B+"/work/v2/"; O=B+"/work/bakeoff/out/"; N=("clef-2","karpo","strands","knowline")
G={r["id"]:r for r in map(json.loads,open(R+"unseen.jsonl"))}
D={}   # set -> key -> (gold, {model: probs})
for n in N:
    for t in ("ag_news","banking77","clinc150","emotion"):
        for r in map(json.loads,open(O+n+f"/{t}.jsonl")):
            if r["variant"]=="canonical": D.setdefault(t,{}).setdefault(r["id"].split("|")[0],(str(r["label"]),{}))[1][n]=r["probs"]
    for r in map(json.loads,open(O+n+"/unseen.jsonl")):
        for q,p in r["probs"].items():
            g=G[r["id"]]["gold"][q]; g=max(g,key=g.get) if isinstance(g,dict) else g
            D.setdefault("work" if G[r["id"]]["source"].startswith("localllama") else "rules",{}).setdefault((r["id"],q),(str(g),{}))[1][n]=p
def nrm(p):
    s=sum(p.values()) or 1; return {k:max(v/s,1e-6) for k,v in p.items()}
def avg(ps): 
    ps=[nrm(p) for p in ps]; return {k:sum(p.get(k,1e-6) for p in ps)/len(ps) for k in ps[0]}
def ok(g,p): return max(p,key=p.get)==g
def stats(rows):
    b=[[0,0,0] for _ in range(10)]; nll=0;c=0
    for g,p in rows:
        p=nrm(p); m=max(p.values()); h=ok(g,p); c+=h; nll-=math.log(p.get(g,1e-6)); i=min(int(m*10),9); b[i][0]+=1;b[i][1]+=m;b[i][2]+=h
    n=len(rows); return 100*c/n, sum(abs(x[1]-x[2]) for x in b)/n, nll/n
C=[(n,) for n in N]+[c for k in (2,3,4) for c in itertools.combinations(N,k)]
T=("work","rules","banking77","clinc150","ag_news","emotion")
print("n",{t:len(D[t]) for t in T}); print(f"{'acc / ece / nll':34s}"+"".join(f"{t:>20s}" for t in T))
for c in C: print(f"{'+'.join(c):34s}"+"".join("%7.1f %.3f %.3f  "%stats([(g,avg([m[x] for x in c])) for g,m in D[t].values()]) for t in T))
print("confidence minus accuracy", {t:{x:round(sum(max(nrm(m[x]).values())-ok(g,m[x]) for g,m in D[t].values())/len(D[t]),3) for x in N} for t in ("work","rules")})
def p2(a,b):   # exact sign test
    n=a+b; k=min(a,b)
    return min(1,2*sum(math.comb(n,i) for i in range(k+1))/2**n) if n else 1
for t in T:
    for a,b in itertools.combinations(N,2):
        x=sum(ok(g,m[a]) and not ok(g,m[b]) for g,m in D[t].values()); y=sum(ok(g,m[b]) and not ok(g,m[a]) for g,m in D[t].values()); print(f"{t:10s}{a:>9s} {x:4d} | {b:>9s} {y:4d}  p={p2(x,y):.2g}")
bad={x:sum(1 for g,m in D["rules"].values() if g not in m[x]) for x in N}; print("gold missing from answer keys",bad)
