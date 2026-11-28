"""Quality-comparison analysis. usage: analyze.py RESULTS_DIR GOLDENS_DIR SCIFACT_META.json OUT_MD   (numpy only)
RESULTS_DIR = docs/dev/eval1, GOLDENS_DIR = goldens, SCIFACT_META.json = docs/dev/eval1/scifact_meta.json.
Queries are the resampling unit. Bootstrap 95% percentile CI, 10000 resamples, seed 1128; paired bootstrap vs qwen06 on common queries."""
import sys,json,os,numpy as np
RD,GD,META,OUT=sys.argv[1:5]; rng=np.random.default_rng(1128); B=10000
MODELS=["qwen06","qwen4b","bge","gte","mxbai"]; NAME=dict(qwen06="Qwen3-Reranker-0.6B",qwen4b="Qwen3-Reranker-4B",bge="bge-reranker-v2-m3",gte="gte-reranker-modernbert-base",mxbai="mxbai-rerank-base-v2")
def load(f):
    return {json.loads(l)["key"]:json.loads(l) for l in open(f)} if os.path.exists(f) else {}
def ndcg10(gr,order):  # gr: list of grades in ranked order; ideal from all candidates' grades given in `ideal`
    pass
def dcg(g): g=np.asarray(g[:10],float); return float(((2**g-1)/np.log2(np.arange(2,len(g)+2))).sum())
def metrics(ranked_grades,ideal_grades,top1_max):
    idc=dcg(sorted(ideal_grades,reverse=True)); nd=dcg(ranked_grades)/idc if idc>0 else 0.0
    t1=float(ranked_grades[0]==max(ideal_grades)) if max(ideal_grades)>0 else float(ranked_grades[0]==max(ideal_grades))
    rr=0.0
    for i,g in enumerate(ranked_grades):
        if g>0: rr=1/(i+1);break
    return nd,t1,rr
def boot(v):
    v=np.asarray(v); n=len(v); idx=rng.integers(0,n,(B,n)); m=v[idx].mean(1); return v.mean(),np.percentile(m,2.5),np.percentile(m,97.5)
def pboot(a,b):
    d=np.asarray(a)-np.asarray(b); n=len(d); idx=rng.integers(0,n,(B,n)); m=d[idx].mean(1); lo,hi=np.percentile(m,[2.5,97.5]); return d.mean(),lo,hi
out=[]
def run_set(name,pairs,qmeta_fn,label,ideal_fn=None):
    """per-model per-query (ndcg,top1,mrr) dicts"""
    byq={}
    for p in pairs: byq.setdefault(p["qid"],[]).append(p)
    res={}
    for m in MODELS:
        sc=load(f"{RD}/{name}_{m}.jsonl")
        if not sc: continue
        per={}
        for q,ps in byq.items():
            if not all(p["key"] in sc for p in ps): continue
            ps2=sorted(ps,key=lambda p:-sc[p["key"]]["score"]); 
            gr=lambda p:qmeta_fn(q,p)
            ranked=[gr(p) for p in ps2]; ideal=ideal_fn(q) if ideal_fn else [gr(p) for p in ps]
            per[q]=metrics(ranked,ideal,None)
        if per: res[m]=per
    return res,byq
def table(title,res,extra=None):
    out.append(f"\n### {title}\n")
    common=set.intersection(*[set(v) for v in res.values()]) if res else set()
    out.append(f"Queries scored by all models: {len(common)}. Per-model query counts: "+", ".join(f"{NAME[m]}={len(v)}" for m,v in res.items())+"\n")
    out.append("| model | nDCG@10 [95% CI] | top-1 [95% CI] | MRR [95% CI] | nDCG@10 diff vs Qwen3-0.6B [95% CI, paired] |\n|---|---|---|---|---|")
    qs=sorted(common)
    for m,per in res.items():
        cells=[]
        for k in range(3):
            mu,lo,hi=boot([per[q][k] for q in qs]); cells.append(f"{mu:.3f} [{lo:.3f}, {hi:.3f}]")
        if m=="qwen06" or "qwen06" not in res: d="(baseline)"
        else:
            mu,lo,hi=pboot([per[q][0] for q in qs],[res["qwen06"][q][0] for q in qs]); d=f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}]"+(" *" if lo>0 or hi<0 else "")
        out.append(f"| {NAME[m]} | "+" | ".join(cells)+f" | {d} |")
    out.append("\n`*` = paired 95% CI excludes 0.")
    # pairwise matrix on nDCG
    ms=list(res); out.append("\nPaired nDCG@10 differences (row minus column), * = CI excludes 0:\n")
    out.append("| |"+"|".join(NAME[m] for m in ms)+"|\n|---|"+"---|"*len(ms))
    for a in ms:
        row=[]
        for b in ms:
            if a==b: row.append("-");continue
            mu,lo,hi=pboot([res[a][q][0] for q in qs],[res[b][q][0] for q in qs]); row.append(f"{mu:+.3f}"+("*" if lo>0 or hi<0 else ""))
        out.append(f"| {NAME[a]} |"+"|".join(row)+"|")
    return common
for name in ("g40","g120"):
    ps=[dict(key=d["id"],qid=d["set"],rel=d["rel"]) for d in json.load(open(f"{GD}/{name}/pairs.json"))]
    res,_=run_set(name,ps,lambda q,p:p["rel"],name)
    if res: table(f"Golden set {name} (graded rel 2/1/0; n queries = {len({p['qid'] for p in ps})}; top-1 = top doc has the max grade of its query)",res)
# scifact
meta=json.load(open(META)); qrels=meta["qrels"]
ps=[dict(key=f"{q}|{d}",qid=q,did=d) for q in meta["order"] for d in meta["bm25_top100"][q][:20]]
grade=lambda q,p:qrels[q].get(p["did"],0)
res,byq=run_set("scifact_sub100",ps,grade,"scifact",lambda q:list(qrels[q].values()))
# BM25 stats
def bm_stats(qs):
    nd=[];rc=[];t1=[];rr=[]
    for q in qs:
        top=meta["bm25_top100"][q]; r=qrels[q]
        g=[r.get(d,0) for d in top[:20]]
        idc=dcg(sorted(r.values(),reverse=True)); nd.append(dcg(g[:10])/idc); rc.append(sum(1 for d in top[:20] if d in r)/len(r))
        t1.append(float(g[0]>0)); rr.append(next((1/(i+1) for i,x in enumerate(g) if x>0),0.0))
    return nd,rc,t1,rr
allq=meta["order"]; sub=meta["subset"]
for lab,qs in (("all 300 test queries",allq),("100-query subset (seed 1128)",sub)):
    nd,rc,t1,rr=bm_stats(qs)
    out.append(f"\nBM25 (rank_bm25 Okapi, title+abstract) on {lab}: nDCG@10 = {boot(nd)[0]:.3f} [{boot(nd)[1]:.3f}, {boot(nd)[2]:.3f}]; recall@20 = {boot(rc)[0]:.3f} [{boot(rc)[1]:.3f}, {boot(rc)[2]:.3f}] (ceiling for rerank-20); top-1 relevant = {np.mean(t1):.3f}; MRR@20 = {np.mean(rr):.3f}")
if res:
    r4=res.get("qwen4b"); resA={m:v for m,v in res.items() if m!="qwen4b"}
    for lab,rr_ in (("A: four smaller models, all 100 subset queries",resA),("B: including Qwen3-Reranker-4B (common queries = those the 4B finished before the deadline)",res)):
        if lab.startswith("B") and not r4: continue
        common=sorted(set.intersection(*[set(v) for v in rr_.values()]))
        nd,rc,t1,rr=bm_stats(common); mu=boot(nd)
        out.append(f"\nBM25 on the {len(common)} queries of table {lab[0]}: nDCG@10 = {mu[0]:.3f} [{mu[1]:.3f}, {mu[2]:.3f}]; recall@20 = {np.mean(rc):.3f}")
        table(f"BEIR SciFact test, BM25 top-20 rerank, table {lab}",rr_)
        bn,_,_,_=bm_stats(common); bmap=dict(zip(common,bn))
        out.append(f"\nPaired nDCG@10 gain over BM25 itself, table {lab[0]}:\n")
        for m,per in rr_.items():
            mu,lo,hi=pboot([per[q][0] for q in common],[bmap[q] for q in common]); out.append(f"- {NAME[m]}: {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]")
open(OUT,'w').write('\n'.join(out)+'\n'); print('\n'.join(out))
