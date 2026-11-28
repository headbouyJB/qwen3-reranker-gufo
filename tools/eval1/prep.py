"""Rebuild the scoring inputs: BM25 top-20 for BEIR SciFact test, and the g40 / g120 pairs files.
usage: prep.py SCIFACT_DIR GOLDENS_DIR OUT_DIR
SCIFACT_DIR: the unzipped scifact.zip from https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
(corpus.jsonl, queries.jsonl, qrels/test.tsv). GOLDENS_DIR: this repository's goldens/ (g40/pairs.json, g120/pairs.json).
Writes OUT_DIR/pairs_g40.json, pairs_g120.json, pairs_scifact.json (all 300 test queries, the 100-query subset first) and
scifact_meta.json (identical to docs/dev/eval1/scifact_meta.json). The scored subset is the first 2,000 pairs: pairs_scifact_sub100.json."""
import sys,json,re,random,math,csv
from rank_bm25 import BM25Okapi
D,G,O=sys.argv[1:4]
corpus={}
for l in open(f"{D}/corpus.jsonl"):
    r=json.loads(l); corpus[r["_id"]]=(r.get("title","") or "")+". "+(r.get("text","") or "") if r.get("title") else r.get("text","")
queries={}
for l in open(f"{D}/queries.jsonl"):
    r=json.loads(l); queries[r["_id"]]=r["text"]
qrels={}
for i,row in enumerate(csv.reader(open(f"{D}/qrels/test.tsv"),delimiter="\t")):
    if i==0 and not row[2].isdigit(): continue
    if int(row[2])>0: qrels.setdefault(row[0],{})[row[1]]=int(row[2])
tok=lambda s:re.findall(r"[a-z0-9]+",s.lower())
ids=list(corpus); bm=BM25Okapi([tok(corpus[i]) for i in ids])
qids=sorted(qrels,key=int)
sub=random.Random(1128).sample(qids,100); subset=set(sub)
order=sub+[q for q in qids if q not in subset]   # subset first
pairs=[];bmres={}
for q in order:
    sc=bm.get_scores(tok(queries[q])); top=sorted(range(len(ids)),key=lambda i:-sc[i])[:100]
    bmres[q]=[ids[i] for i in top]   # top-100 kept for BM25 recall@100 info
    for r,i in enumerate(top[:20]):
        pairs.append(dict(key=f"{q}|{ids[i]}",qid=q,did=ids[i],bm25_rank=r,bm25=float(sc[i]),query=queries[q],doc=corpus[ids[i]]))
json.dump(pairs,open(f"{O}/pairs_scifact.json","w"))
json.dump(dict(qrels={q:qrels[q] for q in order},bm25_top100=bmres,subset=sub,order=order),open(f"{O}/scifact_meta.json","w"))
print("scifact queries",len(order),"pairs",len(pairs))
json.dump(pairs[:2000],open(f"{O}/pairs_scifact_sub100.json","w"))
for name in ("g40","g120"):
    g=json.load(open(f"{G}/{name}/pairs.json"))
    ps=[dict(key=d["id"],qid=d["set"],did=d["id"],rel=d["rel"],query=d["query"],doc=d["document"]) for d in g]
    json.dump(dict(instruction=g[0]["instruction"],pairs=ps),open(f"{O}/pairs_{name}.json","w")); print(name,len(ps))
