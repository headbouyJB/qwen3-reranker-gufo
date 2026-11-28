"""EVAL1 scorer (CPU fp32). usage: MODEL_ROOT=<dir> score.py MODEL PAIRS.json OUT.jsonl THREADS [MAXPAIRS]
MODEL_ROOT holds one local directory per model (see P below); DEADLINE_EPOCH (optional, unix seconds) stops scoring early.
MODEL in qwen06|qwen4b|bge|gte|mxbai. Resumable (skips keys already in OUT). Pairs file: list or {instruction,pairs}.
Recipes: qwen = official Qwen3-Reranker yes/no (system+instruct template, score=logit_yes-logit_no); bge/gte = AutoModelForSequenceClassification single logit;
mxbai = mxbai-rerank-v2 package recipe (Qwen2 chat prefix, 'query: ..\ndocument: ..', task prompt, logit('1')-logit('0')). Body cap MAXB=1024 tokens, truncation recorded."""
import sys,os,json,time,torch
model,pf,outf,th=sys.argv[1:5]; maxp=int(sys.argv[5]) if len(sys.argv)>5 else 10**9
torch.set_num_threads(int(th))
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoModelForSequenceClassification
d=json.load(open(pf)); pairs=d["pairs"] if isinstance(d,dict) else d
instr=d.get("instruction") if isinstance(d,dict) else None
instr=instr or "Given a web search query, retrieve relevant passages that answer the query"
H=os.environ["MODEL_ROOT"]; MAXB=1024
P={"qwen06":H+"/Qwen3-Reranker-0.6B","qwen4b":H+"/Qwen3-Reranker-4B","bge":H+"/bge-reranker-v2-m3","gte":H+"/gte-reranker-modernbert-base","mxbai":H+"/mxbai-rerank-base-v2"}[model]
tok=AutoTokenizer.from_pretrained(P)
done=set()
if os.path.exists(outf): done={json.loads(l)["key"] for l in open(outf)}
DL=float(os.environ.get("DEADLINE_EPOCH","9e18"))
todo=[p for p in pairs if p["key"] not in done][:maxp]
out=open(outf,"a"); t0=time.time(); n=0; ntok=0
def emit(p,s,nt,tr):
    global n,ntok
    out.write(json.dumps(dict(key=p["key"],score=s,n_tokens=nt,truncated=tr))+"\n"); out.flush(); n+=1; ntok+=nt
    if n%20==0: print(model,n,len(todo),round(time.time()-t0),round(ntok/(time.time()-t0)),"tok/s",flush=True)
if model in("qwen06","qwen4b","mxbai"):
    m=AutoModelForCausalLM.from_pretrained(P,dtype=torch.float32,attn_implementation="sdpa").eval()
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    if model=="mxbai":
        pre=enc("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n")
        suf=enc("\nYou are a search relevance expert who evaluates how well documents match search queries. For each query-document pair, carefully analyze the semantic relationship between them, then provide your binary relevance judgment (0 for not relevant, 1 for relevant).\nRelevance:")+enc("<|im_end|>\n<|im_start|>assistant\n")
        Y,N=enc("1")[0],enc("0")[0]
    else:
        pre=enc("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
        suf=enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        Y,N=tok.convert_tokens_to_ids("yes"),tok.convert_tokens_to_ids("no")
    for p in todo:
        if time.time()>DL: print("deadline reached",flush=True); break
        if model=="mxbai":
            q=enc("query: "+p["query"]); dd=enc("document: "+p["doc"]); tr=len(dd)>MAXB; dd=dd[:MAXB]
            body=q+enc("\n")+dd
        else:
            b=enc(f"<Instruct>: {instr}\n<Query>: {p['query']}\n<Document>: {p['doc']}"); tr=len(b)>MAXB; body=b[:MAXB]
        ids=pre+body+suf
        with torch.inference_mode(): lg=m(input_ids=torch.tensor([ids]),logits_to_keep=1).logits[0,-1]
        emit(p,float(lg[Y]-lg[N]),len(ids),tr)
else:
    m=AutoModelForSequenceClassification.from_pretrained(P,dtype=torch.float32).eval()
    lens=[len(tok(p["query"],p["doc"],add_special_tokens=True)["input_ids"]) for p in todo]
    order=sorted(range(len(todo)),key=lambda i:lens[i]); BS=8
    for b0 in range(0,len(order),BS):
        if time.time()>DL: print("deadline reached",flush=True); break
        idx=order[b0:b0+BS]; ps=[todo[i] for i in idx]
        x=tok([p["query"] for p in ps],[p["doc"] for p in ps],padding=True,truncation="only_second",max_length=MAXB,return_tensors="pt")
        with torch.inference_mode(): lg=m(**x).logits.view(-1)
        for p,i,s in zip(ps,idx,lg.tolist()): emit(p,s,min(lens[i],MAXB),lens[i]>MAXB)
print("done",model,n,round(time.time()-t0),"s",round(ntok/(time.time()-t0)),"tok/s; threads",th,flush=True)
