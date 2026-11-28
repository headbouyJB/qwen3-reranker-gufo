"""EVAL1: FLOP estimate per request of 40 docs x 1,070 tokens (42,800 tokens). Linear = 2*nonembedding params*tokens; attention = QK^T+AV.
causal (Qwen): 2*n^2*d_q per layer per sequence; bidirectional (bge, gte): 4*n^2*d. gte emb corrected (tok_embeddings 50368x768)."""
import json,sys  # usage: flops.py [params.json]
P=json.load(open(sys.argv[1] if len(sys.argv)>1 else "docs/dev/eval1/params.json")); n=1070; N=40
arch=dict(qwen06=(28,2048,True,1018),qwen4b=(36,4096,True,156),bge=(24,1024,False,1810),gte=(22,768,False,3300),mxbai=(24,896,True,1180))  # layers,dq,causal,measured tok/s (g40/g120/scifact avg)
P["gte"]["nonemb"]=P["gte"]["total"]-50368*768
print("| model | non-embedding params | linear GFLOP | attention GFLOP | total TFLOP / request | measured tok/s (30 thr fp32) | est. CPU s / request |\n|---|---|---|---|---|---|---|")
for k,(L,dq,c,tps) in arch.items():
    lin=2*P[k]["nonemb"]*n*N; att=L*(2 if c else 4)*n*n*dq*N
    print(f"| {k} | {P[k]['nonemb']/1e6:.0f} M | {lin/1e9:.0f} | {att/1e9:.0f} | {(lin+att)/1e12:.1f} | {tps} | {n*N/tps:.0f} |")
