# Fixed payload: 40 docs of ~600 words (~900 tokens) from markdown docs + 1 query. Env: RR_DOCS_DIR, RR_PORT, RR_N (docs), RR_REPS
import json, os, sys, time, urllib.request, glob
port = os.environ.get("RR_PORT", "8099"); n = int(os.environ.get("RR_N", "40")); reps = int(os.environ.get("RR_REPS", "3"))
d = os.environ["RR_DOCS_DIR"]
words = " ".join(open(f).read() for f in sorted(glob.glob(d + "/*.md"))).split()
docs = [" ".join(words[i*600:(i+1)*600]) for i in range(40)]
MODEL = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models").read())["data"][0]["id"]
def rr(k):
    body = json.dumps({"model": MODEL, "query": "how do I enable prefix caching and what does it cost in memory", "documents": docs[:k], "top_n": k}).encode()
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/rerank", body, {"Content-Type": "application/json"}), timeout=300) as f:
        j = json.loads(f.read())
    return time.time() - t, j["usage"]["prompt_tokens"]
print("warmup", rr(4), flush=True)
for i in range(reps):
    dt, tok = rr(n); print(f"RESULT rep={i} n={n} tokens={tok} sec={dt:.3f} tok_s={tok/dt:.0f}", flush=True)
