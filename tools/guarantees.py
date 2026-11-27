#!/usr/bin/env python3
"""Bit-exact guarantee checks through rerank_cli (docs/QUALITY.md, "Exactness guarantees").
Env: CLI (path to rerank_cli), MODEL_DIR, IDS (goldens/g120/hf_ids.json), GPU_RUN (optional wrapper: GPU_RUN label cmd...).
Compares the `bits` field of every margin: any difference fails."""
import json, os, subprocess, sys, tempfile
cli, model, ids = os.environ["CLI"], os.path.expanduser(os.environ["MODEL_DIR"]), os.environ["IDS"]
wrap = os.environ.get("GPU_RUN", "").split()
maxtok = int(os.environ.get("MAX_TOKENS", "1300")); count = int(os.environ.get("COUNT", "16"))
allids = json.load(open(ids))
pick = [k for k, v in allids.items() if len(v) <= maxtok][:: max(1, len([1 for v in allids.values() if len(v) <= maxtok]) // count)][:count]
tmp = tempfile.mkdtemp()
def run(label, extra, only=pick):
    out = os.path.join(tmp, label + ".json")
    cmd = wrap[:1] + ([f"guar-{label}"] if wrap else []) + wrap[1:] + [cli, "--model", model, "--ids", ids, "--only", ",".join(only), "--out", out] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: print(r.stdout, r.stderr); sys.exit(2)
    return {k: v["bits"] for k, v in json.load(open(out)).items()}
base = run("packed", [])
fails = 0
def check(name, other):
    global fails
    bad = [k for k in base if other.get(k) != base[k]]
    print(f"{'PASS' if not bad else 'FAIL'}  {name}  ({len(base)} pairs{'' if not bad else ', differ: ' + ','.join(bad[:4])})")
    fails += bool(bad)
alone = {}
for k in pick: alone.update(run("alone", [], [k]))
check("packed == alone", alone)
check("reverse document order", run("rev", ["--order", "reverse"]))
check("shuffled order (seed 1)", run("shuf1", ["--order", "shuffle:1"]))
check("shuffled order (seed 2)", run("shuf2", ["--order", "shuffle:2"]))
check("microbatch split (batch 1300 tokens)", run("mb1300", ["--batch", "1300"]))
check("microbatch split (batch 4000 tokens)", run("mb4000", ["--batch", "4000"]))
check("last-layer trim == untrimmed", run("notrim", ["--no-trim"]))
print("RESULT guarantees", "FAIL" if fails else "PASS", f"pick={len(pick)}")
sys.exit(1 if fails else 0)
