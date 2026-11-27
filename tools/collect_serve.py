"""Appends one served-benchmark result to docs/dev/serve_results.json.

Usage: collect_serve.py OUT.json LABEL COMMIT 'COMMAND' PAYLOAD.txt SERVER.log [NOTE]

PAYLOAD.txt is the output of tools/rerank_payload.py (lines `RESULT rep=.. n=.. tokens=.. sec=..`), SERVER.log the
server log of the same run (per-stage lines `[qwen3-reranker] <stage> <ms> ms`, last value per stage kept; they are
per-request totals). COMMAND is recorded verbatim, so give it with environment variables, never host paths.
"""
import json
import os
import re
import sys

out, label, commit, command, payload, server = sys.argv[1:7]
note = sys.argv[7] if len(sys.argv) > 7 else ""
reps = []
tokens = 0
for line in open(payload):
    m = re.match(r"RESULT rep=(\d+) n=(\d+) tokens=(\d+) sec=([0-9.]+)", line)
    if m:
        reps.append(float(m.group(4)))
        tokens = int(m.group(3))
profile = {}
for line in open(server):
    m = re.match(r"\[qwen3-reranker\] (\S+)\s+([0-9.]+) ms", line)
    if m:
        profile[m.group(1)] = float(m.group(2))
data = json.load(open(out)) if os.path.exists(out) else []
data = [d for d in data if d["label"] != label]
data.append({"label": label, "commit": commit, "command": command, "documents": 40, "tokens": tokens,
             "seconds_per_rep": reps, "profile_ms": profile, "note": note})
json.dump(data, open(out, "w"), indent=1)
print(label, tokens, reps, sorted(profile))
