"""Failed runs whose final patch changes no source file (only repro/test files), per run and arm.

python3 scratch/tools/nosrc_failures.py   (run from the repo root)
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(__file__))
from patch_agree import src_lines
RUNS = ["runs/g4a-tpu-31b-q1", "runs/g4a-eval-31b-x1", "runs/g4a-tpu-31b-ed1", "runs/g4a-eval-31b-c5", "runs/g4a-eval-31b-c4"]
tot = collections.Counter()
for run in RUNS:
    per = collections.defaultdict(collections.Counter)
    for l in open(run + "/results.jsonl"):
        r = json.loads(l)
        b, t = r["bundle"], r["instance_id"].replace("fresh:", "")
        if b in ("sub2",): continue
        p = src_lines(f"{run}/patches/{b}/{t}.diff")
        empty = (p is None) or len(p) == 0
        capped = (r.get("tool_calls") or 0) >= 27 or bool(r.get("error"))
        c = per[b]
        c["n"] += 1; c["ok"] += bool(r["resolved"])
        if not r["resolved"]:
            c["fail"] += 1
            c["fail_nosrc"] += empty
            c["fail_nosrc_capped"] += empty and capped
        tot["n"] += 1; tot["fail"] += not r["resolved"]; tot["fail_nosrc"] += (not r["resolved"]) and empty
        tot["ok_nosrc"] += bool(r["resolved"]) and empty
    for b, c in per.items():
        print(f"{run.split('/')[-1]:16s} {b:8s} n={c['n']:2d} solved={c['ok']:2d} failed={c['fail']:2d}  failed with NO source change={c['fail_nosrc']:2d} (budget/time-capped {c['fail_nosrc_capped']})")
print("total:", dict(tot), f"-> {tot['fail_nosrc']/tot['fail']:.0%} of failures have no source change")
