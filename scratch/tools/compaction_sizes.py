"""Tool-output sizes and compaction / re-read rates by run outcome (solved, wrong patch, no source change).

python3 scratch/tools/compaction_sizes.py   (run from the repo root)
"""
import json, glob, os, re, collections, sys, io, contextlib
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from patch_agree import src_lines
RUNS = [("runs/g4a-tpu-31b-q1", "calib"), ("runs/g4a-eval-31b-x1", "calib"), ("runs/g4a-tpu-31b-ed1", "calib"), ("runs/g4a-tpu-31b-ed1", "bf_ed")]
sizes = collections.defaultdict(list); grp = collections.defaultdict(collections.Counter)
for run, arm in RUNS:
    res = {}
    for l in open(run + "/results.jsonl"):
        r = json.loads(l)
        if r["bundle"] == arm: res[r["instance_id"].replace("fresh:", "")] = bool(r["resolved"])
    for p in glob.glob(f"{run}/traces/{arm}/trace_*.json"):
        tid = os.path.basename(p)[6:-5]; ok = res.get(tid, False)
        t = json.load(open(p)); prev = None; comp = 0; seen = set(); rr = 0; n = 0
        for s in t["steps"]:
            if s.get("source") != "agent": continue
            pt = (s.get("metrics") or {}).get("prompt_tokens")
            if pt is not None and prev is not None and pt < prev * 0.8: comp += 1
            if pt is not None: prev = pt
            obs = str((s.get("observation") or {}).get("content", ""))
            for tc in s.get("tool_calls") or []:
                n += 1; f = tc["function_name"]; a = tc.get("arguments", {})
                if f == "read_file":
                    ranged = a.get("start_line") is not None or a.get("end_line") is not None
                    sizes["read_file ranged" if ranged else "read_file whole"].append(len(obs))
                    k = (str(a.get("filepath")), a.get("start_line"), a.get("end_line"))
                    if comp and k in seen: rr += 1
                    seen.add(k)
                elif f == "run_command":
                    sizes["run_command"].append(len(obs))
        nosrc = not src_lines(f"{run}/patches/{arm}/{tid}.diff")
        cls = "solved" if ok else ("failed, no source change" if nosrc else "failed, wrong patch")
        g = grp[cls]; g["runs"] += 1; g["compacted"] += comp > 0; g["compactions"] += comp; g["rereads"] += rr; g["calls"] += n
for k, v in sizes.items():
    v.sort(); print(f"{k:18s} n={len(v):4d} chars p50 {v[len(v)//2]:6d} p90 {v[int(.9*(len(v)-1))]:6d} max {v[-1]}")
for cls, g in grp.items():
    print(f"{cls:26s} runs {g['runs']:3d}: compacted {g['compacted']/g['runs']:.0%}, compactions/run {g['compactions']/g['runs']:.2f}, re-reads/run {g['rereads']/g['runs']:.2f}, calls/run {g['calls']/g['runs']:.1f}")
