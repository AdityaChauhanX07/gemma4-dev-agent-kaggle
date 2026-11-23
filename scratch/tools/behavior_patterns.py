"""Outcome by behavior (read tests before the first edit, repro script first), empty-submit loops, re-reads after compaction.

python3 scratch/tools/behavior_patterns.py   (run from the repo root)
"""
import json, glob, os, re, collections
RUNS = [("runs/g4a-tpu-31b-q1", "calib"), ("runs/g4a-eval-31b-x1", "calib"), ("runs/g4a-tpu-31b-ed1", "calib"),
        ("runs/g4a-tpu-31b-ed1", "bf_ed"), ("runs/g4a-tpu-31b-q1", "bf_plus"), ("runs/g4a-eval-31b-c5", "calib"),
        ("runs/g4a-eval-31b-c5", "bf_plus"), ("runs/g4a-eval-31b-c4", "calib")]
TEST = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$")
def calls_of(p):
    t = json.load(open(p)); out = []; prev_pt = None; comp_at = []
    for s in t["steps"]:
        if s.get("source") != "agent": continue
        pt = (s.get("metrics") or {}).get("prompt_tokens")
        if pt is not None and prev_pt is not None and pt < prev_pt * 0.8: comp_at.append(len(out))
        if pt is not None: prev_pt = pt
        obs = str((s.get("observation") or {}).get("content", ""))
        for tc in s.get("tool_calls") or []:
            out.append((tc["function_name"], tc.get("arguments", {}), obs))
    return out, comp_at
stat = collections.defaultdict(lambda: collections.Counter())
empty_loop = []; comp_rereads = collections.Counter()
for run, arm in RUNS:
    res = {}
    for l in open(run + "/results.jsonl"):
        r = json.loads(l)
        if r["bundle"] == arm: res[r["instance_id"].replace("fresh:", "")] = bool(r["resolved"])
    hidden_like = any(k in run for k in ("q1", "x1", "ed1"))
    for p in glob.glob(f"{run}/traces/{arm}/trace_*.json"):
        tid = os.path.basename(p)[6:-5]; ok = res.get(tid, False)
        cs, comp_at = calls_of(p)
        fe = next((i for i, (f, a, o) in enumerate(cs) if f in ("edit_file", "write_file") and '"status": "ok"' in o
                   and not TEST.search(str(a.get("filepath", ""))) and not re.search(r"repro|verify|debug", str(a.get("filepath", "")))), None)
        pre = cs[:fe] if fe is not None else cs
        read_test = any((f == "read_file" and TEST.search(str(a.get("filepath", "")))) or
                        (f == "run_command" and re.search(r"(cat|sed -n|grep)[^|;&]*\btests?/", str(a.get("command", "")))) for f, a, o in pre)
        repro_first = bool(cs) and (cs[0][0] == "write_file" or (cs[0][0] == "run_command" and "cat" in str(cs[0][1].get("command", "")) and "<<" in str(cs[0][1].get("command", ""))))
        g = "hidden-like" if hidden_like else "easier(c4/c5)"
        for key, val in (("read existing tests before first edit", read_test), ("wrote a repro script as call 1", repro_first)):
            stat[(g, key, val)]["n"] += 1; stat[(g, key, val)]["ok"] += ok
        zero_submits = sum(1 for f, a, o in cs if f == "submit_patch" and '"patch_size": 0' in o)
        if zero_submits >= 3: empty_loop.append((run.split("/")[-1], arm, tid, ok, zero_submits))
        if comp_at:
            # re-reads after the first compaction: read_file of a path (and range) already read before it
            seen = set(); rr = 0
            for i, (f, a, o) in enumerate(cs):
                k = (f, str(a.get("filepath", "")), a.get("start_line"), a.get("end_line")) if f == "read_file" else None
                if k is None: continue
                if i >= comp_at[0] and k in seen: rr += 1
                seen.add(k)
            comp_rereads["runs_compacted"] += 1; comp_rereads["rereads_after"] += rr; comp_rereads["runs_with_reread"] += rr > 0
for (g, key, val), c in sorted(stat.items()):
    print(f"{g:14s} {key:40s} {str(val):5s} n={c['n']:3d} solved={c['ok']:3d} ({c['ok']/max(c['n'],1):.0%})")
print("\nempty-submit loops (>= 3 submit_patch with patch_size 0):", empty_loop)
print("compaction:", dict(comp_rereads))
