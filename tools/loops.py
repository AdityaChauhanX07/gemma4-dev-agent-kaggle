"""Detect degenerate repetition in agent traces: python3 tools/loops.py RUN_DIR
Reports, per bundle, how many traces contain a run of >=4 consecutive near-identical tool calls
(same function and the same first 60 characters of arguments, or a growing pipeline of the same prefix)."""
import collections
import glob
import json
import os
import sys


def calls(trace):
    out = []
    for s in trace.get("steps", []):
        for tc in s.get("tool_calls") or []:
            a = json.dumps(tc.get("arguments"), sort_keys=True)
            out.append((tc.get("function_name"), a, (tc.get("extra") or {}).get("elapsed_s", 0)))
    return out


def worst_run(cs):
    best, cur, start_t, waste = 1, 1, 0, 0.0
    for i in range(1, len(cs)):
        same = cs[i][0] == cs[i - 1][0] and cs[i][1][:60] == cs[i - 1][1][:60]
        cur = cur + 1 if same else 1
        if cur == 2:
            start_t = cs[i - 1][2]
        if cur >= 4:
            waste = max(waste, cs[i][2] - start_t)
        best = max(best, cur)
    return best, waste


root = sys.argv[1]
for b in sorted(os.listdir(os.path.join(root, "traces"))):
    stats = collections.Counter()
    wastes = []
    for f in sorted(glob.glob(os.path.join(root, "traces", b, "*.json"))):
        cs = calls(json.load(open(f)))
        if not cs:
            continue
        stats["n"] += 1
        run, waste = worst_run(cs)
        if run >= 4:
            stats["loop4"] += 1
            wastes.append((os.path.basename(f)[6:-5], run, round(waste)))
    print(f"{b:14s} traces={stats['n']:3d} with>=4-repeat={stats['loop4']:3d}  {wastes[:8]}")
